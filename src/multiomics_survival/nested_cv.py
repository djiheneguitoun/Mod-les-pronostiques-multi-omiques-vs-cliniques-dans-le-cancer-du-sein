"""Nested cross-validation — the methodological heart of the project.

Why nested CV, and why it matters here
--------------------------------------
We have p >> n: ~20,000 genes for ~1,000 patients (here ~2,000 x ~800). With so
many features, ANY feature selection or hyper-parameter tuning performed while
"peeking" at the evaluation data inflates the C-index by 0.05-0.15. This is the
single most common mistake in applied bioinformatics, and reviewers know it by
heart.

The fix is nested cross-validation:

* the **OUTER** loop only ever *evaluates* — each outer test fold is untouched
  until the very end of that iteration;
* the **INNER** loop does EVERYTHING that looks at the outcome to make a choice:
  univariate gene pre-selection AND elastic-net hyper-parameter tuning.

Every step that could leak is fed strictly the outer-training rows. We add
explicit ``assert`` statements and comments at the leak-prone points so the
guarantee is auditable, not just asserted in prose.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .survival_models import (
    ClinicalCoxModel,
    CombinedModel,
    CoxnetModel,
    RandomSurvivalForestModel,
    concordance,
    tune_coxnet,
)
from .utils import get_logger, make_rng

LOGGER = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Univariate Cox pre-selection (fast, vectorised, leakage-safe)
# --------------------------------------------------------------------------- #
def univariate_cox_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed univariate Cox score statistic (z) for every column of ``X``.

    Computes, per gene, the Cox partial-likelihood **score test** statistic at
    beta = 0 under Breslow's handling of the risk sets. This equals

        z_g = U_g / sqrt(V_g),
        U_g = sum over events of ( x_g(i) - mean of x_g over the risk set of i ),
        V_g = sum over events of ( variance of x_g over the risk set of i ).

    It is the natural, model-consistent univariate association measure for
    survival (far better than correlating expression with raw time). The whole
    thing is vectorised via reverse cumulative sums over time-sorted data, so it
    costs O(n log n + n p) — cheap enough to recompute inside every CV fold.

    Ties in time are handled with Breslow's approximation; this is a ranking
    heuristic for pre-selection, so the mild approximation is immaterial.

    Returns
    -------
    numpy.ndarray
        Signed z per column. Use ``abs`` to rank by strength; the sign encodes
        the direction of the hazard association.
    """
    X = np.asarray(X, dtype=float)
    event = np.asarray(y["event"]).astype(bool)
    time = np.asarray(y["time"]).astype(float)
    n = X.shape[0]

    order = np.argsort(time, kind="mergesort")  # stable sort, ascending time
    Xo = X[order]
    ev = event[order]

    # Reverse cumulative sums: at sorted position i, the risk set is {j : j >= i}
    # (all samples still at risk at time_i). S1[i] and S2[i] sum x and x^2 there.
    S1 = np.cumsum(Xo[::-1], axis=0)[::-1]
    S2 = np.cumsum((Xo ** 2)[::-1], axis=0)[::-1]
    nrisk = np.arange(n, 0, -1, dtype=float)[:, None]  # risk-set sizes n, n-1, ..., 1

    mean_rs = S1 / nrisk
    var_rs = np.maximum(S2 / nrisk - mean_rs ** 2, 0.0)

    ev_idx = np.where(ev)[0]
    if ev_idx.size == 0:
        return np.zeros(X.shape[1])

    U = np.sum(Xo[ev_idx] - mean_rs[ev_idx], axis=0)
    V = np.maximum(np.sum(var_rs[ev_idx], axis=0), 1e-12)
    return U / np.sqrt(V)


def select_top_genes(X: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Return the column indices of the ``k`` genes most associated with survival.

    MUST be called with training-fold data only. Returns indices sorted by
    descending absolute univariate Cox score.
    """
    scores = np.abs(univariate_cox_scores(X, y))
    k = min(k, X.shape[1])
    return np.argsort(-scores)[:k]


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class NestedCVResult:
    """Everything the outer loop produced, ready for reporting and plotting."""

    variants: list[str]
    fold_cindex: dict[str, list[float]]        # per-outer-fold C-index
    pooled_cindex: dict[str, float]            # C-index on pooled out-of-fold risk
    oof_risk: dict[str, np.ndarray]            # out-of-fold risk (original order)
    y: np.ndarray                              # survival array (original order)
    selected_genes: dict[int, list[str]] = field(default_factory=dict)
    best_params: dict[str, list[dict]] = field(default_factory=dict)

    def summary_table(self) -> pd.DataFrame:
        """Mean +/- SD C-index per variant across outer folds, plus pooled."""
        rows = []
        for v in self.variants:
            folds = np.asarray(self.fold_cindex[v], dtype=float)
            rows.append(
                {
                    "model": v,
                    "cindex_mean": float(np.mean(folds)),
                    "cindex_std": float(np.std(folds, ddof=1)) if len(folds) > 1 else 0.0,
                    "cindex_pooled": float(self.pooled_cindex[v]),
                    "n_folds": len(folds),
                }
            )
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# The nested CV driver
# --------------------------------------------------------------------------- #
def run_nested_cv(
    X_expr: pd.DataFrame,
    X_clin: pd.DataFrame,
    y: np.ndarray,
    config: Config,
    variants: tuple[str, ...] = ("clinical", "omic", "combined"),
) -> NestedCVResult:
    """Run leakage-free nested CV for the requested model variants.

    Parameters
    ----------
    X_expr:
        Expression matrix (samples x genes). Harmonised / normalised upstream,
        but NOT feature-selected — selection happens here, inside the folds.
    X_clin:
        Numeric clinical design (samples x covariates), e.g. from
        :func:`data.build_clinical_design`.
    y:
        Structured survival array (event, time), aligned to the rows of the Xs.
    variants:
        Any subset of ``{"clinical", "omic", "combined", "rsf"}``.

    Returns
    -------
    NestedCVResult
    """
    assert X_expr.shape[0] == X_clin.shape[0] == len(y), "row counts must match"

    gene_names = list(X_expr.columns)
    Xe = X_expr.to_numpy(dtype=float)
    Xc = X_clin.to_numpy(dtype=float)
    clinical_dim = Xc.shape[1]
    n = Xe.shape[0]

    event = np.asarray(y["event"]).astype(int)
    outer = StratifiedKFold(
        n_splits=config.cv.n_splits_outer, shuffle=True, random_state=config.seed
    )

    oof_risk = {v: np.full(n, np.nan) for v in variants}
    fold_cindex: dict[str, list[float]] = {v: [] for v in variants}
    best_params: dict[str, list[dict]] = {v: [] for v in variants}
    selected_genes: dict[int, list[str]] = {}

    k = config.features.n_top_genes
    l1_grid = config.elastic_net.l1_ratio_grid

    for fold, (train_idx, test_idx) in enumerate(outer.split(Xe, event)):
        # ------------------------------------------------------------------ #
        # LEAKAGE GUARD: train and test folds must be disjoint. Everything that
        # follows uses `train_idx` exclusively until the final `predict` on the
        # held-out `test_idx`.
        # ------------------------------------------------------------------ #
        assert set(train_idx).isdisjoint(set(test_idx)), "outer folds overlap — leakage!"

        y_tr, y_te = y[train_idx], y[test_idx]
        LOGGER.info(
            "Outer fold %d/%d: n_train=%d (events=%d), n_test=%d (events=%d)",
            fold + 1, config.cv.n_splits_outer,
            len(train_idx), int(event[train_idx].sum()),
            len(test_idx), int(event[test_idx].sum()),
        )

        # ---- Clinical-only baseline (no selection needed) ---------------- #
        if "clinical" in variants:
            model = ClinicalCoxModel().fit(Xc[train_idx], y_tr)
            risk = model.predict_risk(Xc[test_idx])
            oof_risk["clinical"][test_idx] = risk
            fold_cindex["clinical"].append(concordance(y_te, risk))
            best_params["clinical"].append({})

        # ---- In-fold gene pre-selection (shared by omic / combined / rsf) - #
        needs_genes = any(v in variants for v in ("omic", "combined", "rsf"))
        if needs_genes:
            # Selection sees ONLY the training rows of the training fold.
            train_gene_indices = select_top_genes(Xe[train_idx], y_tr, k)
            # Sanity: selection indices are gene columns, not sample rows.
            assert train_gene_indices.max() < Xe.shape[1]
            selected_genes[fold] = [gene_names[i] for i in train_gene_indices]
            Xg_tr = Xe[np.ix_(train_idx, train_gene_indices)]
            Xg_te = Xe[np.ix_(test_idx, train_gene_indices)]

        # ---- Expression-only elastic-net Cox ----------------------------- #
        if "omic" in variants:
            l1, alpha, _ = tune_coxnet(
                Xg_tr, y_tr, l1_grid, config.cv.n_splits_inner, config.seed + fold,
                n_alphas=config.elastic_net.n_alphas,
                alpha_min_ratio=config.elastic_net.alpha_min_ratio,
                max_iter=config.elastic_net.max_iter,
            )
            model = CoxnetModel(
                l1_ratio=l1, alpha=alpha,
                alpha_min_ratio=config.elastic_net.alpha_min_ratio,
                max_iter=config.elastic_net.max_iter,
            ).fit(pd.DataFrame(Xg_tr, columns=selected_genes[fold]), y_tr)
            risk = model.predict_risk(pd.DataFrame(Xg_te, columns=selected_genes[fold]))
            oof_risk["omic"][test_idx] = risk
            fold_cindex["omic"].append(concordance(y_te, risk))
            best_params["omic"].append({"l1_ratio": l1, "alpha": alpha, "k": k})

        # ---- Combined clinical + omic (clinical unpenalised) ------------- #
        if "combined" in variants:
            Xcomb_tr = np.hstack([Xc[train_idx], Xg_tr])
            Xcomb_te = np.hstack([Xc[test_idx], Xg_te])
            penalty = np.ones(Xcomb_tr.shape[1])
            penalty[:clinical_dim] = 0.0
            l1, alpha, _ = tune_coxnet(
                Xcomb_tr, y_tr, l1_grid, config.cv.n_splits_inner, config.seed + fold,
                n_alphas=config.elastic_net.n_alphas,
                alpha_min_ratio=config.elastic_net.alpha_min_ratio,
                max_iter=config.elastic_net.max_iter,
                penalty_factor=penalty,
            )
            model = CombinedModel(
                clinical_dim=clinical_dim, l1_ratio=l1, alpha=alpha,
                alpha_min_ratio=config.elastic_net.alpha_min_ratio,
                max_iter=config.elastic_net.max_iter,
            ).fit(Xcomb_tr, y_tr)
            risk = model.predict_risk(Xcomb_te)
            oof_risk["combined"][test_idx] = risk
            fold_cindex["combined"].append(concordance(y_te, risk))
            best_params["combined"].append({"l1_ratio": l1, "alpha": alpha, "k": k})

        # ---- Optional Random Survival Forest on the selected genes ------- #
        if "rsf" in variants:
            model = RandomSurvivalForestModel(
                n_estimators=config.rsf.n_estimators,
                min_samples_leaf=config.rsf.min_samples_leaf,
                max_features=config.rsf.max_features,
                n_jobs=config.rsf.n_jobs,
                random_state=config.seed + fold,
            ).fit(Xg_tr, y_tr)
            risk = model.predict_risk(Xg_te)
            oof_risk["rsf"][test_idx] = risk
            fold_cindex["rsf"].append(concordance(y_te, risk))
            best_params["rsf"].append({"k": k})

    pooled_cindex = {v: concordance(y, oof_risk[v]) for v in variants}
    for v in variants:
        LOGGER.info(
            "%-9s : C-index = %.3f (mean over folds) | %.3f (pooled OOF)",
            v, float(np.mean(fold_cindex[v])), pooled_cindex[v],
        )

    return NestedCVResult(
        variants=list(variants),
        fold_cindex=fold_cindex,
        pooled_cindex=pooled_cindex,
        oof_risk=oof_risk,
        y=y,
        selected_genes=selected_genes,
        best_params=best_params,
    )


# --------------------------------------------------------------------------- #
# Paired comparison with a bootstrap CI on the C-index delta
# --------------------------------------------------------------------------- #
def bootstrap_delta_ci(
    y: np.ndarray,
    risk_reference: np.ndarray,
    risk_candidate: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap CI for delta C-index = C(candidate) - C(reference).

    Uses the pooled out-of-fold risk predictions and resamples PATIENTS (with
    replacement) so the reference and candidate models are always evaluated on
    the *same* bootstrap sample — a proper paired comparison. Resamples with too
    few events / no comparable pairs are skipped.

    Returns a dict with the observed delta, the percentile CI, and a two-sided
    bootstrap p-value for H0: delta == 0.
    """
    y = np.asarray(y)
    ref = np.asarray(risk_reference, dtype=float)
    cand = np.asarray(risk_candidate, dtype=float)
    n = len(y)
    rng = make_rng(seed)

    observed = concordance(y, cand) - concordance(y, ref)

    deltas: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb["event"].astype(bool).sum() < 2:  # need at least a couple of events
            continue
        try:
            d = concordance(yb, cand[idx]) - concordance(yb, ref[idx])
        except Exception:  # pragma: no cover - degenerate resample
            continue
        deltas.append(d)

    deltas_arr = np.asarray(deltas, dtype=float)
    if deltas_arr.size == 0:  # pragma: no cover - pathological
        return {
            "delta_observed": float(observed),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "n_bootstrap_used": 0,
        }

    ci_low = float(np.quantile(deltas_arr, alpha / 2))
    ci_high = float(np.quantile(deltas_arr, 1 - alpha / 2))
    # Two-sided bootstrap p-value: how often the resampled delta crosses 0.
    frac_le = float(np.mean(deltas_arr <= 0))
    frac_ge = float(np.mean(deltas_arr >= 0))
    p_value = float(min(1.0, 2.0 * min(frac_le, frac_ge)))

    return {
        "delta_observed": float(observed),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "n_bootstrap_used": int(deltas_arr.size),
    }
