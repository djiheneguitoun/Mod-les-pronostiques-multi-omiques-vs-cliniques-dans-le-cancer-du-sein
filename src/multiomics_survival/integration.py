"""Multi-omic integration: does adding methylation actually help?

We compare three ways of combining expression and methylation, each evaluated
with the SAME leakage-free protocol (in-fold univariate selection + inner-CV
Coxnet tuning, exactly as in :mod:`nested_cv`):

* **expression-only** — the reference.
* **early fusion** — concatenate the top expression and top methylation
  features into one design and fit a single penalised Cox.
* **late fusion** — fit one Coxnet per modality, standardise each risk score on
  the training fold, and average them.

The honest expectation (and the way the synthetic data is built) is that
methylation is largely a redundant read-out of expression, so neither fusion
beats expression-only by a meaningful, reproducible margin.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .nested_cv import bootstrap_delta_ci, select_top_genes
from .survival_models import CoxnetModel, concordance, tune_coxnet
from .utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class IntegrationResult:
    strategies: list[str]
    fold_cindex: dict[str, list[float]]
    pooled_cindex: dict[str, float]
    oof_risk: dict[str, np.ndarray]
    deltas: dict[str, dict[str, float]] = field(default_factory=dict)

    def summary_table(self) -> pd.DataFrame:
        rows = []
        for s in self.strategies:
            folds = np.asarray(self.fold_cindex[s], dtype=float)
            rows.append(
                {
                    "strategy": s,
                    "cindex_mean": float(np.mean(folds)),
                    "cindex_std": float(np.std(folds, ddof=1)) if len(folds) > 1 else 0.0,
                    "cindex_pooled": float(self.pooled_cindex[s]),
                }
            )
        return pd.DataFrame(rows)


def _coxnet_fold_risk(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    config: Config,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Tune + fit a Coxnet on the training fold; return ``(risk_train, risk_test)``."""
    l1, alpha, _ = tune_coxnet(
        X_tr, y_tr, config.elastic_net.l1_ratio_grid, config.cv.n_splits_inner, seed,
        n_alphas=config.elastic_net.n_alphas,
        alpha_min_ratio=config.elastic_net.alpha_min_ratio,
        max_iter=config.elastic_net.max_iter,
    )
    model = CoxnetModel(
        l1_ratio=l1, alpha=alpha,
        alpha_min_ratio=config.elastic_net.alpha_min_ratio,
        max_iter=config.elastic_net.max_iter,
    ).fit(X_tr, y_tr)
    return model.predict_risk(X_tr), model.predict_risk(X_te)


def _zstandardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardise ``test`` using the mean/std of ``train`` (leakage-safe)."""
    mu = float(np.mean(train))
    sd = float(np.std(train)) or 1.0
    return (train - mu) / sd, (test - mu) / sd


def compare_integration(
    X_expr: pd.DataFrame,
    X_meth: pd.DataFrame,
    y: np.ndarray,
    config: Config,
    strategies: tuple[str, ...] = ("expression", "methylation", "early", "late"),
) -> IntegrationResult:
    """Cross-validated comparison of integration strategies.

    Feature selection and Coxnet tuning happen strictly inside each outer fold,
    so the reported C-indices are honest. Deltas of ``early`` and ``late`` versus
    ``expression`` are quantified with a paired bootstrap CI on pooled OOF risk.
    """
    assert X_expr.index.equals(X_meth.index), "expression and methylation must be aligned"
    Xe = X_expr.to_numpy(dtype=float)
    Xm = X_meth.to_numpy(dtype=float)
    n = Xe.shape[0]
    k = config.features.n_top_genes

    event = np.asarray(y["event"]).astype(int)
    outer = StratifiedKFold(
        n_splits=config.cv.n_splits_outer, shuffle=True, random_state=config.seed
    )

    oof = {s: np.full(n, np.nan) for s in strategies}
    fold_cindex: dict[str, list[float]] = {s: [] for s in strategies}

    for fold, (tr, te) in enumerate(outer.split(Xe, event)):
        assert set(tr).isdisjoint(set(te))
        y_tr, y_te = y[tr], y[te]
        seed = config.seed + fold

        # In-fold selection for each modality (training rows only).
        expr_sel = select_top_genes(Xe[tr], y_tr, k)
        meth_sel = select_top_genes(Xm[tr], y_tr, k)
        Xe_tr, Xe_te = Xe[np.ix_(tr, expr_sel)], Xe[np.ix_(te, expr_sel)]
        Xm_tr, Xm_te = Xm[np.ix_(tr, meth_sel)], Xm[np.ix_(te, meth_sel)]

        # Reusable single-modality risks (also feed the late-fusion strategy).
        expr_risk_tr, expr_risk_te = _coxnet_fold_risk(Xe_tr, y_tr, Xe_te, config, seed)
        meth_risk_tr = meth_risk_te = None
        if any(s in strategies for s in ("methylation", "late")):
            meth_risk_tr, meth_risk_te = _coxnet_fold_risk(Xm_tr, y_tr, Xm_te, config, seed + 1)

        if "expression" in strategies:
            oof["expression"][te] = expr_risk_te
            fold_cindex["expression"].append(concordance(y_te, expr_risk_te))

        if "methylation" in strategies:
            oof["methylation"][te] = meth_risk_te
            fold_cindex["methylation"].append(concordance(y_te, meth_risk_te))

        if "early" in strategies:
            Xcat_tr = np.hstack([Xe_tr, Xm_tr])
            Xcat_te = np.hstack([Xe_te, Xm_te])
            _, early_risk_te = _coxnet_fold_risk(Xcat_tr, y_tr, Xcat_te, config, seed + 2)
            oof["early"][te] = early_risk_te
            fold_cindex["early"].append(concordance(y_te, early_risk_te))

        if "late" in strategies:
            # Standardise each modality's risk on the training fold, then average.
            _, ze_te = _zstandardise(expr_risk_tr, expr_risk_te)
            _, zm_te = _zstandardise(meth_risk_tr, meth_risk_te)
            late_risk_te = 0.5 * ze_te + 0.5 * zm_te
            oof["late"][te] = late_risk_te
            fold_cindex["late"].append(concordance(y_te, late_risk_te))

    pooled = {s: concordance(y, oof[s]) for s in strategies}

    # Paired bootstrap: is any fusion better than expression-only?
    deltas: dict[str, dict[str, float]] = {}
    if "expression" in strategies:
        for s in strategies:
            if s == "expression":
                continue
            deltas[f"{s}_vs_expression"] = bootstrap_delta_ci(
                y, oof["expression"], oof[s],
                n_bootstrap=config.cv.n_bootstrap, seed=config.seed,
            )

    for s in strategies:
        LOGGER.info("integration %-11s: pooled C-index = %.3f", s, pooled[s])

    return IntegrationResult(
        strategies=list(strategies),
        fold_cindex=fold_cindex,
        pooled_cindex=pooled,
        oof_risk=oof,
        deltas=deltas,
    )
