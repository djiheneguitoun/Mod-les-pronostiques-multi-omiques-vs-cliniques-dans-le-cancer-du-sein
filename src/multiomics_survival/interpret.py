"""Interpretability: which genes drive the model, and do they make sense?

Three complementary views:

* :func:`coxnet_coefficients_table` — the non-zero elastic-net Cox coefficients
  and their hazard ratios. The most direct read-out of a linear model.
* :func:`shap_rsf` — SHAP values for the (non-linear) Random Survival Forest,
  so we can rank feature importance for a model whose coefficients don't exist.
* :func:`run_enrichment` — functional enrichment (gseapy / Enrichr) of the
  retained genes. Do we recover known biology (proliferation, immunity)? This
  step needs the network and is guarded so the pipeline still runs offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import get_logger

LOGGER = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Elastic-net Cox coefficients
# --------------------------------------------------------------------------- #
def coxnet_coefficients_table(model, only_nonzero: bool = True) -> pd.DataFrame:
    """Return a tidy table of Coxnet coefficients and hazard ratios.

    Parameters
    ----------
    model:
        A fitted :class:`survival_models.CoxnetModel` or
        :class:`survival_models.CombinedModel` (anything exposing a
        ``coefficients`` :class:`pandas.Series`).
    only_nonzero:
        Keep only features the model actually selected (non-zero coefficient).

    Returns
    -------
    pandas.DataFrame
        Columns ``feature``, ``coef`` (log hazard ratio), ``hazard_ratio``,
        ``abs_coef``; sorted by descending ``abs_coef``.
    """
    coef = model.coefficients
    table = pd.DataFrame(
        {
            "feature": coef.index,
            "coef": coef.to_numpy(dtype=float),
        }
    )
    table["hazard_ratio"] = np.exp(table["coef"])
    table["abs_coef"] = table["coef"].abs()
    if only_nonzero:
        table = table[table["coef"] != 0.0]
    table = table.sort_values("abs_coef", ascending=False).reset_index(drop=True)
    LOGGER.info("Coxnet retained %d non-zero coefficients", int((table['coef'] != 0).sum()))
    return table


# --------------------------------------------------------------------------- #
# Clinical hazard ratios with confidence intervals (for the forest plot)
# --------------------------------------------------------------------------- #
def clinical_hazard_ratios(
    clin_df: pd.DataFrame, y: np.ndarray, penalizer: float = 0.1
) -> pd.DataFrame | None:
    """Fit a clinical Cox model with lifelines and return HRs with 95% CIs.

    lifelines exposes per-covariate standard errors and confidence intervals
    directly (scikit-survival does not), which is exactly what a forest plot
    needs. Guarded: returns ``None`` if lifelines is unavailable.

    Returns
    -------
    pandas.DataFrame | None
        Columns ``feature``, ``hazard_ratio``, ``hr_lower``, ``hr_upper``, ``p``.
    """
    try:
        from lifelines import CoxPHFitter  # noqa: WPS433 (optional dependency)
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("lifelines not available (%s); skipping HR/CI table.", exc)
        return None

    df = clin_df.copy()
    df["_time"] = np.asarray(y["time"], dtype=float)
    df["_event"] = np.asarray(y["event"]).astype(int)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df, duration_col="_time", event_col="_event")
    summary = cph.summary
    table = pd.DataFrame(
        {
            "feature": summary.index,
            "hazard_ratio": summary["exp(coef)"].to_numpy(),
            "hr_lower": summary["exp(coef) lower 95%"].to_numpy(),
            "hr_upper": summary["exp(coef) upper 95%"].to_numpy(),
            "p": summary["p"].to_numpy(),
        }
    ).reset_index(drop=True)
    return table


# --------------------------------------------------------------------------- #
# SHAP for the Random Survival Forest
# --------------------------------------------------------------------------- #
def shap_rsf(
    model,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame | None = None,
    n_background: int = 50,
    n_explain: int = 100,
    seed: int = 0,
) -> pd.DataFrame | None:
    """SHAP feature importances for a fitted RSF (or any risk model).

    Uses a model-agnostic Kernel explainer over the model's ``predict_risk``
    output. This is deliberately generic: the RSF has no coefficients, so SHAP
    is how we rank its features. Returns ``None`` (with a warning) if ``shap`` is
    not installed, so the surrounding pipeline degrades gracefully.

    Returns
    -------
    pandas.DataFrame | None
        Columns ``feature``, ``mean_abs_shap`` sorted by importance.
    """
    try:
        import shap  # noqa: WPS433 (optional dependency)
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("shap not available (%s); skipping SHAP analysis.", exc)
        return None

    rng = np.random.default_rng(seed)
    feature_names = list(X_background.columns)

    # Small background and explanation sets keep the Kernel explainer tractable.
    bg_idx = rng.choice(X_background.shape[0], size=min(n_background, X_background.shape[0]), replace=False)
    background = X_background.iloc[bg_idx]

    if X_explain is None:
        X_explain = X_background
    ex_idx = rng.choice(X_explain.shape[0], size=min(n_explain, X_explain.shape[0]), replace=False)
    explain = X_explain.iloc[ex_idx]

    def risk_fn(data: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict_risk(pd.DataFrame(data, columns=feature_names)))

    LOGGER.info("Computing SHAP values (KernelExplainer) on %d samples", explain.shape[0])
    try:
        explainer = shap.KernelExplainer(risk_fn, background.to_numpy(dtype=float))
        shap_values = explainer.shap_values(explain.to_numpy(dtype=float), silent=True)
    except Exception as exc:  # pragma: no cover - numerical / API edge cases
        LOGGER.warning("SHAP computation failed (%s); skipping.", exc)
        return None

    shap_values = np.asarray(shap_values)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    table = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Functional enrichment (gseapy / Enrichr) — network-guarded
# --------------------------------------------------------------------------- #
def run_enrichment(
    genes: list[str],
    gene_set_library: str = "MSigDB_Hallmark_2020",
    organism: str = "human",
    top_n: int = 20,
) -> pd.DataFrame | None:
    """Enrichr functional enrichment of a gene list via gseapy.

    Guarded twice: once for the missing ``gseapy`` package and once for the lack
    of network access. Returns ``None`` in either case so the pipeline keeps
    running offline (the synthetic genes are not real symbols anyway, so offline
    is the normal path for the demo).

    Returns
    -------
    pandas.DataFrame | None
        The top ``top_n`` enriched terms, or ``None`` if unavailable.
    """
    if not genes:
        LOGGER.warning("Empty gene list passed to enrichment; nothing to do.")
        return None
    try:
        import gseapy  # noqa: WPS433 (optional dependency)
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("gseapy not available (%s); skipping enrichment.", exc)
        return None

    try:
        enr = gseapy.enrichr(
            gene_list=list(genes),
            gene_sets=gene_set_library,
            organism=organism,
            outdir=None,
        )
        results = enr.results.sort_values("Adjusted P-value").head(top_n).reset_index(drop=True)
        LOGGER.info("Enrichment: %d terms returned from %s", len(results), gene_set_library)
        return results
    except Exception as exc:  # pragma: no cover - network / server errors
        LOGGER.warning(
            "Enrichr query failed (%s); likely offline. Skipping enrichment.", exc
        )
        return None
