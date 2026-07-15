"""External validation: train on TCGA (cohort A), test on METABRIC (cohort B).

Internal cross-validation, however careful, still evaluates on the *same*
cohort and *same* platform used for training. The only honest test of a
prognostic signature is a fully independent cohort measured on a different
technology. That is exactly what METABRIC provides (microarray vs RNA-seq).

We therefore report, per model:

* the **internal** C-index (leakage-free nested CV on cohort A), and
* the **external** C-index (train on ALL of A, predict B),

and the **drop** between them. The expectation, echoed throughout the project,
is that clinical models travel well while omic signatures lose 0.03-0.10 —
often enough to erase whatever small internal advantage they had.

A note on harmonisation and leakage
------------------------------------
Cross-platform harmonisation must align the two feature distributions. Two
options are offered:

* ``"zscore"`` (default here) standardises each cohort *independently*, so
  cohort B's outcomes are never touched and, in fact, neither cohort informs
  the other — the most conservative, leakage-free choice.
* ``"combat"`` pools the two feature matrices to estimate batch parameters. It
  uses cohort B's *expression distribution* (never its survival labels), which
  is standard practice but slightly less conservative; we flag it explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .data import (
    align_genes,
    build_clinical_design,
    build_survival,
    drop_missing_survival,
    load_cohort,
)
from .harmonize import harmonize
from .nested_cv import run_nested_cv, select_top_genes
from .survival_models import (
    ClinicalCoxModel,
    CombinedModel,
    CoxnetModel,
    concordance,
    tune_coxnet,
)
from .utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class ExternalResult:
    table: pd.DataFrame                     # model | internal | external | drop
    selected_genes: list[str]
    harmonize_method: str
    n_train: int
    n_external: int


def _final_coxnet(
    X: np.ndarray,
    y: np.ndarray,
    config: Config,
    penalty_factor: np.ndarray | None = None,
    clinical_dim: int = 0,
):
    """Tune (inner CV) and fit a final Coxnet/Combined model on all of ``X``."""
    l1, alpha, _ = tune_coxnet(
        X, y, config.elastic_net.l1_ratio_grid, config.cv.n_splits_inner, config.seed,
        n_alphas=config.elastic_net.n_alphas,
        alpha_min_ratio=config.elastic_net.alpha_min_ratio,
        max_iter=config.elastic_net.max_iter,
        penalty_factor=penalty_factor,
    )
    if clinical_dim > 0:
        return CombinedModel(
            clinical_dim=clinical_dim, l1_ratio=l1, alpha=alpha,
            alpha_min_ratio=config.elastic_net.alpha_min_ratio,
            max_iter=config.elastic_net.max_iter,
        ).fit(X, y)
    return CoxnetModel(
        l1_ratio=l1, alpha=alpha,
        alpha_min_ratio=config.elastic_net.alpha_min_ratio,
        max_iter=config.elastic_net.max_iter,
    ).fit(X, y)


def run_external_validation(
    config: Config,
    train_key: str = "tcga",
    external_key: str = "metabric",
    harmonize_method: str = "zscore",
) -> ExternalResult:
    """Train on ``train_key``, validate on ``external_key``, and report the drop.

    Both cohorts are loaded, restricted to their common genes, harmonised, and
    the survival endpoint is assembled. Internal C-indices come from nested CV on
    the training cohort; external C-indices come from models refit on the whole
    training cohort and applied to the held-out external cohort.
    """
    cohort_a = drop_missing_survival(config, load_cohort(config, train_key))
    cohort_b = drop_missing_survival(config, load_cohort(config, external_key))

    # Common genes and cross-platform harmonisation.
    expr_a, expr_b = align_genes(cohort_a.expression, cohort_b.expression)
    harmonised = harmonize({train_key: expr_a, external_key: expr_b}, method=harmonize_method)
    expr_a, expr_b = harmonised[train_key], harmonised[external_key]

    # Clinical designs and survival arrays.
    clin_a = build_clinical_design(cohort_a.clinical, config.clinical_covariates)
    clin_b = build_clinical_design(cohort_b.clinical, config.clinical_covariates)
    y_a = build_survival(config, cohort_a.clinical)
    y_b = build_survival(config, cohort_b.clinical)

    LOGGER.info(
        "External validation: train=%s (n=%d), external=%s (n=%d), %d genes, harmonise=%s",
        train_key, expr_a.shape[0], external_key, expr_b.shape[0],
        expr_a.shape[1], harmonize_method,
    )

    # ---- Internal estimates via nested CV on the training cohort --------- #
    internal = run_nested_cv(
        expr_a, clin_a, y_a, config, variants=("clinical", "omic", "combined")
    )
    internal_cindex = internal.pooled_cindex

    # ---- External estimates: refit on ALL of A, predict B ---------------- #
    external_cindex: dict[str, float] = {}

    # Clinical.
    clin_model = ClinicalCoxModel().fit(clin_a.to_numpy(float), y_a)
    external_cindex["clinical"] = concordance(y_b, clin_model.predict_risk(clin_b.to_numpy(float)))

    # Select the omic signature on the WHOLE training cohort (fair: this is the
    # deployed signature). The same gene columns are read from the external set.
    sel = select_top_genes(expr_a.to_numpy(float), y_a, config.features.n_top_genes)
    selected_genes = [expr_a.columns[i] for i in sel]
    Xg_a = expr_a.to_numpy(float)[:, sel]
    Xg_b = expr_b.to_numpy(float)[:, sel]

    # Expression-only.
    omic_model = _final_coxnet(Xg_a, y_a, config)
    external_cindex["omic"] = concordance(y_b, omic_model.predict_risk(Xg_b))

    # Combined (clinical unpenalised + omic).
    Xcomb_a = np.hstack([clin_a.to_numpy(float), Xg_a])
    Xcomb_b = np.hstack([clin_b.to_numpy(float), Xg_b])
    penalty = np.ones(Xcomb_a.shape[1])
    penalty[: clin_a.shape[1]] = 0.0
    comb_model = _final_coxnet(
        Xcomb_a, y_a, config, penalty_factor=penalty, clinical_dim=clin_a.shape[1]
    )
    external_cindex["combined"] = concordance(y_b, comb_model.predict_risk(Xcomb_b))

    # ---- Assemble the drop table ----------------------------------------- #
    rows = []
    for model in ("clinical", "omic", "combined"):
        internal_c = float(internal_cindex[model])
        external_c = float(external_cindex[model])
        rows.append(
            {
                "model": model,
                "internal_cindex": internal_c,
                "external_cindex": external_c,
                "drop": internal_c - external_c,
            }
        )
    table = pd.DataFrame(rows)

    for _, r in table.iterrows():
        LOGGER.info(
            "%-9s: internal=%.3f  external=%.3f  drop=%+.3f",
            r["model"], r["internal_cindex"], r["external_cindex"], r["drop"],
        )

    return ExternalResult(
        table=table,
        selected_genes=selected_genes,
        harmonize_method=harmonize_method,
        n_train=expr_a.shape[0],
        n_external=expr_b.shape[0],
    )
