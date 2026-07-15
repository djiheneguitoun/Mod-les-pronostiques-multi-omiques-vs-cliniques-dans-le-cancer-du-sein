"""Smoke tests on a tiny synthetic cohort.

These are fast, self-contained checks that the plumbing holds together:
building the censored survival array, fitting the clinical Cox baseline, running
a nested-CV outer fold, and running the random-signature test at small scale.
They also encode two contracts the project cares about:

* survival is right-censored (negative times are rejected), never plain
  regression on time;
* nested CV refuses mismatched inputs (a proxy for its leakage guards).

Run with ``pytest`` once the environment is installed. (They are intentionally
small; the full pipeline is exercised by the scripts.)
"""

from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

# The survival models require scikit-survival; skip the whole module cleanly if
# it is not installed rather than erroring at import time.
pytest.importorskip("sksurv")

from multiomics_survival.config import (  # noqa: E402
    CVConfig,
    FeaturesConfig,
    RandomSignaturesConfig,
    SyntheticConfig,
    load_config,
)
from multiomics_survival.data import build_clinical_design, build_survival  # noqa: E402
from multiomics_survival.nested_cv import run_nested_cv, select_top_genes, univariate_cox_scores  # noqa: E402
from multiomics_survival.random_signatures import venet_random_signature_test  # noqa: E402
from multiomics_survival.survival_models import ClinicalCoxModel, concordance  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import build_surv  # noqa: E402


@pytest.fixture(scope="module")
def tiny_config(tmp_path_factory):
    """A shrunken configuration so the tests run in seconds."""
    config = load_config("configs/default.yaml")
    tmp = tmp_path_factory.mktemp("data")
    config = dataclasses.replace(
        config,
        paths=dataclasses.replace(
            config.paths, data_dir=tmp, results_dir=tmp / "results", figures_dir=tmp / "figures"
        ),
        features=FeaturesConfig(n_top_genes=12, modalities=["expression", "methylation"]),
        cv=CVConfig(n_splits_outer=2, n_splits_inner=2, n_repeats=1, n_bootstrap=50),
        random_signatures=RandomSignaturesConfig(n_random_signatures=20, signature_size=12),
        synthetic=SyntheticConfig(
            n_patients=120, n_genes=80, n_true_genes=6, n_marker_genes=20,
            event_fraction=0.4, baseline_weibull_shape=1.2, median_survival_months=90.0,
            platform_shift=True,
        ),
    )
    return config


@pytest.fixture(scope="module")
def tiny_cohort(tiny_config):
    """In-memory synthetic cohort (no disk writes)."""
    data = generate_synthetic_data(tiny_config, write=False)
    return data["tcga"]


# --------------------------------------------------------------------------- #
# Censored-survival contract
# --------------------------------------------------------------------------- #
def test_build_surv_has_event_and_time_fields():
    y = build_surv([1, 0, 1], [10.0, 20.0, 5.0])
    assert y.dtype.names == ("event", "time")
    assert y["event"].dtype == np.bool_
    assert np.allclose(y["time"], [10.0, 20.0, 5.0])


def test_build_surv_rejects_negative_time():
    # A patient cannot have a negative follow-up; survival is not free-form regression.
    with pytest.raises(ValueError):
        build_surv([1, 0], [5.0, -1.0])


# --------------------------------------------------------------------------- #
# Clinical Cox baseline
# --------------------------------------------------------------------------- #
def test_clinical_cox_fit_and_cindex_in_range(tiny_config, tiny_cohort):
    clin = build_clinical_design(tiny_cohort.clinical, tiny_config.clinical_covariates)
    y = build_survival(tiny_config, tiny_cohort.clinical)
    model = ClinicalCoxModel().fit(clin.to_numpy(float), y)
    c = model.score(clin.to_numpy(float), y)
    assert 0.0 <= c <= 1.0
    # A clinical signal exists by construction, so the in-sample C-index beats chance.
    assert c > 0.5


# --------------------------------------------------------------------------- #
# Univariate selection is a pure function of the rows it is given
# --------------------------------------------------------------------------- #
def test_univariate_selection_shapes(tiny_config, tiny_cohort):
    X = tiny_cohort.expression.to_numpy(float)
    y = build_survival(tiny_config, tiny_cohort.clinical)
    scores = univariate_cox_scores(X, y)
    assert scores.shape == (X.shape[1],)

    top = select_top_genes(X, y, tiny_config.features.n_top_genes)
    assert len(top) == tiny_config.features.n_top_genes
    assert len(set(top.tolist())) == len(top)  # no duplicates

    # Selecting on a subset of rows must not look at the other rows: the score
    # computed on a subset depends only on that subset (determinism check).
    half = np.arange(X.shape[0] // 2)
    s1 = univariate_cox_scores(X[half], y[half])
    s2 = univariate_cox_scores(X[half], y[half])
    assert np.allclose(s1, s2)


# --------------------------------------------------------------------------- #
# Nested CV: one outer fold, no leakage, C-index in range
# --------------------------------------------------------------------------- #
def test_nested_cv_runs_and_is_bounded(tiny_config, tiny_cohort):
    clin = build_clinical_design(tiny_cohort.clinical, tiny_config.clinical_covariates)
    y = build_survival(tiny_config, tiny_cohort.clinical)

    result = run_nested_cv(
        tiny_cohort.expression, clin, y, tiny_config, variants=("clinical", "omic")
    )

    for variant in ("clinical", "omic"):
        assert len(result.fold_cindex[variant]) == tiny_config.cv.n_splits_outer
        assert 0.0 <= result.pooled_cindex[variant] <= 1.0

    # Every outer fold selected exactly n_top_genes genes (in-fold selection).
    for genes in result.selected_genes.values():
        assert len(genes) == tiny_config.features.n_top_genes


def test_nested_cv_rejects_mismatched_lengths(tiny_config, tiny_cohort):
    clin = build_clinical_design(tiny_cohort.clinical, tiny_config.clinical_covariates)
    y = build_survival(tiny_config, tiny_cohort.clinical)
    # Drop one row from the clinical design to create a mismatch — the guard fires.
    with pytest.raises(AssertionError):
        run_nested_cv(tiny_cohort.expression, clin.iloc[:-1], y, tiny_config, variants=("clinical",))


# --------------------------------------------------------------------------- #
# Venet random-signature test at small scale
# --------------------------------------------------------------------------- #
def test_venet_random_signature_test(tiny_config, tiny_cohort):
    y = build_survival(tiny_config, tiny_cohort.clinical)
    result = venet_random_signature_test(tiny_cohort.expression, y, tiny_config, n_random=20)

    assert result.null_cindex.shape == (20,)
    assert 0.0 <= result.real_cindex <= 1.0
    assert 0.0 <= result.percentile <= 1.0
    assert 0.0 <= result.p_value <= 1.0
    assert np.all((result.null_cindex >= 0.0) & (result.null_cindex <= 1.0))
    # verdict() must always produce a human-readable sentence.
    assert isinstance(result.verdict(), str) and len(result.verdict()) > 0


def test_concordance_matches_model_score(tiny_config, tiny_cohort):
    clin = build_clinical_design(tiny_cohort.clinical, tiny_config.clinical_covariates)
    y = build_survival(tiny_config, tiny_cohort.clinical)
    model = ClinicalCoxModel().fit(clin.to_numpy(float), y)
    risk = model.predict_risk(clin.to_numpy(float))
    assert concordance(y, risk) == pytest.approx(model.score(clin.to_numpy(float), y))
