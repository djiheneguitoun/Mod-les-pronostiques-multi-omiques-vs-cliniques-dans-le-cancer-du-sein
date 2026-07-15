"""Data loading, gene alignment, normalisation and clinical design construction.

Conventions
-----------
* Every omic matrix is **samples x features** (patients in rows, genes in
  columns), indexed by sample id. This matches scikit-learn's ``(n_samples,
  n_features)`` expectation directly.
* Clinical tables are indexed by the same sample ids and contain at least the
  survival columns plus whatever covariates ``config.clinical_covariates`` asks
  for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .utils import build_surv, get_logger

LOGGER = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Container
# --------------------------------------------------------------------------- #
@dataclass
class Cohort:
    """A single cohort's aligned omics + clinical data."""

    key: str
    expression: pd.DataFrame            # samples x genes
    methylation: pd.DataFrame | None    # samples x genes (or None)
    clinical: pd.DataFrame              # samples x clinical columns

    @property
    def samples(self) -> pd.Index:
        return self.expression.index

    @property
    def genes(self) -> pd.Index:
        return self.expression.columns

    def n_samples(self) -> int:
        return self.expression.shape[0]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_cohort(config: Config, key: str, require_methylation: bool = False) -> Cohort:
    """Load one cohort from ``<data_dir>/<key>/``.

    Expects ``expression.csv``, ``clinical.csv`` and (optionally)
    ``methylation.csv`` as written by :mod:`synthetic` or :mod:`download`.
    The three tables are aligned on their common set of sample ids.
    """
    cohort_dir = config.paths.data_dir / key
    expr_path = cohort_dir / "expression.csv"
    clin_path = cohort_dir / "clinical.csv"
    meth_path = cohort_dir / "methylation.csv"

    if not expr_path.exists() or not clin_path.exists():
        raise FileNotFoundError(
            f"Cohort '{key}' not found under {cohort_dir}. "
            f"Run the download step, or regenerate with `--synthetic`."
        )

    expression = pd.read_csv(expr_path, index_col=0)
    clinical = pd.read_csv(clin_path, index_col=0)

    methylation: pd.DataFrame | None = None
    if meth_path.exists():
        methylation = pd.read_csv(meth_path, index_col=0)
    elif require_methylation:
        raise FileNotFoundError(f"methylation.csv missing for cohort '{key}'")

    # Align every modality on the common set of samples (order = expression's).
    common = expression.index.intersection(clinical.index)
    if methylation is not None:
        common = common.intersection(methylation.index)
    common = expression.index[expression.index.isin(common)]  # keep expression order

    if len(common) == 0:
        raise ValueError(f"No overlapping samples across modalities for cohort '{key}'")

    expression = expression.loc[common]
    clinical = clinical.loc[common]
    if methylation is not None:
        methylation = methylation.loc[common]

    LOGGER.info(
        "Loaded cohort '%s': %d samples, %d genes%s",
        key,
        expression.shape[0],
        expression.shape[1],
        ", + methylation" if methylation is not None else "",
    )
    return Cohort(key=key, expression=expression, methylation=methylation, clinical=clinical)


# --------------------------------------------------------------------------- #
# Gene alignment across cohorts
# --------------------------------------------------------------------------- #
def align_genes(*frames: pd.DataFrame) -> list[pd.DataFrame]:
    """Restrict every DataFrame to the common set of columns (genes).

    The intersection is taken in the order of the *first* frame so that the
    resulting column order is stable and identical across cohorts — a
    precondition for training on one cohort and predicting on another.
    """
    if not frames:
        return []
    common = frames[0].columns
    for f in frames[1:]:
        common = common.intersection(f.columns)
    common = frames[0].columns[frames[0].columns.isin(common)]
    if len(common) == 0:
        raise ValueError("No genes in common across the provided cohorts")
    LOGGER.info("Aligned to %d common genes across %d cohorts", len(common), len(frames))
    return [f.loc[:, common] for f in frames]


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def log_cpm(counts: pd.DataFrame, prior_count: float = 1.0) -> pd.DataFrame:
    """log2 counts-per-million, for raw RNA-seq count matrices.

    ``log2( CPM + prior_count )`` where ``CPM = counts / library_size * 1e6``.
    Synthetic data is already on a log-like scale, so this is only used for real
    downloaded count matrices.
    """
    library_size = counts.sum(axis=1).replace(0, np.nan)
    cpm = counts.div(library_size, axis=0) * 1e6
    return np.log2(cpm + prior_count)


def zscore(
    df: pd.DataFrame,
    mean: pd.Series | None = None,
    std: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Per-column z-score standardisation.

    If ``mean`` / ``std`` are provided they are used as-is (e.g. statistics
    learned on a *training* fold and applied to a test fold — the leakage-safe
    pattern). Otherwise they are computed from ``df`` and returned so the caller
    can reuse them.
    """
    if mean is None:
        mean = df.mean(axis=0)
    if std is None:
        std = df.std(axis=0).replace(0, 1.0)
    standardised = (df - mean) / std
    return standardised, mean, std


# --------------------------------------------------------------------------- #
# Clinical design matrix
# --------------------------------------------------------------------------- #
_ROMAN_STAGE = {"I": 1, "II": 2, "III": 3, "IV": 4}


def parse_stage(value: object) -> float:
    """Map an AJCC stage label to an ordinal 1..4 (NaN when unparseable).

    Handles ``"Stage IIA"``, ``"STAGE III"``, ``"2"``, ``2`` etc. Sub-stage
    letters (A/B/C) are collapsed to their major stage.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).upper().strip()
    text = text.replace("STAGE", "").strip()
    # Plain integer forms.
    for token in ("4", "3", "2", "1"):
        if text.startswith(token):
            return float(token)
    # Roman numerals (longest first so "III"/"IV" win over "I"/"V").
    for roman in ("IV", "III", "II", "I"):
        if text.startswith(roman):
            return float(_ROMAN_STAGE[roman])
    return np.nan


def parse_grade(value: object) -> float:
    """Map a Nottingham grade label to an ordinal 1..3 (NaN when unparseable)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).upper().strip().replace("GRADE", "").replace("G", "").strip()
    for token in ("3", "2", "1"):
        if text.startswith(token):
            return float(token)
    return np.nan


def build_clinical_design(
    clinical: pd.DataFrame, covariates: list[str]
) -> pd.DataFrame:
    """Build a numeric clinical design matrix from raw clinical columns.

    * ``age``  -> float, mean-imputed
    * ``stage``-> ordinal 1..4 (via :func:`parse_stage`), median-imputed
    * ``grade``-> ordinal 1..3 (via :func:`parse_grade`), median-imputed
    * anything else -> coerced to numeric, median-imputed

    Returns a DataFrame indexed like ``clinical`` with one numeric column per
    requested covariate. Missing values are imputed so that Cox models never
    choke; the imputation is intentionally simple (constant per column) and is
    computed here on whatever data is passed in — inside cross-validation the
    caller passes only the training fold.
    """
    columns: dict[str, pd.Series] = {}
    for cov in covariates:
        if cov not in clinical.columns:
            raise KeyError(f"Clinical covariate '{cov}' not present in the clinical table")
        raw = clinical[cov]
        low = cov.lower()
        if low == "stage":
            series = raw.map(parse_stage)
        elif low == "grade":
            series = raw.map(parse_grade)
        else:
            series = pd.to_numeric(raw, errors="coerce")
        series = series.astype(float)
        fill = series.mean() if low == "age" else series.median()
        if np.isnan(fill):
            fill = 0.0
        columns[cov] = series.fillna(fill)

    design = pd.DataFrame(columns, index=clinical.index)
    return design


def build_survival(config: Config, clinical: pd.DataFrame) -> np.ndarray:
    """Build the scikit-survival structured array from a clinical table.

    Rows with a missing time or event are dropped *by the caller* beforehand;
    here we simply assemble the ``(event, time)`` structured array.
    """
    time = pd.to_numeric(clinical[config.survival.time_column], errors="coerce")
    event = pd.to_numeric(clinical[config.survival.event_column], errors="coerce")
    return build_surv(event.to_numpy(), time.to_numpy())


def drop_missing_survival(config: Config, cohort: Cohort) -> Cohort:
    """Return a copy of ``cohort`` with samples lacking survival info removed."""
    time = pd.to_numeric(cohort.clinical[config.survival.time_column], errors="coerce")
    event = pd.to_numeric(cohort.clinical[config.survival.event_column], errors="coerce")
    keep = time.notna() & event.notna() & (time > 0)
    if keep.all():
        return cohort
    LOGGER.info("Dropping %d samples with missing/invalid survival", int((~keep).sum()))
    idx = cohort.clinical.index[keep]
    meth = cohort.methylation.loc[idx] if cohort.methylation is not None else None
    return Cohort(
        key=cohort.key,
        expression=cohort.expression.loc[idx],
        methylation=meth,
        clinical=cohort.clinical.loc[idx],
    )
