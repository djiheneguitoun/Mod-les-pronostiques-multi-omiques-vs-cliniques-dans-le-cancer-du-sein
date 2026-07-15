"""Typed configuration objects and a YAML loader.

The configuration is expressed as a small tree of frozen dataclasses so that
downstream code enjoys attribute access and IDE autocompletion instead of
stringly-typed dictionary lookups. ``load_config`` reads ``configs/default.yaml``
(or any override) and materialises the tree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# --------------------------------------------------------------------------- #
# Leaf configuration blocks
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PathsConfig:
    """Where inputs and outputs live (relative to the working directory)."""

    data_dir: Path
    results_dir: Path
    figures_dir: Path

    def ensure(self) -> None:
        """Create every output directory if it does not already exist."""
        for p in (self.data_dir, self.results_dir, self.figures_dir):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class CohortConfig:
    """A single cohort: its cBioPortal study id and a human-readable label."""

    name: str
    label: str


@dataclass(frozen=True)
class SurvivalConfig:
    """Column names for the right-censored survival endpoint."""

    time_column: str
    event_column: str


@dataclass(frozen=True)
class FeaturesConfig:
    n_top_genes: int
    modalities: list[str]


@dataclass(frozen=True)
class CVConfig:
    n_splits_outer: int
    n_splits_inner: int
    n_repeats: int
    n_bootstrap: int


@dataclass(frozen=True)
class ElasticNetConfig:
    l1_ratio_grid: list[float]
    n_alphas: int
    alpha_min_ratio: float
    max_iter: int


@dataclass(frozen=True)
class RSFConfig:
    n_estimators: int
    min_samples_leaf: int
    max_features: str
    n_jobs: int


@dataclass(frozen=True)
class RandomSignaturesConfig:
    n_random_signatures: int
    signature_size: int | None


@dataclass(frozen=True)
class EnrichmentConfig:
    gene_set_library: str
    enabled: bool


@dataclass(frozen=True)
class SyntheticConfig:
    n_patients: int
    n_genes: int
    n_true_genes: int
    n_marker_genes: int
    event_fraction: float
    baseline_weibull_shape: float
    median_survival_months: float
    platform_shift: bool


# --------------------------------------------------------------------------- #
# Root configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    """The complete, validated configuration for a run."""

    seed: int
    paths: PathsConfig
    cohorts: dict[str, CohortConfig]
    survival: SurvivalConfig
    clinical_covariates: list[str]
    features: FeaturesConfig
    cv: CVConfig
    elastic_net: ElasticNetConfig
    rsf: RSFConfig
    random_signatures: RandomSignaturesConfig
    enrichment: EnrichmentConfig
    synthetic: SyntheticConfig
    # The path the config was loaded from (handy for logging / provenance).
    source_path: Path | None = field(default=None)

    @property
    def signature_size(self) -> int:
        """Size of the random signatures; defaults to ``features.n_top_genes``."""
        if self.random_signatures.signature_size is not None:
            return int(self.random_signatures.signature_size)
        return int(self.features.n_top_genes)


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #
def _as_path(value: str | Path) -> Path:
    return Path(value).expanduser()


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    """Read a YAML file and build a :class:`Config`.

    Parameters
    ----------
    path:
        Path to a YAML configuration file.

    Returns
    -------
    Config
        A fully materialised, frozen configuration tree.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    paths = PathsConfig(
        data_dir=_as_path(raw["paths"]["data_dir"]),
        results_dir=_as_path(raw["paths"]["results_dir"]),
        figures_dir=_as_path(raw["paths"]["figures_dir"]),
    )

    cohorts = {
        key: CohortConfig(name=value["name"], label=value["label"])
        for key, value in raw["cohorts"].items()
    }

    survival = SurvivalConfig(
        time_column=raw["survival"]["time_column"],
        event_column=raw["survival"]["event_column"],
    )

    features = FeaturesConfig(
        n_top_genes=int(raw["features"]["n_top_genes"]),
        modalities=list(raw["features"]["modalities"]),
    )

    cv = CVConfig(
        n_splits_outer=int(raw["cv"]["n_splits_outer"]),
        n_splits_inner=int(raw["cv"]["n_splits_inner"]),
        n_repeats=int(raw["cv"].get("n_repeats", 1)),
        n_bootstrap=int(raw["cv"].get("n_bootstrap", 1000)),
    )

    elastic_net = ElasticNetConfig(
        l1_ratio_grid=[float(x) for x in raw["elastic_net"]["l1_ratio_grid"]],
        n_alphas=int(raw["elastic_net"]["n_alphas"]),
        alpha_min_ratio=float(raw["elastic_net"]["alpha_min_ratio"]),
        max_iter=int(raw["elastic_net"]["max_iter"]),
    )

    rsf = RSFConfig(
        n_estimators=int(raw["rsf"]["n_estimators"]),
        min_samples_leaf=int(raw["rsf"]["min_samples_leaf"]),
        max_features=str(raw["rsf"]["max_features"]),
        n_jobs=int(raw["rsf"].get("n_jobs", 1)),
    )

    random_signatures = RandomSignaturesConfig(
        n_random_signatures=int(raw["random_signatures"]["n_random_signatures"]),
        signature_size=(
            None
            if raw["random_signatures"].get("signature_size") in (None, "null")
            else int(raw["random_signatures"]["signature_size"])
        ),
    )

    enrichment = EnrichmentConfig(
        gene_set_library=str(raw["enrichment"]["gene_set_library"]),
        enabled=bool(raw["enrichment"]["enabled"]),
    )

    synthetic = SyntheticConfig(
        n_patients=int(raw["synthetic"]["n_patients"]),
        n_genes=int(raw["synthetic"]["n_genes"]),
        n_true_genes=int(raw["synthetic"]["n_true_genes"]),
        n_marker_genes=int(raw["synthetic"]["n_marker_genes"]),
        event_fraction=float(raw["synthetic"]["event_fraction"]),
        baseline_weibull_shape=float(raw["synthetic"]["baseline_weibull_shape"]),
        median_survival_months=float(raw["synthetic"]["median_survival_months"]),
        platform_shift=bool(raw["synthetic"]["platform_shift"]),
    )

    return Config(
        seed=int(raw["seed"]),
        paths=paths,
        cohorts=cohorts,
        survival=survival,
        clinical_covariates=list(raw["clinical_covariates"]),
        features=features,
        cv=cv,
        elastic_net=elastic_net,
        rsf=rsf,
        random_signatures=random_signatures,
        enrichment=enrichment,
        synthetic=synthetic,
        source_path=path,
    )
