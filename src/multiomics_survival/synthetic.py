"""Offline synthetic multi-omic cohorts with *genuine* right-censored survival.

Why this module exists
----------------------
The real data lives on cBioPortal and needs network access. To let the whole
pipeline run end-to-end offline — and to give the reviewer a ground truth to
check the methodology against — we simulate two cohorts from a single shared
generative model:

* **Cohort A** ("TCGA-like"): the discovery cohort, measured on its native
  platform (essentially the latent expression plus small measurement noise).
* **Cohort B** ("METABRIC-like"): an *independent* set of patients whose
  measured expression is passed through a **platform shift** (per-gene affine
  rescaling + compression + extra noise). The underlying biology (which genes
  matter, and how much) is identical, but the measurement scale differs — this
  is exactly what makes external validation hard and produces the expected
  C-index drop.

The generative model is deliberately honest about the science:

* Only a *handful* of genes (``n_true_genes``) truly carry prognostic signal,
  and each carries only a little. The bulk of the ~2000 genes are pure noise.
* Age and stage carry the *majority* of the prognostic signal. This is why a
  clinical-only model is hard to beat and why omics "add little" — the central
  message of the project.
* Methylation is generated as a noisy, redundant readout of expression, so it
  carries essentially no signal *beyond* expression. Adding methylation should
  therefore not help — again, by design.
* Survival is drawn from a **Weibull–Cox** model and then **right-censored**,
  so downstream code must treat it as censored (never as regression on time).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .utils import get_logger, make_rng, save_json

LOGGER = get_logger(__name__)

# The five canonical PAM50 intrinsic subtypes (BRCA), with roughly realistic
# marginal frequencies (LumA is the most common).
PAM50_SUBTYPES: tuple[str, ...] = ("LumA", "LumB", "Her2", "Basal", "Normal")
PAM50_FREQ: tuple[float, ...] = (0.45, 0.20, 0.12, 0.18, 0.05)

STAGES: tuple[str, ...] = ("Stage I", "Stage II", "Stage III", "Stage IV")


# --------------------------------------------------------------------------- #
# The shared generative model (fixed once, then both cohorts are sampled from it)
# --------------------------------------------------------------------------- #
@dataclass
class GenerativeModel:
    """Ground-truth parameters shared by every cohort we simulate."""

    gene_names: list[str]
    true_gene_idx: np.ndarray          # indices of the prognostic genes
    betas: np.ndarray                  # length n_genes, non-zero only on true genes
    marker_gene_idx: np.ndarray        # indices of PAM50-like marker genes
    subtype_marker_means: np.ndarray   # (n_subtypes, n_marker_genes) offsets
    weibull_shape: float
    weibull_scale: float               # baseline scale (eta == 0) in months

    @property
    def n_genes(self) -> int:
        return len(self.gene_names)


def _rescale_to_std(x: np.ndarray, target_std: float) -> np.ndarray:
    """Return ``x`` rescaled (multiplicatively) to have standard deviation ``target_std``."""
    s = float(np.std(x))
    if s <= 0:
        return x
    return x * (target_std / s)


def build_generative_model(config: Config, rng: np.random.Generator) -> GenerativeModel:
    """Draw the ground-truth parameters shared across cohorts."""
    n_genes = config.synthetic.n_genes
    n_true = config.synthetic.n_true_genes
    n_marker = config.synthetic.n_marker_genes

    gene_names = [f"GENE_{i:04d}" for i in range(n_genes)]

    # Disjoint sets: prognostic ("true") genes and PAM50 marker genes.
    all_idx = rng.permutation(n_genes)
    true_gene_idx = np.sort(all_idx[:n_true])
    marker_gene_idx = np.sort(all_idx[n_true : n_true + n_marker])

    # Per-gene log-hazard coefficients: small, mixed-sign effects with a few
    # slightly stronger genes so a penalised model can actually recover some.
    betas = np.zeros(n_genes, dtype=float)
    signs = rng.choice([-1.0, 1.0], size=n_true)
    magnitudes = rng.uniform(0.06, 0.20, size=n_true)
    betas[true_gene_idx] = signs * magnitudes

    # Subtype-specific marker offsets: each subtype gets a distinct pattern so
    # PAM50 classification (Task A) is learnable to ~0.85-0.92 balanced accuracy.
    n_subtypes = len(PAM50_SUBTYPES)
    subtype_marker_means = rng.normal(0.0, 1.3, size=(n_subtypes, n_marker))

    # Weibull baseline: choose the scale so the baseline median matches the
    # requested median survival. For Weibull(shape=k, scale=lambda),
    # median = lambda * (ln 2)^(1/k).
    k = config.synthetic.baseline_weibull_shape
    weibull_scale = config.synthetic.median_survival_months / (np.log(2.0) ** (1.0 / k))

    return GenerativeModel(
        gene_names=gene_names,
        true_gene_idx=true_gene_idx,
        betas=betas,
        marker_gene_idx=marker_gene_idx,
        subtype_marker_means=subtype_marker_means,
        weibull_shape=k,
        weibull_scale=weibull_scale,
    )


# --------------------------------------------------------------------------- #
# Sampling one cohort
# --------------------------------------------------------------------------- #
def _platform_shift(latent: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a METABRIC-like platform shift to a latent expression matrix.

    Microarray vs RNA-seq differ in per-gene gain/offset and in dynamic-range
    compression. We model that as a per-gene affine map followed by a mild
    ``tanh`` compression and extra measurement noise. Crucially the *ordering*
    of patients within a gene is largely preserved, so the biological signal
    survives — attenuated — which is what produces a realistic external drop
    rather than a total collapse.
    """
    n_genes = latent.shape[1]
    gain = rng.uniform(0.6, 1.4, size=n_genes)
    offset = rng.normal(0.0, 0.5, size=n_genes)
    shifted = latent * gain + offset
    shifted = 1.5 * np.tanh(shifted / 1.5)          # dynamic-range compression
    shifted = shifted + rng.normal(0.0, 0.35, size=latent.shape)  # extra noise
    return shifted


def sample_cohort(
    model: GenerativeModel,
    n_patients: int,
    config: Config,
    rng: np.random.Generator,
    platform_shift: bool,
    id_prefix: str,
) -> dict[str, pd.DataFrame]:
    """Sample one cohort (expression, methylation, clinical) from ``model``.

    Returns a dict with keys ``"expression"``, ``"methylation"`` and
    ``"clinical"`` — each a DataFrame indexed by sample id.
    """
    n_genes = model.n_genes
    sample_ids = [f"{id_prefix}-{i:04d}" for i in range(n_patients)]

    # ---- Latent ("true") expression -------------------------------------- #
    # Base standard-normal expression; prognostic ("true") genes stay ~N(0,1).
    latent = rng.standard_normal((n_patients, n_genes))

    # ---- PAM50 subtypes and their marker signatures ---------------------- #
    subtype_codes = rng.choice(len(PAM50_SUBTYPES), size=n_patients, p=PAM50_FREQ)
    subtypes = np.array(PAM50_SUBTYPES)[subtype_codes]
    latent[:, model.marker_gene_idx] += model.subtype_marker_means[subtype_codes]

    # ---- Clinical covariates (with mild, realistic subtype dependence) --- #
    # Basal tumours skew younger and higher grade; stage is broadly spread.
    younger = (subtypes == "Basal").astype(float) * 4.0
    age = rng.normal(61.0, 13.0, size=n_patients) - younger
    age = np.clip(age, 28.0, 90.0)

    stage_probs = np.array([0.28, 0.42, 0.22, 0.08])
    stage_codes = rng.choice(4, size=n_patients, p=stage_probs)          # 0..3
    stage_num = stage_codes + 1                                          # 1..4
    stage_label = np.array(STAGES)[stage_codes]

    # Grade 1..3; Basal / Her2 shifted towards grade 3.
    high_grade = np.isin(subtypes, ["Basal", "Her2"]).astype(float)
    grade_logits = np.stack(
        [
            np.full(n_patients, 0.5) - high_grade,       # grade 1
            np.full(n_patients, 1.0),                    # grade 2
            np.full(n_patients, 0.5) + 1.2 * high_grade,  # grade 3
        ],
        axis=1,
    )
    grade_probs = np.exp(grade_logits)
    grade_probs /= grade_probs.sum(axis=1, keepdims=True)
    grade_num = np.array(
        [rng.choice([1, 2, 3], p=grade_probs[i]) for i in range(n_patients)]
    )

    # ---- Linear predictor (log hazard ratio) ----------------------------- #
    # Omic contribution: small, from the true genes only.
    eta_omic = latent @ model.betas
    eta_omic = _rescale_to_std(eta_omic - eta_omic.mean(), target_std=0.35)

    # Clinical contribution: the MAJORITY of the signal, so a clinical-only
    # model is genuinely hard to beat.
    eta_clin = (
        0.9 * (age - 60.0) / 10.0
        + 0.8 * (stage_num - 2.0)
        + 0.4 * (grade_num - 2.0)
    )
    eta_clin = _rescale_to_std(eta_clin - eta_clin.mean(), target_std=0.55)

    eta = eta_omic + eta_clin
    eta = eta - eta.mean()

    # ---- Weibull–Cox event times ----------------------------------------- #
    # Inverse-CDF sampling: with cumulative hazard H(t) = (t/scale)^k * exp(eta)
    # and U ~ Uniform(0,1), setting H(T) = -log U gives
    #     T = scale * ( -log(U) * exp(-eta) )^(1/k).
    u = rng.uniform(1e-9, 1.0, size=n_patients)
    k = model.weibull_shape
    true_time = model.weibull_scale * (-np.log(u) * np.exp(-eta)) ** (1.0 / k)

    # ---- Right-censoring at a controlled event fraction ------------------ #
    # We want P(event) == event_fraction. Draw independent censoring times
    # C = s * E with E ~ Exp(1). Then event <=> T <= C <=> T/E <= s, and the
    # event fraction is monotone in s, so the exact quantile of T/E hits the
    # target fraction with no search. This is *random* (uninformative)
    # censoring — the correct assumption for standard survival models.
    exp_draw = rng.exponential(1.0, size=n_patients)
    ratio = true_time / np.maximum(exp_draw, 1e-9)
    s = float(np.quantile(ratio, config.synthetic.event_fraction))
    cens_time = s * exp_draw

    observed_time = np.minimum(true_time, cens_time)
    event = (true_time <= cens_time).astype(int)
    observed_time = np.round(np.clip(observed_time, 0.1, None), 1)

    # ---- Measured expression --------------------------------------------- #
    if platform_shift:
        expr_measured = _platform_shift(latent, rng)
    else:
        expr_measured = latent + rng.normal(0.0, 0.2, size=latent.shape)

    # ---- Methylation: noisy, *anti-correlated* readout of expression ----- #
    # Promoter methylation tends to silence expression, so we invert. The key
    # point: methylation carries no signal BEYOND expression (it is redundant),
    # so "adding methylation" should not help — by construction.
    meth_latent = -0.8 * latent + rng.normal(0.0, 0.6, size=latent.shape)
    methylation = 1.0 / (1.0 + np.exp(-meth_latent))           # beta values in (0,1)

    # ---- Assemble DataFrames --------------------------------------------- #
    expression_df = pd.DataFrame(expr_measured, index=sample_ids, columns=model.gene_names)
    methylation_df = pd.DataFrame(methylation, index=sample_ids, columns=model.gene_names)
    clinical_df = pd.DataFrame(
        {
            "age": np.round(age, 1),
            "stage": stage_label,
            "grade": grade_num,
            "PAM50": subtypes,
            config.survival.time_column: observed_time,
            config.survival.event_column: event,
        },
        index=sample_ids,
    )
    expression_df.index.name = "SAMPLE_ID"
    methylation_df.index.name = "SAMPLE_ID"
    clinical_df.index.name = "SAMPLE_ID"

    return {
        "expression": expression_df,
        "methylation": methylation_df,
        "clinical": clinical_df,
    }


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def _write_cohort(cohort: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort["expression"].to_csv(out_dir / "expression.csv")
    cohort["methylation"].to_csv(out_dir / "methylation.csv")
    cohort["clinical"].to_csv(out_dir / "clinical.csv")


def generate_synthetic_data(
    config: Config, write: bool = True
) -> dict[str, dict[str, pd.DataFrame]]:
    """Generate cohorts A (TCGA-like) and B (METABRIC-like) and optionally write them.

    Parameters
    ----------
    config:
        The run configuration.
    write:
        When ``True`` (default) the cohorts are written under
        ``<data_dir>/<cohort_key>/`` as ``expression.csv``, ``methylation.csv``
        and ``clinical.csv``; the ground-truth parameters are dumped to
        ``<data_dir>/synthetic_truth.json``.

    Returns
    -------
    dict
        ``{"tcga": {...}, "metabric": {...}}`` mapping cohort keys to their
        expression/methylation/clinical DataFrames.
    """
    LOGGER.info("Generating synthetic multi-omic cohorts (seed=%d)", config.seed)

    # Independent RNG streams: one for the shared model, one per cohort.
    model_rng = make_rng(config.seed)
    rng_a = make_rng(config.seed + 1)
    rng_b = make_rng(config.seed + 2)

    model = build_generative_model(config, model_rng)

    n_a = config.synthetic.n_patients
    n_b = max(1, int(round(config.synthetic.n_patients * 0.9)))  # METABRIC ~ similar size

    cohort_a = sample_cohort(
        model, n_a, config, rng_a, platform_shift=False, id_prefix="TCGA-SYN"
    )
    cohort_b = sample_cohort(
        model,
        n_b,
        config,
        rng_b,
        platform_shift=config.synthetic.platform_shift,
        id_prefix="MB-SYN",
    )

    for key, cohort in (("tcga", cohort_a), ("metabric", cohort_b)):
        ev = cohort["clinical"][config.survival.event_column].mean()
        LOGGER.info(
            "  cohort '%s': n=%d, genes=%d, event rate=%.1f%%",
            key,
            cohort["clinical"].shape[0],
            cohort["expression"].shape[1],
            100.0 * ev,
        )

    if write:
        config.paths.ensure()
        _write_cohort(cohort_a, config.paths.data_dir / "tcga")
        _write_cohort(cohort_b, config.paths.data_dir / "metabric")
        save_json(
            {
                "n_genes": model.n_genes,
                "true_gene_idx": model.true_gene_idx.tolist(),
                "true_gene_names": [model.gene_names[i] for i in model.true_gene_idx],
                "betas_true": model.betas[model.true_gene_idx].tolist(),
                "marker_gene_names": [model.gene_names[i] for i in model.marker_gene_idx],
                "weibull_shape": model.weibull_shape,
                "weibull_scale": model.weibull_scale,
            },
            config.paths.data_dir / "synthetic_truth.json",
        )
        LOGGER.info("Synthetic data written under %s", config.paths.data_dir)

    return {"tcga": cohort_a, "metabric": cohort_b}


def _build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic multi-omic cohorts.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: ``python -m multiomics_survival.synthetic --config ...``."""
    from .config import load_config
    from .utils import set_seed

    args = _build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    set_seed(config.seed)
    generate_synthetic_data(config, write=True)


if __name__ == "__main__":  # pragma: no cover
    main()
