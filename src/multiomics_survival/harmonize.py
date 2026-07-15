"""Batch-effect harmonisation across cohorts (TCGA vs METABRIC).

The two cohorts are measured on different platforms (RNA-seq vs microarray), so
their gene-expression distributions differ systematically. Before we can train
on one and validate on the other we must remove that *technical* variation while
preserving the *biological* variation.

Three strategies are provided:

* :func:`combat`         — parametric empirical-Bayes ComBat (Johnson, Li &
  Rabinovic, *Biostatistics* 2007). The reference method for microarray batch
  correction; also widely used for RNA-seq after a log transform.
* :func:`zscore_harmonize` — per-cohort z-scoring of every gene. Crude but
  robust: it removes per-cohort location/scale differences and needs no shared
  batch model. A perfectly defensible fallback when ComBat's assumptions look
  shaky or a batch is tiny.
* :func:`rank_harmonize`   — per-cohort rank / quantile-normal transform. The
  most conservative option: it keeps only the *ordering* of patients within a
  gene, discarding all scale information. Signal that survives this survives
  almost anything.

The public entry point is :func:`harmonize`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .utils import get_logger

LOGGER = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Empirical-Bayes helpers (parametric ComBat)
# --------------------------------------------------------------------------- #
def _aprior(delta_hat: np.ndarray) -> float:
    """Method-of-moments shape parameter of the Inverse-Gamma prior on scale."""
    m = float(np.mean(delta_hat))
    s2 = float(np.var(delta_hat, ddof=1))
    return (2.0 * s2 + m ** 2) / s2


def _bprior(delta_hat: np.ndarray) -> float:
    """Method-of-moments rate parameter of the Inverse-Gamma prior on scale."""
    m = float(np.mean(delta_hat))
    s2 = float(np.var(delta_hat, ddof=1))
    return (m * s2 + m ** 3) / s2


def _postmean(
    g_hat: np.ndarray, g_bar: float, n: np.ndarray, d_star: np.ndarray, t2: float
) -> np.ndarray:
    """Posterior mean of the batch location effect gamma."""
    return (t2 * n * g_hat + d_star * g_bar) / (t2 * n + d_star)


def _postvar(sum2: np.ndarray, n: np.ndarray, a: float, b: float) -> np.ndarray:
    """Posterior mean of the batch scale effect delta (Inverse-Gamma update)."""
    return (0.5 * sum2 + b) / (n / 2.0 + a - 1.0)


def _it_sol(
    sdata_batch: np.ndarray,
    g_hat: np.ndarray,
    d_hat: np.ndarray,
    g_bar: float,
    t2: float,
    a: float,
    b: float,
    tol: float = 1e-4,
    max_iter: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Iteratively solve for the EB posterior estimates (gamma*, delta*).

    Alternates the closed-form posterior mean of gamma and the Inverse-Gamma
    posterior of delta until both converge (relative change below ``tol``).

    Parameters
    ----------
    sdata_batch:
        Standardised data for ONE batch, shape (n_genes, n_samples_in_batch).
    g_hat, d_hat:
        Empirical location / scale estimates for this batch (per gene).
    g_bar, t2, a, b:
        Hyper-parameters of the priors for this batch.
    """
    n = np.full(g_hat.shape[0], sdata_batch.shape[1], dtype=float)  # samples per gene
    g_old = g_hat.copy()
    d_old = d_hat.copy()
    change = np.inf
    count = 0
    while change > tol and count < max_iter:
        g_new = _postmean(g_hat, g_bar, n, d_old, t2)
        sum2 = np.sum((sdata_batch - g_new[:, None]) ** 2, axis=1)
        d_new = _postvar(sum2, n, a, b)
        # Relative change, guarded against zero denominators.
        rel_g = np.max(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-8))
        rel_d = np.max(np.abs(d_new - d_old) / np.maximum(np.abs(d_old), 1e-8))
        change = float(max(rel_g, rel_d))
        g_old, d_old = g_new, d_new
        count += 1
    return g_old, d_old


# --------------------------------------------------------------------------- #
# Core ComBat on a genes x samples matrix
# --------------------------------------------------------------------------- #
def _combat_core(
    dat: np.ndarray,
    batch: np.ndarray,
    mod: np.ndarray | None = None,
) -> np.ndarray:
    """Parametric ComBat on a (n_genes, n_samples) matrix.

    Follows the algorithm of Johnson et al. (2007) as implemented in the R ``sva``
    package: (1) standardise genes against a batch+covariate linear model,
    (2) estimate per-batch location/scale effects, (3) shrink them towards their
    empirical-Bayes priors, (4) subtract the shrunken effects and un-standardise.

    Parameters
    ----------
    dat:
        Expression matrix, genes in rows, samples in columns.
    batch:
        Length-``n_samples`` array of batch labels.
    mod:
        Optional (n_samples, n_covariates) design of *biological* covariates to
        preserve. ``None`` corrects for batch only.
    """
    dat = np.asarray(dat, dtype=float)
    n_genes, n_array = dat.shape

    batch = np.asarray(batch)
    levels = np.unique(batch)
    n_batch = len(levels)
    batch_idx = [np.where(batch == lev)[0] for lev in levels]
    n_batches = np.array([len(ix) for ix in batch_idx], dtype=float)

    if n_batch < 2:
        LOGGER.warning("ComBat called with a single batch; returning data unchanged.")
        return dat.copy()

    # One-hot batch design (n_array x n_batch), optionally augmented with mod.
    batch_design = np.zeros((n_array, n_batch))
    for j, ix in enumerate(batch_idx):
        batch_design[ix, j] = 1.0
    design = batch_design if mod is None else np.hstack([batch_design, np.asarray(mod, float)])

    # (1) Standardise ------------------------------------------------------- #
    # Least-squares fit of every gene on the design.
    b_hat, *_ = np.linalg.lstsq(design, dat.T, rcond=None)   # (n_cov, n_genes)
    # Grand mean per gene = batch-size-weighted average of the batch means.
    grand_mean = (n_batches / n_array) @ b_hat[:n_batch, :]  # (n_genes,)

    # Pooled within-model variance per gene.
    residuals = dat - (design @ b_hat).T                     # (n_genes, n_array)
    var_pooled = np.sum(residuals ** 2, axis=1) / n_array    # (n_genes,)
    var_pooled = np.maximum(var_pooled, 1e-8)

    # Standardised mean: grand mean + preserved covariate part (batch zeroed).
    stand_mean = np.tile(grand_mean[:, None], (1, n_array))
    if mod is not None:
        tmp = design.copy()
        tmp[:, :n_batch] = 0.0
        stand_mean = stand_mean + (tmp @ b_hat).T

    s_data = (dat - stand_mean) / np.sqrt(var_pooled)[:, None]

    # (2) Empirical batch effects ------------------------------------------ #
    gamma_hat = np.linalg.lstsq(batch_design, s_data.T, rcond=None)[0]  # (n_batch, n_genes)
    delta_hat = np.vstack(
        [np.var(s_data[:, ix], axis=1, ddof=1) for ix in batch_idx]
    )  # (n_batch, n_genes)
    delta_hat = np.maximum(delta_hat, 1e-8)

    # (3) EB priors and shrinkage ------------------------------------------ #
    gamma_bar = np.mean(gamma_hat, axis=1)                 # (n_batch,)
    t2 = np.var(gamma_hat, axis=1, ddof=1)                 # (n_batch,)
    a_prior = np.array([_aprior(delta_hat[b]) for b in range(n_batch)])
    b_prior = np.array([_bprior(delta_hat[b]) for b in range(n_batch)])

    gamma_star = np.empty_like(gamma_hat)
    delta_star = np.empty_like(delta_hat)
    for b in range(n_batch):
        g_star, d_star = _it_sol(
            s_data[:, batch_idx[b]],
            gamma_hat[b],
            delta_hat[b],
            float(gamma_bar[b]),
            float(t2[b]),
            float(a_prior[b]),
            float(b_prior[b]),
        )
        gamma_star[b] = g_star
        delta_star[b] = np.maximum(d_star, 1e-8)

    # (4) Adjust and un-standardise ---------------------------------------- #
    bayes = s_data.copy()
    for b in range(n_batch):
        ix = batch_idx[b]
        bayes[:, ix] = (bayes[:, ix] - gamma_star[b][:, None]) / np.sqrt(delta_star[b])[:, None]
    adjusted = bayes * np.sqrt(var_pooled)[:, None] + stand_mean
    return adjusted


# --------------------------------------------------------------------------- #
# Public, DataFrame-friendly wrappers
# --------------------------------------------------------------------------- #
def combat(
    frames: dict[str, pd.DataFrame],
    covariates: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Harmonise several cohorts with parametric ComBat.

    Parameters
    ----------
    frames:
        ``{cohort_key: DataFrame(samples x genes)}``. Every frame MUST share the
        same, identically ordered gene columns (use :func:`data.align_genes`).
    covariates:
        Optional ``{cohort_key: DataFrame(samples x covariates)}`` of biological
        covariates to preserve. All cohorts must share the same covariate
        columns.

    Returns
    -------
    dict
        The harmonised frames, keyed exactly like the input.
    """
    keys = list(frames.keys())
    gene_cols = frames[keys[0]].columns
    for k in keys[1:]:
        if not frames[k].columns.equals(gene_cols):
            raise ValueError("All cohorts must share identical, ordered gene columns")

    stacked = pd.concat([frames[k] for k in keys], axis=0)
    batch = np.concatenate([[k] * frames[k].shape[0] for k in keys])

    mod = None
    if covariates is not None:
        cov_cols = covariates[keys[0]].columns
        mod = pd.concat([covariates[k] for k in keys], axis=0)[cov_cols].to_numpy(float)

    LOGGER.info("ComBat harmonising %d cohorts (%d samples, %d genes)",
                len(keys), stacked.shape[0], stacked.shape[1])
    adjusted = _combat_core(stacked.to_numpy(float).T, batch, mod).T  # samples x genes

    out: dict[str, pd.DataFrame] = {}
    start = 0
    for k in keys:
        n = frames[k].shape[0]
        block = adjusted[start : start + n]
        out[k] = pd.DataFrame(block, index=frames[k].index, columns=gene_cols)
        start += n
    return out


def zscore_harmonize(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Per-cohort z-score every gene (robust fallback for ComBat).

    Each cohort is standardised *independently*, so cross-cohort location/scale
    differences vanish by construction. No shared batch model is fitted, which
    makes this safe even when a cohort is small.
    """
    LOGGER.info("Harmonising %d cohorts by per-cohort z-scoring", len(frames))
    out: dict[str, pd.DataFrame] = {}
    for key, df in frames.items():
        mu = df.mean(axis=0)
        sd = df.std(axis=0).replace(0, 1.0)
        out[key] = (df - mu) / sd
    return out


def rank_harmonize(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Per-cohort rank / quantile-normal transform of every gene.

    Converts each gene's values, within a cohort, to their ranks and then to
    normal scores via the probit of the (rank-0.5)/n plotting positions. Keeps
    only the ordering of patients — the most platform-agnostic representation.
    """
    LOGGER.info("Harmonising %d cohorts by per-cohort rank-normalisation", len(frames))
    out: dict[str, pd.DataFrame] = {}
    for key, df in frames.items():
        n = df.shape[0]
        ranks = df.rank(axis=0, method="average")
        quantiles = (ranks - 0.5) / n
        normal_scores = pd.DataFrame(
            stats.norm.ppf(quantiles.to_numpy()),
            index=df.index,
            columns=df.columns,
        )
        out[key] = normal_scores
    return out


def harmonize(
    frames: dict[str, pd.DataFrame],
    method: str = "combat",
    covariates: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Dispatch to a harmonisation strategy by name.

    Parameters
    ----------
    method:
        One of ``"combat"``, ``"zscore"`` or ``"rank"``.
    """
    method = method.lower()
    if method == "combat":
        return combat(frames, covariates=covariates)
    if method in ("zscore", "z-score", "z"):
        return zscore_harmonize(frames)
    if method == "rank":
        return rank_harmonize(frames)
    raise ValueError(f"Unknown harmonisation method: {method!r}")
