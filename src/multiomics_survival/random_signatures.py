"""The Venet test: is our signature better than random genes of the same size?

Venet, Dhanasekaran, Aliferis & Sander (PLoS Comput Biol, 2011),
"Most random gene expression signatures are significantly associated with breast
cancer outcome", showed that in breast cancer a *randomly chosen* set of genes
is, more often than not, as prognostic as published signatures. The reason is
that a large fraction of the transcriptome tracks proliferation, which tracks
outcome — so "being associated with survival" is almost the default, not
evidence of a special signature.

The test implemented here is therefore the single most important sanity check in
the whole project. If our signature does not sit in the top ~5% of the random
null, we must SAY SO. That honest paragraph is worth more than three extra
models.

Protocol (leakage-controlled, applied identically to every signature)
--------------------------------------------------------------------
1. Split patients ONCE into a train and a test set (stratified on the event).
2. Define the real signature:
     * an externally supplied gene list, OR
     * the pipeline's own top-k univariate genes, selected on the TRAIN set only.
3. Score any gene set with a single, fixed recipe:
     * per-gene hazard direction (sign) estimated on TRAIN,
     * per-gene standardisation using TRAIN mean/std,
     * signature score on the TEST set = mean of (sign x standardised expression),
     * C-index of that score against the TEST survival.
4. Build the null by scoring ``n_random`` random gene sets of the SAME size, and
   locate the real signature's percentile in that null.

Because every signature is evaluated out-of-sample on the same TEST set with the
same recipe, the only thing that differs between "real" and "random" is which
genes are in the set — exactly the comparison Venet argued for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Config
from .nested_cv import select_top_genes, univariate_cox_scores
from .survival_models import concordance
from .utils import get_logger, make_rng

LOGGER = get_logger(__name__)


@dataclass
class VenetResult:
    """Outcome of the random-signature test."""

    real_cindex: float
    null_cindex: np.ndarray            # C-index of each random signature (test set)
    signature_size: int
    n_random: int
    percentile: float                  # fraction of random signatures below the real one
    p_value: float                     # fraction of random signatures >= the real one
    is_top5: bool                      # real signature in the top 5% of the null?
    real_genes: list[str]

    def verdict(self) -> str:
        """A blunt, human-readable one-liner about the result."""
        if self.is_top5:
            return (
                f"Signature C-index {self.real_cindex:.3f} sits at the "
                f"{100 * self.percentile:.1f}th percentile of the random null "
                f"(top 5%): it beats random gene sets of the same size."
            )
        return (
            f"Signature C-index {self.real_cindex:.3f} sits at only the "
            f"{100 * self.percentile:.1f}th percentile of the random null "
            f"(p={self.p_value:.3f}): it is NOT distinguishable from a random "
            f"signature of the same size. Per Venet et al. (2011), this is the "
            f"common outcome and must be reported honestly."
        )


def _signature_scores_on_test(
    Z_test: np.ndarray, signs: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """Signature score on the test set = mean of (sign x standardised expression)."""
    return np.mean(Z_test[:, columns] * signs[columns], axis=1)


def venet_random_signature_test(
    X_expr: pd.DataFrame,
    y: np.ndarray,
    config: Config,
    signature_genes: list[str] | None = None,
    n_random: int | None = None,
    signature_size: int | None = None,
    test_size: float = 0.3,
) -> VenetResult:
    """Run the Venet random-signature test.

    Parameters
    ----------
    X_expr:
        Expression matrix (samples x genes), harmonised/normalised upstream.
    y:
        Structured survival array aligned to ``X_expr``.
    signature_genes:
        Optional fixed gene list to test. If ``None``, the pipeline selects its
        own top-k signature on the training split.
    n_random:
        Number of random signatures (defaults to config).
    signature_size:
        Size of the (real and random) signatures (defaults to config).
    test_size:
        Fraction of patients held out for evaluation.
    """
    n_random = int(n_random if n_random is not None else config.random_signatures.n_random_signatures)
    k = int(signature_size if signature_size is not None else config.signature_size)

    gene_names = list(X_expr.columns)
    X = X_expr.to_numpy(dtype=float)
    n_genes = X.shape[1]
    k = min(k, n_genes)

    # ---- One stratified train/test split -------------------------------- #
    event = np.asarray(y["event"]).astype(int)
    idx = np.arange(X.shape[0])
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=config.seed, stratify=event
    )
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    # ---- Fixed scoring ingredients, learned on TRAIN only --------------- #
    # Per-gene hazard direction (sign of the univariate Cox score).
    signs = np.sign(univariate_cox_scores(X_tr, y_tr))
    signs[signs == 0] = 1.0
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0] = 1.0
    Z_te = (X_te - mu) / sd  # standardise TEST with TRAIN statistics

    # ---- Real signature -------------------------------------------------- #
    if signature_genes is not None:
        name_to_col = {g: i for i, g in enumerate(gene_names)}
        real_cols = np.array([name_to_col[g] for g in signature_genes if g in name_to_col])
        if real_cols.size == 0:
            raise ValueError("None of the supplied signature_genes are in X_expr")
        k = real_cols.size
    else:
        # Select on TRAIN only, then evaluate on TEST — mirrors the pipeline and
        # removes selection optimism from the comparison.
        real_cols = select_top_genes(X_tr, y_tr, k)

    real_genes = [gene_names[i] for i in real_cols]
    real_score = _signature_scores_on_test(Z_te, signs, real_cols)
    real_cindex = concordance(y_te, real_score)

    # ---- Null distribution ---------------------------------------------- #
    LOGGER.info(
        "Venet test: %d random signatures of size %d; real C-index=%.3f",
        n_random, k, real_cindex,
    )
    rng = make_rng(config.seed + 12345)
    null = np.empty(n_random, dtype=float)
    for i in range(n_random):
        cols = rng.choice(n_genes, size=k, replace=False)
        score = _signature_scores_on_test(Z_te, signs, cols)
        try:
            null[i] = concordance(y_te, score)
        except Exception:  # pragma: no cover - degenerate score
            null[i] = 0.5

    percentile = float(np.mean(null < real_cindex))
    p_value = float(np.mean(null >= real_cindex))
    is_top5 = percentile >= 0.95

    result = VenetResult(
        real_cindex=float(real_cindex),
        null_cindex=null,
        signature_size=int(k),
        n_random=int(n_random),
        percentile=percentile,
        p_value=p_value,
        is_top5=bool(is_top5),
        real_genes=real_genes,
    )
    LOGGER.info(result.verdict())
    return result
