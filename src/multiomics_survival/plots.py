"""Publication-style figures.

All figures are written to disk with a non-interactive backend so the module is
safe to import on a headless machine. Every function returns the path it wrote.

Figures
-------
* :func:`plot_kaplan_meier_by_risk` — KM curves for model-defined risk groups,
  with a log-rank p-value.
* :func:`plot_forest`               — hazard ratios with 95% CIs (clinical model).
* :func:`plot_cindex_comparison`    — C-index per model with bootstrap CIs.
* :func:`plot_random_signature_null`— the Venet null histogram with the real
  signature marked.

The Kaplan-Meier estimator and the log-rank test are implemented here from
first principles (no lifelines dependency) so the plotting module is fully
self-contained.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from .utils import ensure_dir, get_logger  # noqa: E402

LOGGER = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Non-parametric survival estimators (self-contained)
# --------------------------------------------------------------------------- #
def kaplan_meier(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier survival estimate.

    Returns ``(times, survival)`` step-function arrays starting at ``(0, 1)``.
    Censored observations remain in the risk set until their censoring time,
    which is precisely how right-censoring is meant to be handled.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    event_times = np.unique(time[event == 1])

    times = [0.0]
    surv = [1.0]
    s = 1.0
    for t in event_times:
        n_risk = int(np.sum(time >= t))
        d = int(np.sum((time == t) & (event == 1)))
        if n_risk > 0:
            s *= 1.0 - d / n_risk
        times.append(float(t))
        surv.append(s)
    return np.asarray(times), np.asarray(surv)


def logrank_test(
    time: np.ndarray, event: np.ndarray, group: np.ndarray
) -> tuple[float, float]:
    """Two-group log-rank test. Returns ``(chi2, p_value)`` on 1 degree of freedom."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    group = np.asarray(group).astype(bool)  # True == group 1

    event_times = np.unique(time[event == 1])
    o1 = e1 = var = 0.0
    for t in event_times:
        at_risk = time >= t
        n = int(at_risk.sum())
        n1 = int((at_risk & group).sum())
        d = int(((time == t) & (event == 1)).sum())
        d1 = int(((time == t) & (event == 1) & group).sum())
        if n == 0:
            continue
        e1 += d * n1 / n
        o1 += d1
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if var <= 0:
        return 0.0, 1.0
    z = (o1 - e1) / np.sqrt(var)
    chi2 = float(z ** 2)
    return chi2, float(stats.chi2.sf(chi2, df=1))


# --------------------------------------------------------------------------- #
# Kaplan-Meier by model-defined risk group
# --------------------------------------------------------------------------- #
def plot_kaplan_meier_by_risk(
    y: np.ndarray,
    risk: np.ndarray,
    out_path: str | Path,
    title: str = "Kaplan-Meier by predicted risk group",
) -> Path:
    """Median-split KM curves for a predicted risk score, with a log-rank p-value.

    Patients are split at the median predicted risk into "Low risk" and
    "High risk" groups; well-calibrated risk predictions should separate the two
    survival curves.
    """
    out_path = Path(out_path)
    time = np.asarray(y["time"], dtype=float)
    event = np.asarray(y["event"]).astype(int)
    risk = np.asarray(risk, dtype=float)

    high = risk > np.median(risk)
    chi2, p = logrank_test(time, event, high)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for mask, label, colour in [
        (~high, "Low risk", "#2c7fb8"),
        (high, "High risk", "#d95f0e"),
    ]:
        if mask.sum() == 0:
            continue
        t, s = kaplan_meier(time[mask], event[mask])
        ax.step(t, s, where="post", label=f"{label} (n={int(mask.sum())})", color=colour, lw=2)

    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{title}\nlog-rank p = {p:.3g}")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("Wrote KM plot -> %s (log-rank p=%.3g)", out_path, p)
    return out_path


# --------------------------------------------------------------------------- #
# Forest plot of hazard ratios
# --------------------------------------------------------------------------- #
def plot_forest(
    hr_table: pd.DataFrame,
    out_path: str | Path,
    title: str = "Clinical covariates — hazard ratios (95% CI)",
) -> Path:
    """Forest plot of hazard ratios.

    ``hr_table`` must contain ``feature`` and ``hazard_ratio``; if ``hr_lower``
    and ``hr_upper`` are present they are drawn as horizontal CI bars.
    """
    out_path = Path(out_path)
    table = hr_table.reset_index(drop=True)
    y_pos = np.arange(len(table))[::-1]  # first feature on top
    has_ci = {"hr_lower", "hr_upper"}.issubset(table.columns)

    fig, ax = plt.subplots(figsize=(6.5, 0.7 * len(table) + 1.5))
    ax.axvline(1.0, color="grey", ls="--", lw=1)  # HR = 1 (no effect)
    for i, row in table.iterrows():
        yy = y_pos[i]
        if has_ci:
            ax.plot([row["hr_lower"], row["hr_upper"]], [yy, yy], color="#444444", lw=2)
        ax.plot(row["hazard_ratio"], yy, "o", color="#d95f0e", ms=8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(table["feature"])
    ax.set_xlabel("Hazard ratio")
    ax.set_title(title)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("Wrote forest plot -> %s", out_path)
    return out_path


# --------------------------------------------------------------------------- #
# C-index comparison
# --------------------------------------------------------------------------- #
def plot_cindex_comparison(
    labels: list[str],
    means: list[float],
    lowers: list[float] | None = None,
    uppers: list[float] | None = None,
    out_path: str | Path = "figures/cindex_comparison.png",
    title: str = "C-index by model",
) -> Path:
    """Point/interval plot of C-index per model with optional bootstrap CIs."""
    out_path = Path(out_path)
    x = np.arange(len(labels))
    means = np.asarray(means, dtype=float)

    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 2, 5))
    if lowers is not None and uppers is not None:
        yerr = np.vstack([means - np.asarray(lowers), np.asarray(uppers) - means])
        ax.errorbar(x, means, yerr=yerr, fmt="o", color="#2c7fb8", capsize=5, ms=9, lw=2)
    else:
        ax.plot(x, means, "o", color="#2c7fb8", ms=9)

    ax.axhline(0.5, color="grey", ls="--", lw=1, label="chance (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Concordance index")
    ax.set_ylim(0.45, max(0.8, float(np.nanmax(means)) + 0.05))
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("Wrote C-index comparison -> %s", out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Venet null-distribution histogram
# --------------------------------------------------------------------------- #
def plot_random_signature_null(
    null_cindex: np.ndarray,
    real_cindex: float,
    out_path: str | Path,
    percentile: float | None = None,
    title: str = "Random-signature null (Venet test)",
) -> Path:
    """Histogram of the random-signature null with the real signature marked."""
    out_path = Path(out_path)
    null = np.asarray(null_cindex, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(null, bins=40, color="#9ecae1", edgecolor="white", label="Random signatures")
    q95 = float(np.quantile(null, 0.95))
    ax.axvline(q95, color="grey", ls=":", lw=1.5, label="95th percentile of null")
    ax.axvline(
        real_cindex, color="#d95f0e", lw=2.5,
        label=f"Real signature ({real_cindex:.3f})",
    )
    subtitle = "" if percentile is None else f"\nreal signature at {100 * percentile:.1f}th percentile"
    ax.set_xlabel("Concordance index (held-out)")
    ax.set_ylabel("Count")
    ax.set_title(title + subtitle)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("Wrote random-signature null histogram -> %s", out_path)
    return out_path
