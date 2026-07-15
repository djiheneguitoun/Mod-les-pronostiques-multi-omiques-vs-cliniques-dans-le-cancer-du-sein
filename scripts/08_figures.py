#!/usr/bin/env python
"""Step 8 — figures.

Builds the project's figures, loading artefacts written by earlier steps when
available and recomputing the minimum otherwise (so this script also works
stand-alone after ``--synthetic``):

  * figures/cindex_comparison.png   — C-index per model with bootstrap CIs,
  * figures/km_by_risk.png          — Kaplan-Meier by predicted risk group,
  * figures/forest_clinical.png     — clinical hazard ratios (95% CI),
  * figures/venet_null.png          — random-signature null histogram,
  * figures/external_drop.png       — internal vs external C-index (if available).

Usage
-----
    python scripts/08_figures.py --synthetic
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.data import (  # noqa: E402
    build_clinical_design,
    build_survival,
    drop_missing_survival,
    load_cohort,
)
from multiomics_survival.interpret import clinical_hazard_ratios  # noqa: E402
from multiomics_survival.nested_cv import run_nested_cv  # noqa: E402
from multiomics_survival.plots import (  # noqa: E402
    plot_cindex_comparison,
    plot_forest,
    plot_kaplan_meier_by_risk,
    plot_random_signature_null,
)
from multiomics_survival.random_signatures import venet_random_signature_test  # noqa: E402
from multiomics_survival.survival_models import concordance  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import get_logger, load_json, load_pickle, make_rng, set_seed  # noqa: E402

LOGGER = get_logger("08_figures")


def _bootstrap_cindex_ci(y, risk, n_boot, seed, alpha=0.05):
    """Percentile bootstrap CI for a single model's pooled C-index."""
    rng = make_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb["event"].astype(bool).sum() < 2:
            continue
        try:
            vals.append(concordance(yb, risk[idx]))
        except Exception:  # pragma: no cover
            continue
    vals = np.asarray(vals)
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cohort", default="tcga")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()
    if args.synthetic:
        generate_synthetic_data(config, write=True)

    fig_dir = config.paths.figures_dir
    res_dir = config.paths.results_dir

    # Data (for the forest plot and any recomputation).
    cohort = drop_missing_survival(config, load_cohort(config, args.cohort))
    clin = build_clinical_design(cohort.clinical, config.clinical_covariates)
    y = build_survival(config, cohort.clinical)

    # ---- Nested CV result: load if available, else compute --------------- #
    nested_pkl = res_dir / "nested_cv_result.pkl"
    if nested_pkl.exists():
        LOGGER.info("Loading nested CV result from %s", nested_pkl)
        result = load_pickle(nested_pkl)
    else:
        LOGGER.info("No cached nested CV result; recomputing.")
        result = run_nested_cv(cohort.expression, clin, y, config,
                               variants=("clinical", "omic", "combined"))

    # ---- Figure 1: C-index comparison with bootstrap CIs ----------------- #
    labels, means, lows, highs = [], [], [], []
    for v in result.variants:
        risk = result.oof_risk[v]
        lo, hi = _bootstrap_cindex_ci(result.y, risk, config.cv.n_bootstrap, config.seed)
        labels.append(v)
        means.append(result.pooled_cindex[v])
        lows.append(lo)
        highs.append(hi)
    plot_cindex_comparison(labels, means, lows, highs, out_path=fig_dir / "cindex_comparison.png")

    # ---- Figure 2: Kaplan-Meier by combined-model risk ------------------- #
    risk_variant = "combined" if "combined" in result.variants else result.variants[-1]
    plot_kaplan_meier_by_risk(
        result.y, result.oof_risk[risk_variant], out_path=fig_dir / "km_by_risk.png",
        title=f"Kaplan-Meier by predicted risk ({risk_variant} model)",
    )

    # ---- Figure 3: clinical forest plot ---------------------------------- #
    hr_table = clinical_hazard_ratios(clin, y)
    if hr_table is not None:
        plot_forest(hr_table, out_path=fig_dir / "forest_clinical.png")
    else:
        LOGGER.warning("Skipping forest plot (lifelines not installed).")

    # ---- Figure 4: Venet null histogram ---------------------------------- #
    null_path = res_dir / "venet_null.npy"
    summary_path = res_dir / "venet_summary.json"
    if null_path.exists() and summary_path.exists():
        null = np.load(null_path)
        summary = load_json(summary_path)
        real_c, pct = float(summary["real_cindex"]), float(summary["percentile"])
    else:
        LOGGER.info("No cached Venet result; recomputing.")
        venet = venet_random_signature_test(cohort.expression, y, config)
        null, real_c, pct = venet.null_cindex, venet.real_cindex, venet.percentile
    plot_random_signature_null(null, real_c, out_path=fig_dir / "venet_null.png", percentile=pct)

    # ---- Figure 5: internal vs external drop (optional) ------------------ #
    ext_path = res_dir / "external_validation.csv"
    if ext_path.exists():
        ext = pd.read_csv(ext_path)
        x = np.arange(len(ext))
        width = 0.38
        fig, ax = plt.subplots(figsize=(1.6 * len(ext) + 2, 5))
        ax.bar(x - width / 2, ext["internal_cindex"], width, label="internal (TCGA)", color="#2c7fb8")
        ax.bar(x + width / 2, ext["external_cindex"], width, label="external (METABRIC)", color="#d95f0e")
        ax.axhline(0.5, color="grey", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(ext["model"])
        ax.set_ylabel("Concordance index")
        ax.set_ylim(0.45, 0.8)
        ax.set_title("Internal vs external C-index (the drop)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "external_drop.png", dpi=150)
        plt.close(fig)
        LOGGER.info("Wrote external drop figure -> %s", fig_dir / "external_drop.png")
    else:
        LOGGER.info("No external_validation.csv; skipping external drop figure.")

    LOGGER.info("All figures written under %s", fig_dir)


if __name__ == "__main__":
    main()
