#!/usr/bin/env python
"""Step 1 — QC and cross-cohort harmonisation.

Loads both cohorts, drops samples without usable survival, restricts to their
common genes, and harmonises the two expression matrices (ComBat / z-score /
rank). Writes the harmonised matrices and a small QC report that quantifies how
much between-cohort shift was removed.

Usage
-----
    python scripts/01_qc_harmonize.py --synthetic --method zscore
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.data import align_genes, drop_missing_survival, load_cohort  # noqa: E402
from multiomics_survival.harmonize import harmonize  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import event_rate, get_logger, save_dataframe, save_json, set_seed  # noqa: E402
from multiomics_survival.data import build_survival  # noqa: E402

LOGGER = get_logger("01_qc_harmonize")


def _mean_abs_cohort_shift(a, b) -> float:
    """Average absolute difference of per-gene means between two cohorts."""
    return float(np.mean(np.abs(a.mean(axis=0).to_numpy() - b.mean(axis=0).to_numpy())))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--method", default="zscore", choices=["combat", "zscore", "rank"])
    parser.add_argument("--cohorts", nargs="*", default=["tcga", "metabric"])
    args = parser.parse_args(argv)

    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()
    if args.synthetic:
        generate_synthetic_data(config, write=True)

    cohorts = {k: drop_missing_survival(config, load_cohort(config, k)) for k in args.cohorts}

    # Common genes and harmonisation.
    aligned = align_genes(*[c.expression for c in cohorts.values()])
    frames = {k: aligned[i] for i, k in enumerate(cohorts.keys())}

    keys = list(frames.keys())
    shift_before = (
        _mean_abs_cohort_shift(frames[keys[0]], frames[keys[1]]) if len(keys) == 2 else float("nan")
    )
    harmonised = harmonize(frames, method=args.method)
    shift_after = (
        _mean_abs_cohort_shift(harmonised[keys[0]], harmonised[keys[1]]) if len(keys) == 2 else float("nan")
    )

    out_dir = config.paths.results_dir / "harmonized"
    for key, df in harmonised.items():
        save_dataframe(df, out_dir / f"{key}_expression.csv")

    report = {
        "method": args.method,
        "n_common_genes": int(aligned[0].shape[1]),
        "cohorts": {
            k: {
                "n_samples": int(c.n_samples()),
                "event_rate": event_rate(build_survival(config, c.clinical)),
            }
            for k, c in cohorts.items()
        },
        "mean_abs_cohort_shift_before": shift_before,
        "mean_abs_cohort_shift_after": shift_after,
    }
    save_json(report, config.paths.results_dir / "qc_report.json")

    LOGGER.info("Common genes: %d", report["n_common_genes"])
    if len(keys) == 2:
        LOGGER.info(
            "Between-cohort mean shift: %.4f -> %.4f (%s harmonisation)",
            shift_before, shift_after, args.method,
        )
    LOGGER.info("Harmonised matrices written under %s", out_dir)


if __name__ == "__main__":
    main()
