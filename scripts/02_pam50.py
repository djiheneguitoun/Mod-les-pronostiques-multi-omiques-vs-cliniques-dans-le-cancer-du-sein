#!/usr/bin/env python
"""Step 2 — Task A warm-up: classify PAM50 subtypes from expression.

A pipeline sanity check. Balanced accuracy around 0.85-0.92 tells us loading,
alignment and normalisation are sound before we attempt the far harder survival
task. Results are written to ``results/pam50.json`` (+ a confusion matrix CSV).

Usage
-----
    python scripts/02_pam50.py --synthetic
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.data import load_cohort  # noqa: E402
from multiomics_survival.pam50 import run_pam50_classification  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import get_logger, save_dataframe, save_json, set_seed  # noqa: E402

LOGGER = get_logger("02_pam50")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cohort", default="tcga")
    parser.add_argument("--model", default="logistic", choices=["logistic", "rf"])
    args = parser.parse_args(argv)

    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()
    if args.synthetic:
        generate_synthetic_data(config, write=True)

    cohort = load_cohort(config, args.cohort)
    result = run_pam50_classification(
        cohort.expression, cohort.clinical["PAM50"], config, model=args.model
    )

    save_json(
        {
            "cohort": args.cohort,
            "model": result.model_name,
            "balanced_accuracy_mean": result.balanced_accuracy_mean,
            "balanced_accuracy_std": result.balanced_accuracy_std,
            "fold_scores": result.fold_scores,
            "classes": result.classes,
        },
        config.paths.results_dir / "pam50.json",
    )
    save_dataframe(result.confusion_frame(), config.paths.results_dir / "pam50_confusion.csv")

    LOGGER.info(
        "PAM50 balanced accuracy = %.3f +/- %.3f (%s)",
        result.balanced_accuracy_mean, result.balanced_accuracy_std, result.model_name,
    )
    if result.balanced_accuracy_mean < 0.80:
        LOGGER.warning("Balanced accuracy below 0.80 — check upstream QC/normalisation.")


if __name__ == "__main__":
    main()
