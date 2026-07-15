#!/usr/bin/env python
"""Step 3 — survival baselines with (leakage-free) nested cross-validation.

Evaluates the four models that matter:
  * clinical  — Cox PH on age/stage/grade (the reference to beat),
  * omic      — elastic-net penalised Cox on expression,
  * rsf       — Random Survival Forest on the selected genes,
  * combined  — clinical + omic (clinical left unpenalised).

Feature selection and hyper-parameter tuning happen strictly inside inner folds,
so these C-indices are honest. Written to ``results/baselines_summary.csv``.

Usage
-----
    python scripts/03_survival_baselines.py --synthetic
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.data import (  # noqa: E402
    build_clinical_design,
    build_survival,
    drop_missing_survival,
    load_cohort,
)
from multiomics_survival.nested_cv import run_nested_cv  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import event_rate, get_logger, save_dataframe, set_seed  # noqa: E402

LOGGER = get_logger("03_survival_baselines")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cohort", default="tcga")
    parser.add_argument("--no-rsf", action="store_true", help="Skip the (slow) RSF model.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()
    if args.synthetic:
        generate_synthetic_data(config, write=True)

    cohort = drop_missing_survival(config, load_cohort(config, args.cohort))
    clin = build_clinical_design(cohort.clinical, config.clinical_covariates)
    y = build_survival(config, cohort.clinical)
    LOGGER.info("Cohort '%s': n=%d, event rate=%.1f%%",
                args.cohort, cohort.n_samples(), 100 * event_rate(y))

    variants = ("clinical", "omic", "combined") if args.no_rsf else ("clinical", "omic", "rsf", "combined")
    result = run_nested_cv(cohort.expression, clin, y, config, variants=variants)

    summary = result.summary_table()
    save_dataframe(summary, config.paths.results_dir / "baselines_summary.csv", index=False)
    LOGGER.info("Baseline C-indices:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
