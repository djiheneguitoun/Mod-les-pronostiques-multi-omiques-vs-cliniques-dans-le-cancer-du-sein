#!/usr/bin/env python
"""Step 4 — the rigorous paired comparison: do omics add anything?

Runs leakage-free nested CV for clinical / omic / combined, then quantifies the
gain of omics over clinical with a PAIRED bootstrap confidence interval on the
C-index delta. If the CI straddles zero, the "improvement" is not significant —
which, per the project's thesis, is the expected and honest result.

Saves:
  * results/nested_cv_result.pkl   — full result (OOF risk, y) for figures,
  * results/nested_cv_summary.csv  — per-model C-index,
  * results/nested_cv_deltas.json  — bootstrap deltas vs clinical,
  * results/selected_gene_frequency.csv — how often each gene was selected.

Usage
-----
    python scripts/04_nested_cv.py --synthetic
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pandas as pd  # noqa: E402

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.data import (  # noqa: E402
    build_clinical_design,
    build_survival,
    drop_missing_survival,
    load_cohort,
)
from multiomics_survival.nested_cv import bootstrap_delta_ci, run_nested_cv  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import get_logger, save_dataframe, save_json, save_pickle, set_seed  # noqa: E402

LOGGER = get_logger("04_nested_cv")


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

    cohort = drop_missing_survival(config, load_cohort(config, args.cohort))
    clin = build_clinical_design(cohort.clinical, config.clinical_covariates)
    y = build_survival(config, cohort.clinical)

    result = run_nested_cv(cohort.expression, clin, y, config, variants=("clinical", "omic", "combined"))

    # Paired bootstrap deltas vs the clinical baseline.
    deltas = {
        "omic_vs_clinical": bootstrap_delta_ci(
            y, result.oof_risk["clinical"], result.oof_risk["omic"],
            n_bootstrap=config.cv.n_bootstrap, seed=config.seed,
        ),
        "combined_vs_clinical": bootstrap_delta_ci(
            y, result.oof_risk["clinical"], result.oof_risk["combined"],
            n_bootstrap=config.cv.n_bootstrap, seed=config.seed,
        ),
    }

    # Selected-gene frequency across outer folds.
    counter: Counter = Counter()
    for genes in result.selected_genes.values():
        counter.update(genes)
    freq = pd.DataFrame(counter.most_common(), columns=["gene", "n_folds_selected"])

    # Persist artefacts.
    save_pickle(result, config.paths.results_dir / "nested_cv_result.pkl")
    save_dataframe(result.summary_table(), config.paths.results_dir / "nested_cv_summary.csv", index=False)
    save_json(deltas, config.paths.results_dir / "nested_cv_deltas.json")
    save_dataframe(freq, config.paths.results_dir / "selected_gene_frequency.csv", index=False)

    LOGGER.info("Per-model C-index:\n%s", result.summary_table().to_string(index=False))
    for name, d in deltas.items():
        significant = not (d["ci_low"] <= 0.0 <= d["ci_high"])
        LOGGER.info(
            "%s: delta=%+.3f  95%% CI [%+.3f, %+.3f]  p=%.3f  -> %s",
            name, d["delta_observed"], d["ci_low"], d["ci_high"], d["p_value"],
            "SIGNIFICANT" if significant else "not significant (CI includes 0)",
        )
    LOGGER.info(
        "Reminder: feature selection AND tuning happened inside the inner loop; "
        "the outer folds only evaluated. Selecting genes outside CV would inflate "
        "these numbers by 0.05-0.15."
    )


if __name__ == "__main__":
    main()
