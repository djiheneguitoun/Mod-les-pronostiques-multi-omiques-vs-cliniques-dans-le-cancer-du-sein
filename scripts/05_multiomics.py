#!/usr/bin/env python
"""Step 5 — multi-omic integration: does methylation add anything?

Compares expression-only, methylation-only, early fusion (concatenation) and
late fusion (averaged risk), all with in-fold selection + inner-CV tuning. A
paired bootstrap quantifies each fusion's gain over expression-only.

Saves ``results/integration_summary.csv`` and ``results/integration_deltas.json``.

Usage
-----
    python scripts/05_multiomics.py --synthetic
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.data import build_survival, drop_missing_survival, load_cohort  # noqa: E402
from multiomics_survival.integration import compare_integration  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import get_logger, save_dataframe, save_json, set_seed  # noqa: E402

LOGGER = get_logger("05_multiomics")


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

    cohort = drop_missing_survival(config, load_cohort(config, args.cohort, require_methylation=True))
    if cohort.methylation is None:
        raise SystemExit(
            f"Cohort '{args.cohort}' has no methylation matrix. METABRIC on cBioPortal "
            f"has none; use --synthetic or TCGA for the integration experiment."
        )
    y = build_survival(config, cohort.clinical)

    result = compare_integration(cohort.expression, cohort.methylation, y, config)

    save_dataframe(result.summary_table(), config.paths.results_dir / "integration_summary.csv", index=False)
    save_json(result.deltas, config.paths.results_dir / "integration_deltas.json")

    LOGGER.info("Integration C-indices:\n%s", result.summary_table().to_string(index=False))
    for name, d in result.deltas.items():
        significant = not (d["ci_low"] <= 0.0 <= d["ci_high"])
        LOGGER.info(
            "%s: delta=%+.3f  95%% CI [%+.3f, %+.3f]  -> %s",
            name, d["delta_observed"], d["ci_low"], d["ci_high"],
            "SIGNIFICANT" if significant else "not significant (CI includes 0)",
        )


if __name__ == "__main__":
    main()
