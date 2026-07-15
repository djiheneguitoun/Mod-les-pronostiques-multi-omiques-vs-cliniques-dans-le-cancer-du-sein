#!/usr/bin/env python
"""Step 6 — external validation: train on TCGA, test on METABRIC.

The real test of generalisation: a fully independent cohort on a different
platform. Reports internal (nested CV on TCGA) vs external (on METABRIC)
C-index, and the drop, for clinical / omic / combined models.

Saves ``results/external_validation.csv``.

Usage
-----
    python scripts/06_external_validation.py --synthetic --method zscore
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.external import run_external_validation  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import get_logger, save_dataframe, save_json, set_seed  # noqa: E402

LOGGER = get_logger("06_external_validation")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--train", default="tcga")
    parser.add_argument("--external", default="metabric")
    parser.add_argument("--method", default="zscore", choices=["combat", "zscore", "rank"])
    args = parser.parse_args(argv)

    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()
    if args.synthetic:
        generate_synthetic_data(config, write=True)

    result = run_external_validation(
        config, train_key=args.train, external_key=args.external, harmonize_method=args.method,
    )

    save_dataframe(result.table, config.paths.results_dir / "external_validation.csv", index=False)
    save_json(
        {
            "harmonize_method": result.harmonize_method,
            "n_train": result.n_train,
            "n_external": result.n_external,
            "n_signature_genes": len(result.selected_genes),
        },
        config.paths.results_dir / "external_validation_meta.json",
    )

    LOGGER.info("External validation (%s harmonisation):\n%s",
                result.harmonize_method, result.table.to_string(index=False))
    LOGGER.info(
        "Expect clinical to travel best and the omic signature to lose the most; "
        "a large drop for 'omic' is the honest, informative outcome."
    )


if __name__ == "__main__":
    main()
