#!/usr/bin/env python
"""Step 0 — obtain the data.

With ``--synthetic`` this generates two offline cohorts (TCGA-like + METABRIC-like)
so the whole pipeline runs without a network. Otherwise it downloads TCGA-BRCA
and METABRIC from cBioPortal.

Usage
-----
    python scripts/00_download.py --synthetic
    python scripts/00_download.py --genes my_panel.txt
"""

from __future__ import annotations

import argparse
import os
import sys

# Make `multiomics_survival` importable when running the script directly.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.download import download_cohort, load_gene_panel  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import get_logger, set_seed  # noqa: E402

LOGGER = get_logger("00_download")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Generate offline synthetic data.")
    parser.add_argument("--cohorts", nargs="*", default=None, help="Cohort keys to download.")
    parser.add_argument("--genes", default=None, help="HUGO gene panel (one symbol per line).")
    parser.add_argument("--force", action="store_true", help="Re-download / regenerate.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()

    if args.synthetic:
        LOGGER.info("Generating synthetic cohorts (offline mode).")
        generate_synthetic_data(config, write=True)
        return

    genes = load_gene_panel(args.genes)
    cohorts = args.cohorts or list(config.cohorts.keys())
    for key in cohorts:
        try:
            download_cohort(config, key, genes, force=args.force)
        except Exception as exc:  # pragma: no cover - network dependent
            LOGGER.error("Download failed for '%s': %s", key, exc)
            LOGGER.error("Run with --synthetic to work fully offline.")


if __name__ == "__main__":
    main()
