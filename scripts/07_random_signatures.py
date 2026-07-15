#!/usr/bin/env python
"""Step 7 — the Venet random-signature test (the killer test).

Compares the pipeline's signature against 1000 random gene signatures of the
same size, all evaluated out-of-sample with the same recipe. If the real
signature is not in the top 5% of the random null, we say so plainly — per
Venet et al. (2011), that is the common and important result.

Saves ``results/venet_summary.json``, ``results/venet_null.npy`` and the full
pickle for plotting.

Usage
-----
    python scripts/07_random_signatures.py --synthetic
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from multiomics_survival.config import load_config  # noqa: E402
from multiomics_survival.data import build_survival, drop_missing_survival, load_cohort  # noqa: E402
from multiomics_survival.random_signatures import venet_random_signature_test  # noqa: E402
from multiomics_survival.synthetic import generate_synthetic_data  # noqa: E402
from multiomics_survival.utils import get_logger, save_json, save_pickle, set_seed  # noqa: E402

LOGGER = get_logger("07_random_signatures")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cohort", default="tcga")
    parser.add_argument("--n-random", type=int, default=None, help="Override number of random signatures.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    set_seed(config.seed)
    config.paths.ensure()
    if args.synthetic:
        generate_synthetic_data(config, write=True)

    cohort = drop_missing_survival(config, load_cohort(config, args.cohort))
    y = build_survival(config, cohort.clinical)

    result = venet_random_signature_test(
        cohort.expression, y, config, n_random=args.n_random,
    )

    np.save(config.paths.results_dir / "venet_null.npy", result.null_cindex)
    save_pickle(result, config.paths.results_dir / "venet_result.pkl")
    save_json(
        {
            "real_cindex": result.real_cindex,
            "signature_size": result.signature_size,
            "n_random": result.n_random,
            "percentile": result.percentile,
            "p_value": result.p_value,
            "is_top5": result.is_top5,
            "null_mean": float(np.mean(result.null_cindex)),
            "null_q95": float(np.quantile(result.null_cindex, 0.95)),
            "verdict": result.verdict(),
        },
        config.paths.results_dir / "venet_summary.json",
    )

    LOGGER.info(result.verdict())


if __name__ == "__main__":
    main()
