"""Cross-cutting helpers: seeding, logging, IO, and survival array construction.

Nothing domain-specific lives here — just the plumbing every other module needs.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# scikit-survival's ``Surv`` is the canonical way to build the structured array
# survival models consume. We import it lazily/defensively so that lightweight
# utilities (and the test collection phase) do not hard-require the whole stack.
try:  # pragma: no cover - exercised implicitly when sksurv is installed
    from sksurv.util import Surv  # type: ignore

    _HAVE_SKSURV = True
except Exception:  # pragma: no cover - offline / minimal environments
    Surv = None  # type: ignore
    _HAVE_SKSURV = False


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Seed every source of randomness we rely on.

    Seeds Python's :mod:`random`, NumPy's *legacy* global RNG and the
    ``PYTHONHASHSEED`` environment variable. Estimators that accept an explicit
    ``random_state`` are additionally seeded at their call sites; this function
    covers the implicit global state.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def make_rng(seed: int) -> np.random.Generator:
    """Return a fresh, independent NumPy :class:`~numpy.random.Generator`.

    Preferred over the legacy global RNG for anything that must be locally
    reproducible (e.g. bootstrap resampling, synthetic-data generation).
    """
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str = "multiomics_survival", level: int = logging.INFO) -> logging.Logger:
    """Return a module logger with a single, consistent stream handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger


# --------------------------------------------------------------------------- #
# Filesystem / IO helpers
# --------------------------------------------------------------------------- #
def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a :class:`Path`."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj: Any, path: str | Path) -> Path:
    """Pickle ``obj`` to ``path`` (creating parent directories)."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_pickle(path: str | Path) -> Any:
    """Load a pickled object from ``path``."""
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def save_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    """Write ``obj`` to ``path`` as JSON, coercing NumPy scalars to Python types."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent, default=_json_default)
    return path


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value: Any) -> Any:
    """JSON serialiser fallback for NumPy / pandas scalar types."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = True) -> Path:
    """Persist a DataFrame as CSV (gzip-compressed when the suffix asks for it)."""
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=index)
    return path


def load_dataframe(path: str | Path, index_col: int | str | None = 0) -> pd.DataFrame:
    """Read a CSV previously written by :func:`save_dataframe`."""
    return pd.read_csv(path, index_col=index_col)


# --------------------------------------------------------------------------- #
# Survival structured arrays
# --------------------------------------------------------------------------- #
# scikit-survival represents a right-censored outcome as a NumPy *structured*
# array with two fields:
#   * a boolean event indicator (True  == the event, i.e. death, was observed)
#   * a floating-point follow-up time
# We standardise on the field names ("event", "time") that ``Surv.from_arrays``
# produces by default so the rest of the codebase can rely on them.
SURV_DTYPE = np.dtype([("event", "?"), ("time", "<f8")])


def build_surv(event: Any, time: Any) -> np.ndarray:
    """Build a scikit-survival structured survival array.

    Parameters
    ----------
    event:
        Event indicator, 1/True == event observed (death), 0/False == censored.
    time:
        Non-negative follow-up time (same length as ``event``).

    Returns
    -------
    numpy.ndarray
        Structured array with fields ``("event", "time")``.

    Notes
    -----
    This is the single choke-point that guarantees survival is treated as a
    *censored* outcome and never as a plain regression target. If
    scikit-survival is installed we delegate to ``Surv.from_arrays`` (identical
    result); otherwise we build the equivalent structured array by hand so that
    lightweight, offline usage still works.
    """
    event_arr = np.asarray(event)
    time_arr = np.asarray(time, dtype=float)

    if event_arr.shape != time_arr.shape:
        raise ValueError(
            f"event and time must have the same shape, got {event_arr.shape} "
            f"and {time_arr.shape}"
        )
    if np.any(time_arr < 0):
        raise ValueError("survival times must be non-negative")

    # Accept 0/1, booleans, or float 0.0/1.0; anything non-zero counts as event.
    event_bool = event_arr.astype(bool)

    if _HAVE_SKSURV:
        return Surv.from_arrays(event=event_bool, time=time_arr)

    structured = np.empty(event_bool.shape[0], dtype=SURV_DTYPE)
    structured["event"] = event_bool
    structured["time"] = time_arr
    return structured


def surv_to_frame(y: np.ndarray) -> pd.DataFrame:
    """Convert a structured survival array back into a two-column DataFrame."""
    return pd.DataFrame({"event": y["event"].astype(int), "time": y["time"].astype(float)})


def event_rate(y: np.ndarray) -> float:
    """Fraction of observed events (deaths) in a structured survival array."""
    return float(np.mean(y["event"].astype(bool)))
