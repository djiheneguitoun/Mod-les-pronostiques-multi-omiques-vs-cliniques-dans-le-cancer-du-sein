"""Task A (warm-up): classify PAM50 intrinsic subtypes from expression.

This is a sanity check, not the scientific question. PAM50 subtypes are, by
construction, strongly encoded in expression, so a competent pipeline should
reach ~0.85-0.92 *balanced* accuracy. If it does, we trust that loading,
alignment and normalisation are wired up correctly before moving on to the much
harder survival task. If it does NOT, something upstream is broken.

We report *balanced* accuracy (mean per-class recall) rather than raw accuracy
because the subtypes are imbalanced (LumA dominates, Normal is rare).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class Pam50Result:
    """Outcome of the PAM50 classification experiment."""

    balanced_accuracy_mean: float
    balanced_accuracy_std: float
    fold_scores: list[float]
    classes: list[str]
    confusion: np.ndarray            # rows = true, cols = predicted
    model_name: str

    def confusion_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.confusion, index=self.classes, columns=self.classes)


def _build_estimator(model: str, seed: int) -> Pipeline:
    """Return a standardise -> classifier pipeline."""
    if model == "logistic":
        # solver="lbfgs" handles multiclass natively (multinomial); we avoid the
        # deprecated explicit `multi_class` argument for forward compatibility.
        clf = LogisticRegression(
            penalty="l2",
            C=1.0,
            max_iter=5000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=seed,
        )
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown PAM50 model {model!r} (use 'logistic' or 'rf')")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def run_pam50_classification(
    expression: pd.DataFrame,
    labels: pd.Series,
    config: Config,
    model: str = "logistic",
    n_splits: int = 5,
) -> Pam50Result:
    """Cross-validated PAM50 subtype classification from expression.

    Parameters
    ----------
    expression:
        Samples x genes matrix.
    labels:
        PAM50 subtype label per sample (aligned to ``expression`` index).
    model:
        ``"logistic"`` (default, multinomial logistic regression) or ``"rf"``.
    n_splits:
        Number of stratified CV folds.
    """
    # Keep only samples with a known subtype label.
    mask = labels.notna()
    X = expression.loc[mask]
    y = labels.loc[mask].astype(str)

    # Drop classes too small to stratify across the requested number of folds.
    counts = y.value_counts()
    keep_classes = counts[counts >= n_splits].index
    keep = y.isin(keep_classes)
    X, y = X.loc[keep], y.loc[keep]

    classes = sorted(y.unique())
    LOGGER.info(
        "PAM50 (Task A): %d samples, %d genes, %d classes (%s), model=%s",
        X.shape[0], X.shape[1], len(classes), ", ".join(classes), model,
    )

    estimator = _build_estimator(model, config.seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.seed)

    # Per-fold balanced accuracy.
    fold_scores: list[float] = []
    for train_idx, test_idx in cv.split(X, y):
        est = _build_estimator(model, config.seed)
        est.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = est.predict(X.iloc[test_idx])
        fold_scores.append(balanced_accuracy_score(y.iloc[test_idx], pred))

    # Cross-validated predictions for a single, clean confusion matrix.
    y_pred = cross_val_predict(estimator, X, y, cv=cv)
    conf = confusion_matrix(y, y_pred, labels=classes)

    result = Pam50Result(
        balanced_accuracy_mean=float(np.mean(fold_scores)),
        balanced_accuracy_std=float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
        fold_scores=[float(s) for s in fold_scores],
        classes=classes,
        confusion=conf,
        model_name=model,
    )
    LOGGER.info(
        "PAM50 balanced accuracy: %.3f +/- %.3f",
        result.balanced_accuracy_mean, result.balanced_accuracy_std,
    )
    return result
