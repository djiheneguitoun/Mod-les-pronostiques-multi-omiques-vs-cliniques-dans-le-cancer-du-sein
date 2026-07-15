"""Uniform wrappers around the survival models we compare.

Every model exposes the *same* three-method interface so the rest of the code
(nested CV, integration, external validation, the Venet test) can treat them
interchangeably:

    model.fit(X, y)            # y is a scikit-survival structured (event, time) array
    risk = model.predict_risk(X)   # higher == worse prognosis
    c = model.score(X, y)      # Harrell's concordance index (C-index)

Models
------
* :class:`ClinicalCoxModel`         — Cox PH on age/stage/grade. THE baseline to beat.
* :class:`CoxnetModel`              — elastic-net penalised Cox on expression.
* :class:`RandomSurvivalForestModel`— non-linear survival forest.
* :class:`CombinedModel`            — clinical + omic (clinical left unpenalised).

Crucial modelling point
-----------------------
``y`` is ALWAYS a right-censored structured array built by
:func:`utils.build_surv`. We never regress on raw follow-up time: a patient
censored at 5 years survived *at least* 5 years, not *exactly* 5 years, and a
plain regressor would treat that censored time as an observed death time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

# scikit-survival is the workhorse. Import defensively so that merely importing
# this module does not explode in a minimal environment; instantiating a model
# without the dependency raises a clear, actionable error instead.
try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored

    _HAVE_SKSURV = True
    _IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - only when sksurv is absent
    _HAVE_SKSURV = False
    _IMPORT_ERROR = exc

from sklearn.preprocessing import StandardScaler

from .utils import get_logger

LOGGER = get_logger(__name__)


def _require_sksurv() -> None:
    if not _HAVE_SKSURV:  # pragma: no cover
        raise ImportError(
            "scikit-survival is required for survival modelling. Install it with "
            "`pip install scikit-survival` (see environment.yml). Original import "
            f"error: {_IMPORT_ERROR}"
        )


def concordance(y: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's concordance index for a risk score against a censored outcome.

    ``risk`` must be oriented so that *higher == higher hazard*, which is the
    native orientation of every scikit-survival ``predict`` method used here.
    """
    _require_sksurv()
    event = np.asarray(y["event"]).astype(bool)
    time = np.asarray(y["time"]).astype(float)
    return float(concordance_index_censored(event, time, np.asarray(risk, dtype=float))[0])


def _to_numpy(X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Return ``(values, feature_names)`` from a DataFrame or ndarray."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float), list(X.columns)
    arr = np.asarray(X, dtype=float)
    names = [f"x{i}" for i in range(arr.shape[1])]
    return arr, names


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class BaseSurvivalModel(ABC):
    """Common interface + a shared ``score`` implementation."""

    feature_names_: list[str]

    @abstractmethod
    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray) -> "BaseSurvivalModel":
        ...

    @abstractmethod
    def predict_risk(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        ...

    def score(self, X: pd.DataFrame | np.ndarray, y: np.ndarray) -> float:
        """C-index of this model's risk predictions on ``(X, y)``."""
        return concordance(y, self.predict_risk(X))


# --------------------------------------------------------------------------- #
# Clinical-only Cox PH — the reference model to beat
# --------------------------------------------------------------------------- #
class ClinicalCoxModel(BaseSurvivalModel):
    """Cox proportional-hazards model on the clinical covariates only.

    A tiny ridge penalty (``alpha``) is applied purely for numerical stability
    (collinear or separated covariates); it does not perform feature selection.
    """

    def __init__(self, alpha: float = 1e-2) -> None:
        self.alpha = alpha

    def fit(self, X, y):  # noqa: D401
        _require_sksurv()
        values, self.feature_names_ = _to_numpy(X)
        self.scaler_ = StandardScaler().fit(values)
        self.model_ = CoxPHSurvivalAnalysis(alpha=self.alpha)
        self.model_.fit(self.scaler_.transform(values), y)
        return self

    def predict_risk(self, X):
        values, _ = _to_numpy(X)
        return self.model_.predict(self.scaler_.transform(values))

    @property
    def coefficients(self) -> pd.Series:
        """Log hazard ratios (on standardised covariates)."""
        return pd.Series(self.model_.coef_, index=self.feature_names_, name="coef")


# --------------------------------------------------------------------------- #
# Elastic-net penalised Cox (Coxnet)
# --------------------------------------------------------------------------- #
class CoxnetModel(BaseSurvivalModel):
    """Elastic-net penalised Cox regression (scikit-survival ``CoxnetSurvivalAnalysis``).

    Parameters
    ----------
    l1_ratio:
        Elastic-net mixing (1.0 == pure lasso, ->0 == ridge-like).
    alpha:
        If given, the model is fit at exactly this penalty strength. If ``None``,
        the whole regularisation path (``n_alphas`` values) is fit and a mid-path
        alpha is used by default (tuning should always supply an explicit alpha).
    penalty_factor:
        Optional per-feature penalty multiplier. Set entries to 0 to leave the
        corresponding features (e.g. clinical covariates) unpenalised.
    """

    def __init__(
        self,
        l1_ratio: float = 0.9,
        alpha: float | None = None,
        n_alphas: int = 50,
        alpha_min_ratio: float = 0.01,
        max_iter: int = 100000,
        penalty_factor: np.ndarray | None = None,
    ) -> None:
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.n_alphas = n_alphas
        self.alpha_min_ratio = alpha_min_ratio
        self.max_iter = max_iter
        self.penalty_factor = penalty_factor

    def fit(self, X, y):
        _require_sksurv()
        values, self.feature_names_ = _to_numpy(X)
        self.scaler_ = StandardScaler().fit(values)
        values = self.scaler_.transform(values)

        kwargs = dict(
            l1_ratio=self.l1_ratio,
            alpha_min_ratio=self.alpha_min_ratio,
            max_iter=self.max_iter,
            fit_baseline_model=False,
        )
        if self.penalty_factor is not None:
            kwargs["penalty_factor"] = np.asarray(self.penalty_factor, dtype=float)

        if self.alpha is None:
            self.model_ = CoxnetSurvivalAnalysis(n_alphas=self.n_alphas, **kwargs)
            self.model_.fit(values, y)
            self.alphas_ = np.asarray(self.model_.alphas_)
            # Default to a mid-path alpha; callers that tune supply an explicit one.
            self._alpha_index = len(self.alphas_) // 2
            self.fitted_alpha_ = float(self.alphas_[self._alpha_index])
        else:
            self.model_ = CoxnetSurvivalAnalysis(alphas=[self.alpha], **kwargs)
            self.model_.fit(values, y)
            self.alphas_ = np.asarray(self.model_.alphas_)
            self._alpha_index = 0
            self.fitted_alpha_ = float(self.alphas_[0])
        return self

    def predict_risk(self, X):
        values, _ = _to_numpy(X)
        values = self.scaler_.transform(values)
        return self.model_.predict(values, alpha=self.fitted_alpha_)

    @property
    def coefficients(self) -> pd.Series:
        """Coefficients (on standardised features) at the fitted alpha."""
        coef = np.asarray(self.model_.coef_)
        col = coef[:, self._alpha_index] if coef.ndim == 2 else coef
        return pd.Series(col, index=self.feature_names_, name="coef")

    def nonzero_coefficients(self) -> pd.Series:
        """Non-zero coefficients only, sorted by descending magnitude."""
        coef = self.coefficients
        nz = coef[coef != 0.0]
        return nz.reindex(nz.abs().sort_values(ascending=False).index)


# --------------------------------------------------------------------------- #
# Random Survival Forest
# --------------------------------------------------------------------------- #
class RandomSurvivalForestModel(BaseSurvivalModel):
    """Random Survival Forest (scikit-survival)."""

    def __init__(
        self,
        n_estimators: int = 200,
        min_samples_leaf: int = 15,
        max_features: str | int | float = "sqrt",
        n_jobs: int = 1,
        random_state: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        _require_sksurv()
        values, self.feature_names_ = _to_numpy(X)
        self.model_ = RandomSurvivalForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.model_.fit(values, y)
        return self

    def predict_risk(self, X):
        values, _ = _to_numpy(X)
        # RSF.predict returns the risk score (sum of the ensemble cumulative
        # hazard), oriented so higher == higher risk.
        return self.model_.predict(values)


# --------------------------------------------------------------------------- #
# Combined clinical + omic model
# --------------------------------------------------------------------------- #
class CombinedModel(BaseSurvivalModel):
    """Elastic-net Cox on ``[clinical | omic]`` with clinical left unpenalised.

    The design matrix is the horizontal concatenation of the clinical design
    (its ``clinical_dim`` leading columns) and the omic features. The clinical
    columns get a penalty factor of 0 so they are *always* retained — this is the
    fairest way to ask "do omics add anything ON TOP OF clinical?", because the
    model cannot answer by simply dropping the clinical signal.
    """

    def __init__(
        self,
        clinical_dim: int,
        l1_ratio: float = 0.9,
        alpha: float | None = None,
        n_alphas: int = 50,
        alpha_min_ratio: float = 0.01,
        max_iter: int = 100000,
    ) -> None:
        self.clinical_dim = clinical_dim
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.n_alphas = n_alphas
        self.alpha_min_ratio = alpha_min_ratio
        self.max_iter = max_iter

    def _penalty_factor(self, n_features: int) -> np.ndarray:
        pf = np.ones(n_features, dtype=float)
        pf[: self.clinical_dim] = 0.0  # clinical covariates: no shrinkage
        return pf

    def fit(self, X, y):
        values, self.feature_names_ = _to_numpy(X)
        self._coxnet = CoxnetModel(
            l1_ratio=self.l1_ratio,
            alpha=self.alpha,
            n_alphas=self.n_alphas,
            alpha_min_ratio=self.alpha_min_ratio,
            max_iter=self.max_iter,
            penalty_factor=self._penalty_factor(values.shape[1]),
        )
        # Preserve feature names through the inner Coxnet for interpretability.
        self._coxnet.fit(pd.DataFrame(values, columns=self.feature_names_), y)
        return self

    def predict_risk(self, X):
        values, _ = _to_numpy(X)
        return self._coxnet.predict_risk(pd.DataFrame(values, columns=self.feature_names_))

    @property
    def coefficients(self) -> pd.Series:
        return self._coxnet.coefficients


# --------------------------------------------------------------------------- #
# Coxnet regularisation-path scoring (used by nested CV to tune alpha)
# --------------------------------------------------------------------------- #
def coxnet_path_val_scores(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    l1_ratio: float,
    n_alphas: int = 50,
    alpha_min_ratio: float = 0.01,
    max_iter: int = 100000,
    penalty_factor: np.ndarray | None = None,
    alphas: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a Coxnet path on the training fold and score every alpha on validation.

    Standardisation is fit on ``X_train`` ONLY and applied to both, so no
    validation information leaks into the fit. Returns ``(alphas, val_cindex)``
    aligned element-wise; alphas that fail to fit or produce a degenerate risk
    score are given a C-index of ``0.5`` (chance).

    When ``alphas`` is provided the path is evaluated on that *fixed* grid — this
    is what makes scores comparable across inner CV folds (whose data-driven
    grids would otherwise differ).
    """
    _require_sksurv()
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xva = scaler.transform(X_val)

    kwargs = dict(
        l1_ratio=l1_ratio,
        alpha_min_ratio=alpha_min_ratio,
        max_iter=max_iter,
        fit_baseline_model=False,
    )
    if alphas is not None:
        kwargs["alphas"] = np.asarray(alphas, dtype=float)
    else:
        kwargs["n_alphas"] = n_alphas
    if penalty_factor is not None:
        kwargs["penalty_factor"] = np.asarray(penalty_factor, dtype=float)

    est = CoxnetSurvivalAnalysis(**kwargs)
    try:
        est.fit(Xtr, y_train)
    except Exception as exc:  # pragma: no cover - numerical edge cases
        LOGGER.warning("Coxnet path failed for l1_ratio=%.2f: %s", l1_ratio, exc)
        grid = np.asarray(alphas) if alphas is not None else np.array([np.nan])
        return grid, np.full(len(grid), 0.5)

    fitted_alphas = np.asarray(est.alphas_)
    scores = np.empty(len(fitted_alphas), dtype=float)
    for i, a in enumerate(fitted_alphas):
        try:
            risk = est.predict(Xva, alpha=float(a))
            scores[i] = concordance(y_val, risk)
        except Exception:  # pragma: no cover
            scores[i] = 0.5
    return fitted_alphas, scores


def build_alpha_grid(
    X: np.ndarray,
    y: np.ndarray,
    l1_ratio: float,
    n_alphas: int,
    alpha_min_ratio: float,
    max_iter: int,
    penalty_factor: np.ndarray | None = None,
) -> np.ndarray:
    """Return the data-driven Coxnet alpha grid for one ``l1_ratio``.

    Fitting a single path on the (outer-training) data yields the sequence of
    penalty strengths scikit-survival would explore; we then reuse that fixed
    grid inside the inner CV so every fold scores the *same* alphas.
    """
    _require_sksurv()
    scaler = StandardScaler().fit(X)
    kwargs = dict(
        l1_ratio=l1_ratio,
        n_alphas=n_alphas,
        alpha_min_ratio=alpha_min_ratio,
        max_iter=max_iter,
        fit_baseline_model=False,
    )
    if penalty_factor is not None:
        kwargs["penalty_factor"] = np.asarray(penalty_factor, dtype=float)
    est = CoxnetSurvivalAnalysis(**kwargs)
    est.fit(scaler.transform(X), y)
    return np.asarray(est.alphas_)


def tune_coxnet(
    X: np.ndarray,
    y: np.ndarray,
    l1_ratios: list[float],
    inner_splits: int,
    seed: int,
    n_alphas: int = 50,
    alpha_min_ratio: float = 0.01,
    max_iter: int = 100000,
    penalty_factor: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Select ``(l1_ratio, alpha)`` by inner cross-validated C-index.

    IMPORTANT: this receives ONLY the outer-training data. For each candidate
    ``l1_ratio`` it (1) derives a shared alpha grid from that training data and
    (2) evaluates the grid by inner stratified CV, averaging the validation
    C-index across inner folds. The best-scoring ``(l1_ratio, alpha)`` is
    returned. No outer-test information is ever visible here.

    Returns
    -------
    (best_l1_ratio, best_alpha, best_inner_cindex)
    """
    from sklearn.model_selection import StratifiedKFold

    event = np.asarray(y["event"]).astype(int)
    best_l1, best_alpha, best_score = l1_ratios[0], None, -np.inf

    for l1 in l1_ratios:
        alphas = build_alpha_grid(
            X, y, l1, n_alphas, alpha_min_ratio, max_iter, penalty_factor
        )
        skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        fold_scores = []
        for tr, va in skf.split(X, event):
            _, sc = coxnet_path_val_scores(
                X[tr], y[tr], X[va], y[va], l1,
                alpha_min_ratio=alpha_min_ratio, max_iter=max_iter,
                penalty_factor=penalty_factor, alphas=alphas,
            )
            fold_scores.append(sc)
        mean_scores = np.nanmean(np.vstack(fold_scores), axis=0)
        i = int(np.nanargmax(mean_scores))
        if mean_scores[i] > best_score:
            best_l1, best_alpha, best_score = float(l1), float(alphas[i]), float(mean_scores[i])

    return best_l1, best_alpha, best_score
