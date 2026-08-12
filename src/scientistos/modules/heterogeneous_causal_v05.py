from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class OrthogonalForestResult:
    cate: np.ndarray
    ate: float
    ate_standard_error: float
    overlap_min: float
    overlap_max: float
    feature_importance: tuple[float, ...]


def orthogonal_cate_forest(
    outcome: Sequence[float],
    treatment: Sequence[int],
    covariates: Sequence[Sequence[float]],
    *,
    n_splits: int = 5,
    n_estimators: int = 300,
    seed: int = 0,
) -> OrthogonalForestResult:
    """Cross-fitted orthogonal pseudo-outcome forest for heterogeneous treatment effects.

    This is an R/AIPW-style CATE forest, not a drop-in claim of equivalence to grf/econml's causal
    forest implementations. Cross-fitted nuisance models reduce own-observation overfit; the final
    forest estimates conditional mean of the doubly robust pseudo-outcome.
    """
    y = np.asarray(outcome, float)
    t = np.asarray(treatment, int)
    x = np.asarray(covariates, float)
    if x.ndim == 1:
        x = x[:, None]
    if len(y) != len(t) or len(y) != x.shape[0] or len(y) < max(30, n_splits * 4):
        raise ValueError("aligned sample large enough for cross-fitting required")
    if set(np.unique(t)) != {0, 1}:
        raise ValueError("binary treatment required")
    p = np.zeros(len(y))
    m1 = np.zeros(len(y))
    m0 = np.zeros(len(y))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in kf.split(x):
        clf = RandomForestClassifier(
            n_estimators=max(100, n_estimators // 2),
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(x[train], t[train])
        p[test] = clf.predict_proba(x[test])[:, 1]
        for arm, target in [(1, m1), (0, m0)]:
            idx = train[t[train] == arm]
            if len(idx) < 5:
                raise ValueError("insufficient observations in a treatment arm")
            reg = RandomForestRegressor(
                n_estimators=max(100, n_estimators // 2),
                min_samples_leaf=5,
                random_state=seed + arm,
                n_jobs=1,
            )
            reg.fit(x[idx], y[idx])
            target[test] = reg.predict(x[test])
    p = np.clip(p, 0.02, 0.98)
    psi = (m1 - m0) + t * (y - m1) / p - (1 - t) * (y - m0) / (1 - p)
    forest = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=max(5, len(y) // 100),
        random_state=seed + 7,
        n_jobs=1,
    )
    forest.fit(x, psi)
    cate = forest.predict(x)
    return OrthogonalForestResult(
        np.asarray(cate, float),
        float(np.mean(psi)),
        float(np.std(psi, ddof=1) / np.sqrt(len(psi))),
        float(p.min()),
        float(p.max()),
        tuple(float(v) for v in forest.feature_importances_),
    )
