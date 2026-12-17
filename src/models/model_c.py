"""Model C: Random Forest regression on calibration and circuit features (scikit-learn).

The forest regresses a log-scaled infidelity, ``y = log10(1 - F + EPS)``, where ``F`` is
the simulated distribution fidelity. The log scale matters because GHZ circuits sit near
F = 0.9 while QFT round trips sit near 0.999: a plain regression on ``F`` would spend its
capacity on the wide GHZ spread and ignore the small differences that decide the QFT
ranking. Candidates of one circuit are ranked by ``-y`` (highest predicted fidelity first).

Hyperparameters are fixed in advance (``FOREST_PARAMS``) and are not tuned on test data,
as ``docs/benchmark-protocol.md`` requires. The class follows the ``fit(matrix, groups,
target)`` / ``predict(matrix)`` interface of ``src.benchmark.ranker`` so it plugs into
``fit_out_of_fold`` unchanged; ``groups`` is accepted and ignored, because a regression
forest needs no within-circuit grouping.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

EPS = 1e-3

FOREST_PARAMS = dict(n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=1)


def to_target(fidelity) -> np.ndarray:
    """Fidelity -> log10 infidelity (lower is better)."""
    return np.log10(1.0 - np.clip(np.asarray(fidelity, dtype=float), 0.0, 1.0) + EPS)


def from_target(y) -> np.ndarray:
    """Inverse of ``to_target``."""
    return np.clip(1.0 + EPS - np.power(10.0, np.asarray(y, dtype=float)), 0.0, 1.0)


class RandomForestRanker:
    def __init__(self, random_state: int = 0, **params):
        self.params = {**FOREST_PARAMS, **params}
        self.random_state = int(random_state)
        self.forest: RandomForestRegressor | None = None
        self.n_pairs = 0

    @staticmethod
    def _clean(matrix) -> np.ndarray:
        return np.nan_to_num(np.asarray(matrix, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, matrix, groups, fidelity) -> "RandomForestRanker":
        matrix = self._clean(matrix)
        if len(matrix) == 0:
            raise ValueError("Cannot fit on an empty training set")
        self.forest = RandomForestRegressor(random_state=self.random_state, **self.params)
        self.forest.fit(matrix, to_target(fidelity))
        self.n_pairs = len(matrix)
        return self

    def _check(self):
        if self.forest is None:
            raise RuntimeError("fit the model before predicting")

    def predict_y(self, matrix) -> np.ndarray:
        self._check()
        return self.forest.predict(self._clean(matrix))

    def predict_fidelity(self, matrix) -> np.ndarray:
        return from_target(self.predict_y(matrix))

    def predict(self, matrix) -> np.ndarray:
        """Ranking score: higher is better."""
        return -self.predict_y(matrix)

    def tree_predictions(self, matrix) -> np.ndarray:
        """``[n_trees, n_rows]`` per-tree predictions of ``y``; their spread is the uncertainty."""
        self._check()
        matrix = self._clean(matrix)
        return np.stack([tree.predict(matrix) for tree in self.forest.estimators_])

    @property
    def feature_importances_(self) -> np.ndarray:
        self._check()
        return self.forest.feature_importances_
