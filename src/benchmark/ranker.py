"""Learned ranking baselines that need nothing beyond numpy.

Deliberately small: the protocol says a learned model only earns its place after
it beats the physics prior at this data scale, so the first model to try is the
cheapest one that can actually learn a ranking.

``PairwiseLogisticRanker`` is a Bradley-Terry style model: it never sees an
absolute fidelity, only the difference between two candidates of the same circuit.
That matters here because GHZ sits near 0.9 while QFT sits near 0.999 - a plain
regression on fidelity would spend all its capacity on the QFT scale.
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


class PairwiseLogisticRanker:
    """Logistic model on within-group feature differences, fitted by full-batch GD."""

    def __init__(self, l2: float = 1e-2, learning_rate: float = 0.5, epochs: int = 600,
                 min_gap: float = 0.0):
        if l2 < 0:
            raise ValueError("l2 must be nonnegative")
        if learning_rate <= 0 or epochs < 1:
            raise ValueError("learning_rate must be positive and epochs >= 1")
        self.l2 = float(l2)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.min_gap = float(min_gap)
        self.weights: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_pairs: int = 0

    def _standardise(self, matrix: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = matrix.mean(axis=0)
            scale = matrix.std(axis=0)
            self.scale_ = np.where(scale > 0, scale, 1.0)
        return (matrix - self.mean_) / self.scale_

    def _differences(self, matrix: np.ndarray, groups: np.ndarray,
                     scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        left, right = [], []
        for group in np.unique(groups):
            index = np.flatnonzero(groups == group)
            for i in range(len(index)):
                for j in range(i + 1, len(index)):
                    a, b = index[i], index[j]
                    if scores[a] - scores[b] > self.min_gap:
                        left.append(a)
                        right.append(b)
                    elif scores[b] - scores[a] > self.min_gap:
                        left.append(b)
                        right.append(a)
                    # Otherwise the pair is indistinguishable: it teaches nothing.
        if not left:
            raise ValueError("No distinguishable pair to learn from")
        return matrix[left] - matrix[right], np.ones(len(left))

    def fit(self, matrix: np.ndarray, groups: np.ndarray, scores: np.ndarray) -> "PairwiseLogisticRanker":
        if len(matrix) != len(groups) or len(matrix) != len(scores):
            raise ValueError("matrix, groups and scores must have the same length")
        if len(np.unique(groups)) < 2:
            raise ValueError("Need candidates from at least two circuits")
        standardised = self._standardise(np.asarray(matrix, dtype=float), fit=True)
        differences, targets = self._differences(standardised, np.asarray(groups),
                                                np.asarray(scores, dtype=float))
        self.n_pairs = len(differences)
        weights = np.zeros(differences.shape[1])
        for _ in range(self.epochs):
            probability = _sigmoid(differences @ weights)
            gradient = (probability - targets) @ differences / len(differences) + self.l2 * weights
            weights -= self.learning_rate * gradient
        self.weights = weights
        return self

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise ValueError("Model is not fitted")
        return self._standardise(np.asarray(matrix, dtype=float)) @ self.weights


def rank_within_group(table: pd.DataFrame, scores: np.ndarray,
                      group_column: str = "circuit_id") -> pd.Series:
    """Predicted rank 1..n per circuit; ties broken by backend name for determinism."""
    frame = pd.DataFrame({"group": table[group_column].to_numpy(),
                          "backend": table["backend_name"].to_numpy(),
                          "score": np.asarray(scores, dtype=float)})
    frame = frame.sort_values(["group", "score", "backend"], ascending=[True, False, True])
    frame["predicted_rank"] = frame.groupby("group").cumcount() + 1
    return frame.set_index(["group", "backend"])["predicted_rank"].reindex(
        pd.MultiIndex.from_arrays([table[group_column].to_numpy(), table["backend_name"].to_numpy()])
    ).to_numpy()


class ListwiseSoftmaxRanker:
    """ListNet-style model: softmax over the candidates of one circuit.

    The pairwise model above only learns "A beats B", which is enough to order the
    list but says nothing about how confident it is - and the top-1 answer needs
    exactly that. Here the whole candidate set is normalised together, so the loss
    is dominated by getting the best device right.

    Targets are the tie-aware relevance of each candidate, so two indistinguishable
    devices share the probability mass instead of one being arbitrarily labelled
    the winner.
    """

    def __init__(self, l2: float = 1e-2, learning_rate: float = 0.2, epochs: int = 800,
                 temperature: float = 0.3):
        if l2 < 0:
            raise ValueError("l2 must be nonnegative")
        if learning_rate <= 0 or epochs < 1:
            raise ValueError("learning_rate must be positive and epochs >= 1")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.l2 = float(l2)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.temperature = float(temperature)
        self.weights: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_groups: int = 0

    def _standardise(self, matrix: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = matrix.mean(axis=0)
            scale = matrix.std(axis=0)
            self.scale_ = np.where(scale > 0, scale, 1.0)
        return (matrix - self.mean_) / self.scale_

    def fit(self, matrix: np.ndarray, groups: np.ndarray, relevance: np.ndarray) -> "ListwiseSoftmaxRanker":
        matrix = np.asarray(matrix, dtype=float)
        groups = np.asarray(groups)
        relevance = np.asarray(relevance, dtype=float)
        if len(matrix) != len(groups) or len(matrix) != len(relevance):
            raise ValueError("matrix, groups and relevance must have the same length")
        unique = np.unique(groups)
        if len(unique) < 2:
            raise ValueError("Need candidates from at least two circuits")
        self.n_groups = len(unique)
        standardised = self._standardise(matrix, fit=True)
        indices = [np.flatnonzero(groups == group) for group in unique]
        targets = []
        for index in indices:
            weights = np.exp((relevance[index] - relevance[index].max()) / self.temperature)
            targets.append(weights / weights.sum())

        weights = np.zeros(standardised.shape[1])
        for _ in range(self.epochs):
            gradient = self.l2 * weights
            for index, target in zip(indices, targets):
                block = standardised[index]
                logits = block @ weights
                probabilities = np.exp(logits - logits.max())
                probabilities /= probabilities.sum()
                gradient += block.T @ (probabilities - target) / len(indices)
            weights -= self.learning_rate * gradient
        self.weights = weights
        return self

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise ValueError("Model is not fitted")
        return self._standardise(np.asarray(matrix, dtype=float)) @ self.weights


def predictions_frame(table: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """The (circuit, backend, predicted_rank) frame ``evaluate_predictions`` expects."""
    return pd.DataFrame({
        "circuit_id": table["circuit_id"].to_numpy(),
        "backend_name": table["backend_name"].to_numpy(),
        "predicted_rank": rank_within_group(table, scores).astype(int),
    })


def fit_out_of_fold(table: pd.DataFrame, feature_columns: list[str], fold_of: dict,
                    label_column: str = "mean_fidelity",
                    model_factory=None, max_train_circuits: int | None = None,
                    seed: int = 0) -> np.ndarray:
    """Train on every fold but the candidate's own circuit fold; predict out of fold.

    ``max_train_circuits`` subsamples the training circuits of each fold, which is
    how the learning curve asks "how many pairs does a model actually need".
    """
    factory = model_factory or (lambda: PairwiseLogisticRanker())
    features = table[list(feature_columns)].to_numpy(dtype=float)
    groups = table["circuit_id"].to_numpy()
    labels = table[label_column].to_numpy(dtype=float)
    missing = sorted(set(groups) - set(fold_of))
    if missing:
        raise ValueError(f"Fold assignment missing for circuits: {missing[:5]}")
    folds = np.array([fold_of[circuit] for circuit in groups])
    scores = np.full(len(table), np.nan)
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test
        if max_train_circuits is not None:
            pool = sorted(set(groups[train]))
            random.Random(f"{seed}:{int(fold)}").shuffle(pool)
            keep = set(pool[:max_train_circuits])
            train = train & np.array([group in keep for group in groups])
        if train.sum() == 0 or test.sum() == 0:
            continue
        model = factory().fit(features[train], groups[train], labels[train])
        scores[test] = model.predict(features[test])
    if np.isnan(scores).any():
        raise ValueError("Some pairs were never predicted; check the fold assignment")
    return scores
