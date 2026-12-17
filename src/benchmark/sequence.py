"""Sequence view of a transpiled circuit and an attention-pooling ranker in numpy.

A transpiled circuit is a **DAG of layers running in parallel**, not a time series:
the tokens produced here describe whole layers, and the model has to decide which
layers matter instead of walking them in order. That is why attention pooling comes
first: it is the cheapest way to answer "does layer order and structure carry
anything the aggregate features in ``features.py`` do not".

No dependency beyond numpy, so this model is the gate a torch LSTM/Transformer has
to beat before it is worth its weight (see ``docs/benchmark-dataset.md`` section 9).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.devices import DeviceSpec, gate_error, load_devices
from src.benchmark.physics import layer_tokens

TOKEN_FEATURES = ("num_gates", "num_qubits_touched", "two_qubit_gates",
                  "mean_error", "max_error", "layer_error")


def token_matrix(circuit, error_of) -> np.ndarray:
    """``(n_layers, len(TOKEN_FEATURES))`` matrix; positions where layers are missing stay absent."""
    tokens = layer_tokens(circuit, error_of)
    if not tokens:
        raise ValueError("Circuit has no gate layer to encode")
    return np.array([[float(token[name]) for name in TOKEN_FEATURES] for token in tokens])


def build_sequences(benchmark_dir: str | Path = "data/benchmark") -> tuple[list[np.ndarray], pd.DataFrame]:
    """One token matrix per (circuit, device) pair, aligned with the label table order."""
    from qiskit import qpy

    root = Path(benchmark_dir)
    devices = {spec.name: spec for spec in load_devices(root / "devices.json")}
    labels = pd.read_csv(root / "ground_truth.csv")
    sequences, rows = [], []
    for label in labels.itertuples():
        spec = devices[label.backend_name]
        path = root / "transpiled" / f"{label.circuit_id}__{spec.name}.qpy"
        if not path.exists():
            raise FileNotFoundError(f"Missing transpiled circuit: {path}")
        with path.open("rb") as stream:
            circuit = qpy.load(stream)[0]
        error_of = (lambda device: (lambda gate, qubits: gate_error(device, gate, qubits)))(spec)
        sequences.append(token_matrix(circuit, error_of))
        rows.append({
            "circuit_id": label.circuit_id,
            "backend_name": label.backend_name,
            "ground_truth_relevance": float(label.ground_truth_relevance),
            "mean_fidelity": float(label.mean_fidelity),
            "tie_group": int(label.tie_group),
        })
    return sequences, pd.DataFrame(rows)


def save_sequences(path: str | Path, sequences: list[np.ndarray], labels: pd.DataFrame) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        lengths=np.array([len(sequence) for sequence in sequences]),
        matrices=np.concatenate(sequences),
        label_json=json.dumps(labels.to_dict(orient="list")),
    )
    return output


def align_sequences(sequences: list[np.ndarray], labels: pd.DataFrame,
                    table: pd.DataFrame) -> list[np.ndarray]:
    """Reorder sequences so index i matches row i of ``table``."""
    lookup = {(row.circuit_id, row.backend_name): sequence
              for row, sequence in zip(labels.itertuples(), sequences)}
    ordered = []
    for circuit, backend in zip(table["circuit_id"], table["backend_name"]):
        try:
            ordered.append(lookup[(circuit, backend)])
        except KeyError as error:
            raise KeyError(f"No token sequence for {circuit}/{backend}") from error
    return ordered


def load_sequences(path: str | Path) -> tuple[list[np.ndarray], pd.DataFrame]:
    payload = np.load(Path(path), allow_pickle=False)
    lengths = payload["lengths"]
    matrices = payload["matrices"]
    sequences, cursor = [], 0
    for length in lengths:
        sequences.append(matrices[cursor:cursor + int(length)])
        cursor += int(length)
    return sequences, pd.DataFrame(json.loads(str(payload["label_json"])))


class AttentionPoolRanker:
    """Attention pooling over layer tokens with a listwise softmax objective.

    ``score = w · sum_t a_t t_t`` where ``a = softmax(T v)``. Both ``v`` (which layers
    matter) and ``w`` (how a pooled layer becomes a score) are trained together, so the
    gradient tells us whether the pooling learned anything at all: with ``v`` stuck at
    zero the model degenerates to mean pooling.
    """

    def __init__(self, l2: float = 1e-2, learning_rate: float = 0.1, epochs: int = 400,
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
        self.query: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_groups = 0

    def _standardise(self, matrix: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = matrix.mean(axis=0)
            scale = matrix.std(axis=0)
            self.scale_ = np.where(scale > 0, scale, 1.0)
        return (matrix - self.mean_) / self.scale_

    
    def _forward(self, matrix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return (score, d_score/d_w, d_score/d_v, attention weights)."""
        if self.weights is None or self.query is None:
            raise ValueError("Model is not fitted")

        logits = matrix @ self.query
        attention = np.exp(logits - logits.max())
        attention /= attention.sum()

        pooled = attention @ matrix
        per_layer = matrix @ self.weights
        score = float(pooled @ self.weights)

        # Correct gradient of score with respect to attention query.
        grad_query = (
            attention[:, None]
            * (per_layer - score)[:, None]
            * matrix
        ).sum(axis=0)

        return score, pooled, grad_query, attention


    def fit(self, sequences: list[np.ndarray], groups: np.ndarray,
            relevance: np.ndarray) -> "AttentionPoolRanker":
        if not sequences:
            raise ValueError("No sequences provided")

        groups = np.asarray(groups)
        relevance = np.asarray(relevance, dtype=float)

        if len(sequences) != len(groups) or len(groups) != len(relevance):
            raise ValueError("sequences, groups and relevance must have equal lengths")

        if not np.isfinite(relevance).all():
            raise ValueError("relevance must contain finite values")

        all_tokens = np.concatenate(sequences, axis=0)
        self.mean_ = all_tokens.mean(axis=0)
        scale = all_tokens.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)

        standardised = [
            self._standardise(sequence) for sequence in sequences
        ]

        self.weights = np.zeros(standardised[0].shape[1])
        self.query = np.zeros(standardised[0].shape[1])

        unique_groups = np.unique(groups)
        group_indices = [
            np.flatnonzero(groups == group) for group in unique_groups
        ]

        targets = []
        valid_indices = []

        for indices in group_indices:
            target = relevance[indices]
            if target.sum() <= 0:
                continue
            targets.append(target / target.sum())
            valid_indices.append(indices)

        if not valid_indices:
            raise ValueError("No groups have positive relevance")

        self.n_groups = len(valid_indices)

        for _ in range(self.epochs):
            grad_w = self.l2 * self.weights
            grad_v = self.l2 * self.query

            for indices, target in zip(valid_indices, targets):
                outputs = [
                    self._forward(standardised[i]) for i in indices
                ]
                scores = np.array([item[0] for item in outputs])
                pooled = [item[1] for item in outputs]
                grad_queries = [item[2] for item in outputs]

                probabilities = np.exp(scores - scores.max())
                probabilities /= probabilities.sum()

                delta = probabilities - target

                grad_w += sum(
                    d * p for d, p in zip(delta, pooled)
                )
                grad_v += sum(
                    d * g for d, g in zip(delta, grad_queries)
                )

            self.weights -= self.learning_rate * grad_w / self.n_groups
            self.query -= self.learning_rate * grad_v / self.n_groups

        return self

    def predict(self, sequences: list[np.ndarray]) -> np.ndarray:
        if self.weights is None or self.query is None:
            raise ValueError("Model is not fitted")

        scores = []
        for sequence in sequences:
            standardised = self._standardise(sequence)
            score, _, _, _ = self._forward(standardised)
            scores.append(score)

        return np.asarray(scores)

    
def fit_sequences_out_of_fold(
    sequences: list[np.ndarray],
    table: pd.DataFrame,
    fold_of: dict,
    model_factory,
) -> np.ndarray:
    """Train sequence rankers out-of-fold, grouping by circuit."""
    predictions = np.full(len(table), np.nan)

    circuit_ids = table["circuit_id"].to_numpy()
    relevance = table["ground_truth_relevance"].to_numpy(dtype=float)

    for fold in sorted(set(fold_of.values())):
        train_idx = np.array([
            i for i, circuit in enumerate(circuit_ids)
            if fold_of[circuit] != fold
        ])
        test_idx = np.array([
            i for i, circuit in enumerate(circuit_ids)
            if fold_of[circuit] == fold
        ])

        model = model_factory()

        model.fit(
            [sequences[i] for i in train_idx],
            circuit_ids[train_idx],
            relevance[train_idx],
        )

        predictions[test_idx] = model.predict(
            [sequences[i] for i in test_idx]
        )

    if not np.isfinite(predictions).all():
        raise ValueError("Some out-of-fold predictions are missing or non-finite")

    return predictions

