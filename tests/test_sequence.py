import unittest

import numpy as np
import pandas as pd

from src.benchmark import torch_sequence
from src.benchmark.sequence import (AttentionPoolRanker, TOKEN_FEATURES, align_sequences,
                                    build_sequences, fit_sequences_out_of_fold, token_matrix)


def synthetic_sequences(circuits=6, candidates=4, layers=5, seed=0):
    """Sequences whose best candidate has the largest worst-layer error."""
    rng = np.random.default_rng(seed)
    sequences, rows = [], []
    for circuit in range(circuits):
        circuit_id = f"C{circuit}"
        quality = np.sort(rng.uniform(0.2, 1.0, size=candidates))
        for index in range(candidates):
            matrix = np.zeros((layers, len(TOKEN_FEATURES)))
            matrix[:, TOKEN_FEATURES.index("max_error")] = quality[index] * 0.01
            matrix[:, TOKEN_FEATURES.index("num_gates")] = 1.0
            sequences.append(matrix)
            rows.append({"circuit_id": circuit_id, "backend_name": f"d{index}",
                         "ground_truth_relevance": quality[index] / quality.max()})
    return sequences, pd.DataFrame(rows)


class TestTokenMatrix(unittest.TestCase):
    def test_shape_and_columns(self):
        try:
            from qiskit import QuantumCircuit
        except ModuleNotFoundError:
            self.skipTest("qiskit is not installed")
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        matrix = token_matrix(circuit, lambda gate, qubits: 0.01)
        self.assertEqual(matrix.shape[1], len(TOKEN_FEATURES))
        self.assertGreaterEqual(matrix.shape[0], 1)
        self.assertTrue(np.isfinite(matrix).all())

    def test_circuit_without_gates_is_rejected(self):
        try:
            from qiskit import QuantumCircuit
        except ModuleNotFoundError:
            self.skipTest("qiskit is not installed")
        empty = QuantumCircuit(2, 2)
        empty.measure([0, 1], [0, 1])
        with self.assertRaises(ValueError):
            token_matrix(empty, lambda gate, qubits: 0.01)


class TestAttentionPoolRanker(unittest.TestCase):
    def setUp(self):
        self.sequences, self.labels = synthetic_sequences()

    def test_learns_to_prefer_the_better_candidate(self):
        model = AttentionPoolRanker(l2=0.0, epochs=300, learning_rate=0.2)
        model.fit(self.sequences, self.labels.circuit_id.to_numpy(),
                  self.labels.ground_truth_relevance.to_numpy())
        scores = model.predict(self.sequences)
        frame = self.labels.assign(score=scores)
        for circuit in ("C0", "C3"):
            block = frame[frame.circuit_id == circuit].sort_values("score", ascending=False)
            self.assertAlmostEqual(block.ground_truth_relevance.iloc[0], 1.0)
        self.assertEqual(model.n_groups, 6)

    def test_pooling_is_a_weighted_mean_of_layers(self):
        model = AttentionPoolRanker(l2=0.0, epochs=20, learning_rate=0.1)
        model.fit(self.sequences, self.labels.circuit_id.to_numpy(),
                  self.labels.ground_truth_relevance.to_numpy())
        # One layer of varying length must not blow up the score.
        short = self.sequences[0][:1]
        long = self.sequences[0]
        self.assertTrue(np.isfinite(model.predict([short, long])).all())

    def test_validation(self):
        with self.assertRaises(ValueError):
            AttentionPoolRanker().predict([np.zeros((2, 3))])
        with self.assertRaises(ValueError):
            AttentionPoolRanker().fit(self.sequences, np.array(["C0"] * len(self.sequences)),
                                      np.ones(len(self.sequences)))
        with self.assertRaises(ValueError):
            AttentionPoolRanker(temperature=0)

    def test_out_of_fold_covers_every_row(self):
        fold_of = {f"C{i}": i % 3 for i in range(6)}
        scores = fit_sequences_out_of_fold(self.sequences, self.labels, fold_of,
                                           model_factory=lambda: AttentionPoolRanker(epochs=30))
        self.assertEqual(len(scores), len(self.labels))
        self.assertFalse(np.isnan(scores).any())
        with self.assertRaises(ValueError):
            fit_sequences_out_of_fold(self.sequences, self.labels, {"C0": 0})


class TestSequenceHelpers(unittest.TestCase):
    def test_align_reorders_and_reports_missing(self):
        sequences, labels = synthetic_sequences()
        table = labels.iloc[[3, 0, 5]].reset_index(drop=True)
        ordered = align_sequences(sequences, labels, table)
        self.assertIs(ordered[1], sequences[0])
        broken = table.copy()
        broken.loc[0, "backend_name"] = "does-not-exist"
        with self.assertRaises(KeyError):
            align_sequences(sequences, labels, broken)

    def test_torch_is_optional(self):
        # Importing the module must never fail, whether or not torch is installed.
        self.assertIsInstance(torch_sequence.torch_available(), bool)


@unittest.skipUnless(torch_sequence.torch_available(), "torch is not installed")
class TestTorchSequenceModels(unittest.TestCase):
    def setUp(self):
        self.sequences, self.labels = synthetic_sequences(circuits=6, layers=4)
        self.fold_of = {f"C{i}": i % 3 for i in range(6)}

    def test_both_models_produce_a_score_per_pair(self):
        for kind in ("lstm", "transformer"):
            scores = torch_sequence.fit_out_of_fold(
                kind, self.sequences, self.labels, self.fold_of, epochs=3, patience=1)
            self.assertEqual(len(scores), len(self.labels))
            self.assertTrue(np.isfinite(scores).all(), kind)

    def test_padding_handles_different_lengths(self):
        sequences, labels = synthetic_sequences(circuits=6, layers=4)
        sequences[0] = sequences[0][:2]  # one short sequence among long ones
        scores = torch_sequence.fit_out_of_fold("lstm", sequences, labels, self.fold_of,
                                               epochs=2, patience=1)
        self.assertTrue(np.isfinite(scores).all())

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            torch_sequence.fit_out_of_fold("gru", self.sequences, self.labels, self.fold_of,
                                          epochs=1)


if __name__ == "__main__":
    unittest.main()
