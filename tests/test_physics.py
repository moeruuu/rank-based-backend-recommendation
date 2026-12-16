"""The shared physics layer must reproduce the scores already committed.

``src/models/model_a.py`` and ``model_b.py`` now call ``src/benchmark/physics.py``.
These tests recompute their numbers from the calibration table and the transpiled
circuits and compare against the CSVs the repository ships, so the refactor cannot
silently change what Model A or Model B report.
"""
import glob
import json
import unittest
from pathlib import Path

import pandas as pd

from src.benchmark.physics import gate_success, layer_quality, layer_tokens

CALIBRATION = Path("data/calibration/gate_calibration.csv")
TRANSPILED = Path("data/transpiled")
MODEL_A = Path("data/processed/model_a_scores.csv")
MODEL_B = Path("data/processed/model_b_scores.csv")


def load_calibration(backend):
    frame = pd.read_csv(CALIBRATION)
    frame = frame[frame.backend_name == backend]
    return {(row.gate_name, tuple(json.loads(row.qubits))): float(row.gate_error)
            for row in frame.itertuples()}


def load_circuits():
    from qiskit import qpy

    circuits = {}
    for path in sorted(TRANSPILED.glob("*.qpy")):
        circuit_id, backend = path.stem.rsplit("__", 1)
        with path.open("rb") as stream:
            circuits[(circuit_id, backend)] = qpy.load(stream)[0]
    return circuits


class TestPhysicsMatchesCommittedScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.circuits = load_circuits()
        except ModuleNotFoundError:
            raise unittest.SkipTest("qiskit is not installed")
        if not cls.circuits:
            raise unittest.SkipTest("no transpiled circuits in the repository")

    def _error_of(self, backend):
        calibration = load_calibration(backend)

        def error_of(gate_name, qubits):
            key = (gate_name, tuple(qubits))
            if key not in calibration:
                raise KeyError(key)
            return calibration[key]

        return error_of

    def test_model_a_scores_are_reproduced(self):
        expected = pd.read_csv(MODEL_A).set_index(["circuit_id", "backend_name"])
        worst = 0.0
        for (circuit_id, backend), circuit in self.circuits.items():
            score = gate_success(circuit, self._error_of(backend))
            row = expected.loc[(circuit_id, backend)]
            worst = max(worst,
                        abs(score["log_success_probability"] - row.log_success_probability),
                        abs(score["success_probability"] - row.success_probability),
                        abs(score["gate_count"] - row.gate_count))
        self.assertLess(worst, 1e-12)
        self.assertEqual(len(expected), len(self.circuits))

    def test_model_b_scores_are_reproduced(self):
        expected = pd.read_csv(MODEL_B).set_index(["circuit_id", "backend_name"])
        for (circuit_id, backend), circuit in self.circuits.items():
            score = layer_quality(circuit, self._error_of(backend))
            row = expected.loc[(circuit_id, backend)]
            for key in ("num_layers", "total_gates", "mean_layer_error", "mean_layer_success",
                        "max_layer_error", "layer_error_std"):
                self.assertAlmostEqual(score[key], float(row[key]), places=12,
                                       msg=f"{circuit_id}/{backend} {key}")

    def test_missing_calibration_is_an_error(self):
        circuit = next(iter(self.circuits.values()))
        with self.assertRaises((KeyError, ValueError)):
            gate_success(circuit, lambda name, qubits: (_ for _ in ()).throw(KeyError(name)))


class TestLayerTokens(unittest.TestCase):
    """Tokens are what a sequence model will read, so their contract is tested directly."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.circuits = load_circuits()
        except ModuleNotFoundError:
            raise unittest.SkipTest("qiskit is not installed")
        if not cls.circuits:
            raise unittest.SkipTest("no transpiled circuits in the repository")

    def _error_of(self):
        def error_of(gate_name, qubits):
            return 0.01 if len(tuple(qubits)) == 2 else 0.001

        return error_of

    def test_one_token_per_layer_and_gate_counts_agree(self):
        error_of = self._error_of()
        for (circuit_id, backend), circuit in self.circuits.items():
            tokens = layer_tokens(circuit, error_of)
            quality = layer_quality(circuit, error_of)
            self.assertEqual(len(tokens), quality["num_layers"], circuit_id)
            self.assertEqual(sum(token["num_gates"] for token in tokens),
                             quality["total_gates"], f"{circuit_id}/{backend}")

    def test_token_values_are_consistent(self):
        for circuit in self.circuits.values():
            for token in layer_tokens(circuit, self._error_of()):
                self.assertEqual(token["num_gates"], len(token["gate_names"]))
                self.assertGreaterEqual(token["num_gates"], 1)
                self.assertGreaterEqual(token["num_qubits_touched"], 1)
                self.assertLessEqual(token["num_qubits_touched"], circuit.num_qubits)
                self.assertTrue(0.0 <= token["mean_error"] <= token["max_error"] < 1.0)
                self.assertTrue(0.0 <= token["layer_error"] < 1.0)
                self.assertGreaterEqual(token["two_qubit_gates"], 0)
                self.assertLessEqual(token["two_qubit_gates"], token["num_gates"])

    def test_two_qubit_count_matches_cx_gates(self):
        for circuit in self.circuits.values():
            tokens = layer_tokens(circuit, self._error_of())
            cx_from_tokens = sum(token["two_qubit_gates"] for token in tokens)
            cx_from_circuit = sum(1 for item in circuit.data if item.operation.name == "cx")
            self.assertEqual(cx_from_tokens, cx_from_circuit)

    def test_gate_names_are_the_operations_carried_by_the_layer(self):
        circuit = next(iter(self.circuits.values()))
        allowed = {item.operation.name for item in circuit.data}
        for token in layer_tokens(circuit, self._error_of()):
            self.assertTrue(set(token["gate_names"]) <= allowed)
            self.assertNotIn("measure", token["gate_names"])
            self.assertNotIn("barrier", token["gate_names"])

    def test_circuit_without_gates_gives_no_token(self):
        from qiskit import QuantumCircuit

        empty = QuantumCircuit(2, 2)
        empty.measure([0, 1], [0, 1])
        self.assertEqual(layer_tokens(empty, self._error_of()), [])


if __name__ == "__main__":
    unittest.main()
