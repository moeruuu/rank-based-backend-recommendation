"""Model A with readout error: prod(1 - gate_error) * prod over measured qubits (1 - readout_error)."""
import json
import math
import unittest
from pathlib import Path

import pandas as pd

from src.benchmark.physics import (gate_readout_success, gate_success, measured_qubits,
                                   readout_success)

READOUT = {0: 0.02, 1: 0.05, 2: 0.10, 3: 0.20, 4: 0.30}


def flat_error(gate_name, qubits):
    return 0.01 if len(qubits) == 1 else 0.03


class TestReadoutFormula(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from qiskit import QuantumCircuit
        except ModuleNotFoundError:
            raise unittest.SkipTest("qiskit is not installed")
        cls.QuantumCircuit = QuantumCircuit

    def bell(self, n=3):
        circuit = self.QuantumCircuit(n)
        circuit.h(0)
        circuit.cx(0, 1)
        return circuit

    def test_untranspiled_uses_touched_qubits(self):
        circuit = self.bell(3)  # qubit 2 is idle
        self.assertEqual(measured_qubits(circuit), (0, 1))
        score = readout_success(circuit, READOUT.get)
        self.assertAlmostEqual(score["readout_success"], (1 - 0.02) * (1 - 0.05))

    def test_explicit_measurements_win(self):
        circuit = self.bell(3)
        circuit.measure_all()
        self.assertEqual(measured_qubits(circuit), (0, 1, 2))
        score = readout_success(circuit, READOUT.get)
        self.assertAlmostEqual(score["readout_success"], 0.98 * 0.95 * 0.90)

    def test_explicit_qubit_list(self):
        score = readout_success(self.bell(), READOUT.get, qubits=[3, 4])
        self.assertAlmostEqual(score["log_readout_success"], math.log(0.8) + math.log(0.7))

    def test_transpiled_uses_final_layout(self):
        from qiskit import transpile
        from qiskit.transpiler import CouplingMap

        circuit = self.bell(2)
        compiled = transpile(circuit, coupling_map=CouplingMap.from_line(5), basis_gates=["cx", "rz", "sx", "x"],
                             initial_layout=[3, 4], seed_transpiler=1)
        self.assertEqual(measured_qubits(compiled), (3, 4))

    def test_total_is_gate_times_readout(self):
        circuit = self.bell(3)
        total = gate_readout_success(circuit, flat_error, READOUT.get)
        gates = gate_success(circuit, flat_error)
        self.assertAlmostEqual(total["log_success_probability"], gates["log_success_probability"])
        self.assertAlmostEqual(total["total_success_probability"],
                               gates["success_probability"] * 0.98 * 0.95)

    def test_readout_lowers_score_and_can_flip_the_ranking(self):
        circuit = self.bell(2)
        # device X: better gates, much worse readout; device Y: the opposite
        x = gate_readout_success(circuit, lambda g, q: 0.001, lambda q: 0.20)
        y = gate_readout_success(circuit, lambda g, q: 0.010, lambda q: 0.01)
        self.assertGreater(x["success_probability"], y["success_probability"])
        self.assertLess(x["total_success_probability"], y["total_success_probability"])

    def test_invalid_readout_error(self):
        with self.assertRaises(ValueError):
            readout_success(self.bell(), lambda q: 1.0)
        with self.assertRaises(ValueError):
            readout_success(self.bell(), lambda q: -0.1)


class TestCommittedReadoutScores(unittest.TestCase):
    def test_feature_table_column_is_the_sum(self):
        path = Path("data/benchmark/features.csv")
        table = pd.read_csv(path)
        if "log_success_with_readout" not in table:
            self.skipTest("features.csv predates the readout columns")
        diff = (table.log_success_probability + table.log_readout_success - table.log_success_with_readout).abs()
        self.assertLess(diff.max(), 1e-12)
        self.assertTrue((table.log_readout_success < 0).all())

    def test_model_a_scores_are_reproduced(self):
        path = Path("data/processed/model_a_scores.csv")
        scores = pd.read_csv(path)
        if "total_success_probability" not in scores:
            self.skipTest("model_a_scores.csv predates the readout columns")
        readout = pd.read_csv("data/calibration/qubit_calibration.csv")
        lookup = {(r.backend_name, int(r.qubit)): float(r.readout_error) for r in readout.itertuples()}
        for row in scores.itertuples():
            qubits = json.loads(row.measured_qubits)
            expected = sum(math.log1p(-lookup[(row.backend_name, q)]) for q in qubits)
            self.assertAlmostEqual(row.log_readout_success, expected, places=12)
            self.assertAlmostEqual(row.log_total_success_probability,
                                   row.log_success_probability + row.log_readout_success, places=12)
        ranks = scores.groupby("circuit_id")["total_success_probability"].rank(method="min", ascending=False)
        self.assertTrue((ranks.astype(int) == scores["rank"]).all())


if __name__ == "__main__":
    unittest.main()
