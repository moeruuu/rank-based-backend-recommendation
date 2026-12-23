import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.recommender.core import (CircuitError, Recommender, parse_circuit, pair_features,
                                  sample_circuit, validate_circuit)

ROOT = Path("data/benchmark")
QASM = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0],q[1];\ncx q[1],q[2];\n'


class ParseTests(unittest.TestCase):
    def test_rejects_bad_input(self):
        for bad in ("", "garbage", 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[7];\nh q[0];',
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nh q[0];'):
            with self.assertRaises(CircuitError):
                parse_circuit(bad)

    def test_final_measurements_are_stripped(self):
        circuit = parse_circuit(QASM + "creg c[3];\nmeasure q -> c;\n")
        self.assertEqual(circuit.num_qubits, 3)
        self.assertNotIn("measure", circuit.count_ops())

    def test_sample_circuits_round_trip_through_qasm_text(self):
        # the app shows qasm2.dumps(sample) and parses that text back; sx / cp / cu ... must be readable
        from qiskit import qasm2
        for kind in ("GHZ", "QFT", "Random", "Bernstein-Vazirani", "QAOA"):
            for n in (2, 3, 4, 5):
                text = qasm2.dumps(sample_circuit(kind, n))
                self.assertEqual(parse_circuit(text).num_qubits, n, (kind, n))
        for p in (1, 2, 3):
            for graph in ("ring", "line"):
                text = qasm2.dumps(sample_circuit("QAOA", 4, p=p, graph=graph))
                self.assertEqual(parse_circuit(text).num_qubits, 4, (p, graph))

    def test_bernstein_vazirani_sample_reveals_the_secret(self):
        from qiskit.quantum_info import Statevector
        for n, secret in ((3, "10"), (4, "101"), (5, "1011"), (5, "0110")):
            probabilities = Statevector(sample_circuit("Bernstein-Vazirani", n, secret=secret)).probabilities_dict(
                qargs=list(range(n - 1)))
            # Qiskit prints qubit 0 last, so the read-out string is the secret reversed
            self.assertAlmostEqual(probabilities.get(secret[::-1], 0.0), 1.0, places=9, msg=(n, secret))

    def test_bad_sample_options_rejected(self):
        for kwargs in ({"secret": "12"}, {"secret": "1"}, {"secret": "10101"}):
            with self.assertRaises(CircuitError):
                sample_circuit("Bernstein-Vazirani", 4, **kwargs)
        with self.assertRaises(CircuitError):
            sample_circuit("QAOA", 4, p=4)
        with self.assertRaises(CircuitError):
            sample_circuit("QAOA", 4, graph="star")

    def test_mid_circuit_measure_rejected(self):
        text = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nh q[0];\nmeasure q[0] -> c[0];\ncx q[0],q[1];\n'
        with self.assertRaises(CircuitError):
            parse_circuit(text)


@unittest.skipUnless((ROOT / "features.csv").exists(), "benchmark not present")
class RecommendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = Recommender()

    def test_features_match_the_benchmark_table(self):
        """The recommender must build the same row as ``build_feature_table`` for a benchmark pair."""
        from src.benchmark.circuits import build_circuit, load_catalog
        from src.benchmark.features import FEATURE_COLUMNS, READOUT_COLUMNS
        table = pd.read_csv(ROOT / "features.csv")
        for spec in [s for s in load_catalog() if s.circuit_id in ("GHZ_4", "QFT_3", "RANDOM_5_42")]:
            frame = self.rec.feature_frame(build_circuit(spec))
            for _, row in frame.iterrows():
                ref = table[(table.circuit_id == spec.circuit_id) & (table.backend_name == row.backend)].iloc[0]
                for column in FEATURE_COLUMNS + READOUT_COLUMNS:
                    self.assertAlmostEqual(float(row[column]), float(ref[column]), places=9,
                                           msg=f"{spec.circuit_id} {row.backend} {column}")

    def test_ranking_is_a_permutation_with_valid_confidence(self):
        out = self.rec.recommend(parse_circuit(QASM))
        self.assertEqual(sorted(out.table.rank_model_c), [1, 2, 3, 4])
        self.assertEqual(set(out.table.backend), {"fake_manila", "fake_lima", "fake_athens", "fake_belem"})
        self.assertIn(out.confidence.level, {"Cao", "Trung bình", "Thấp"})
        self.assertTrue(0.0 <= out.confidence.tree_vote <= 1.0)
        self.assertTrue(out.table.predicted_fidelity.between(0, 1).all())

    def test_deterministic(self):
        c = sample_circuit("GHZ", 4)
        self.assertEqual(self.rec.recommend(c).table.backend.tolist(), self.rec.recommend(c).table.backend.tolist())

    def test_out_of_range_circuit_is_flagged_and_not_high_confidence(self):
        from qiskit import QuantumCircuit
        c = QuantumCircuit(5)
        for _ in range(80):
            for i in range(4):
                c.cx(i, i + 1)
        out = self.rec.recommend(c)
        self.assertTrue(out.confidence.warnings)
        self.assertNotEqual(out.confidence.level, "Cao")

    def test_level_rule(self):
        self.assertEqual(Recommender.level(0.9, True, 0.05, []), "Cao")
        self.assertEqual(Recommender.level(0.9, False, 0.05, []), "Trung bình")
        self.assertEqual(Recommender.level(0.3, True, 0.05, []), "Thấp")
        self.assertEqual(Recommender.level(0.9, True, 0.05, ["x"]), "Trung bình")
        self.assertEqual(Recommender.level(0.4, True, 0.05, ["x"]), "Thấp")


if __name__ == "__main__":
    unittest.main()
