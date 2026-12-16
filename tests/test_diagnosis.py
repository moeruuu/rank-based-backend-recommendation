import unittest

import numpy as np
import pandas as pd

from scripts.diagnose_test_b import (device_order_correlation, device_summary, order_stability,
                                     predicted_ranks, true_winner_variety)
from scripts.run_benchmark_eval import add_interactions, fuse, zscore_within


def table():
    rows = []
    for circuit in ("C0", "C1"):
        for device, score in zip(("a", "b", "c"), (0.9, 0.5, 0.1)):
            rows.append({"circuit_id": circuit, "backend_name": device, "score": score})
    return pd.DataFrame(rows)


class TestFusionHelpers(unittest.TestCase):
    def test_zscore_is_per_circuit(self):
        frame = table()
        z = zscore_within(frame.score.to_numpy(), frame.circuit_id.to_numpy())
        for circuit in ("C0", "C1"):
            block = z[(frame.circuit_id == circuit).to_numpy()]
            self.assertAlmostEqual(block.mean(), 0.0, places=12)
            self.assertAlmostEqual(block.std(), 1.0, places=6)

    def test_constant_scores_do_not_divide_by_zero(self):
        z = zscore_within(np.array([1.0, 1.0, 1.0]), np.array(["C0", "C0", "C0"]))
        self.assertTrue(np.all(z == 0))

    def test_alpha_extremes_reproduce_each_input_order(self):
        frame = table()
        learned = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
        physics = np.array([2.0, 1.0, 0.0, 2.0, 1.0, 0.0])
        groups = frame.circuit_id.to_numpy()
        self.assertTrue(np.allclose(zscore_within(fuse(learned, physics, groups, 1.0), groups),
                                    zscore_within(learned, groups)))
        self.assertTrue(np.allclose(zscore_within(fuse(learned, physics, groups, 0.0), groups),
                                    zscore_within(physics, groups)))
        with self.assertRaises(ValueError):
            fuse(learned, physics, groups, 1.5)


class TestInteractionFeatures(unittest.TestCase):
    def test_columns_are_products_of_existing_features(self):
        frame = pd.DataFrame([{
            "gate_count": 10, "mean_1q_error": 0.001, "transpiled_two_qubit_gates": 4,
            "mean_2q_error": 0.01, "depth": 5, "max_2q_error": 0.02, "num_qubits": 3,
            "mean_readout_error": 0.02, "num_layers": 6,
        }])
        out = add_interactions(frame)
        self.assertAlmostEqual(out.gates_x_1q.iloc[0], 0.01)
        self.assertAlmostEqual(out.twoq_x_2q.iloc[0], 0.04)
        self.assertAlmostEqual(out.depth_x_2q.iloc[0], 0.1)
        self.assertAlmostEqual(out.qubits_x_readout.iloc[0], 0.06)
        self.assertAlmostEqual(out.layers_per_gate.iloc[0], 0.6)
        self.assertAlmostEqual(out.log_2q_over_1q.iloc[0], np.log(10.0))

    def test_original_columns_are_untouched(self):
        frame = pd.DataFrame([{"gate_count": 1, "mean_1q_error": 0.1, "transpiled_two_qubit_gates": 1,
                               "mean_2q_error": 0.1, "depth": 1, "max_2q_error": 0.1,
                               "num_qubits": 1, "mean_readout_error": 0.1, "num_layers": 1}])
        out = add_interactions(frame)
        self.assertEqual(frame.shape[1] + 6, out.shape[1])


class TestDiagnosisHelpers(unittest.TestCase):
    def setUp(self):
        frame = table()
        truth = []
        for circuit in ("C0", "C1"):
            for rank, (device, fidelity) in enumerate(
                    zip(("a", "b", "c"), (0.9, 0.5, 0.1)), start=1):
                truth.append({"circuit_id": circuit, "backend_name": device,
                              "mean_fidelity": fidelity, "ground_truth_rank": rank})
        self.frame, self.truth = frame, pd.DataFrame(truth)

    def test_predicted_ranks_follow_the_score(self):
        ranks = predicted_ranks(self.frame, "score")
        self.assertEqual(list(ranks), [1, 2, 3, 1, 2, 3])

    def test_ranks_realign_when_the_rows_arrive_shuffled(self):
        shuffled = self.frame.sample(frac=1.0, random_state=0)
        ranks = predicted_ranks(shuffled, "score")
        lookup = dict(zip(shuffled.backend_name, ranks))
        self.assertEqual(lookup["a"], 1)  # highest score keeps rank 1 after shuffling
        self.assertEqual(lookup["c"], 3)
        # Two circuits of three candidates: every rank appears exactly twice.
        self.assertEqual(ranks.value_counts().sort_index().tolist(), [2, 2, 2])

    def test_device_summary_and_order_correlation(self):
        summary = device_summary(self.frame, self.truth, "score")
        self.assertEqual(list(summary.backend_name), ["a", "b", "c"])
        self.assertAlmostEqual(summary.rank_std.max(), 0.0)
        self.assertAlmostEqual(device_order_correlation(summary), 1.0)

    def test_stability_detects_a_frozen_prediction(self):
        stability = order_stability(self.frame, "score")
        self.assertEqual(stability["distinct_predicted_winners"], 1)
        self.assertAlmostEqual(stability["most_common_share"], 1.0)

    def test_true_variety_counts_the_devices_that_win_somewhere(self):
        variety = true_winner_variety(self.truth)
        self.assertEqual(variety["circuits"], 2)
        self.assertEqual(variety["distinct_true_winners"], 1)

    def test_true_variety_only_counts_the_scored_devices(self):
        truth = self.truth.copy()
        extra = pd.DataFrame([{"circuit_id": "C0", "backend_name": "z", "mean_fidelity": 0.99,
                               "ground_truth_rank": 0}])
        variety = true_winner_variety(pd.concat([truth, extra], ignore_index=True), self.frame)
        self.assertEqual(variety["distinct_true_winners"], 1)  # "z" is not a candidate here
        self.assertAlmostEqual(variety["top_share"], 1.0)
        self.assertEqual(variety["distinct_true_winners"], 1)


if __name__ == "__main__":
    unittest.main()
