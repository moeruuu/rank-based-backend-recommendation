import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.features import (FEATURE_COLUMNS, METADATA_COLUMNS, build_feature_table,
                                    calibration_baseline_score, device_features, model_features)
from src.benchmark.ranker import (ListwiseSoftmaxRanker, PairwiseLogisticRanker, fit_out_of_fold,
                                  predictions_frame, rank_within_group)

BENCHMARK = Path("data/benchmark")


def synthetic_table():
    """Six circuits x five candidates; the true score is a known linear function."""
    rows = []
    for circuit in range(6):
        for candidate in range(5):
            first, second = np.random.default_rng(circuit * 10 + candidate).normal(size=2)
            rows.append({"circuit_id": f"C{circuit}", "backend_name": f"d{candidate}",
                         "x1": first, "x2": second,
                         "true_score": 2.0 * first - second})
    return pd.DataFrame(rows)


class TestPairwiseLogisticRanker(unittest.TestCase):
    def setUp(self):
        self.table = synthetic_table()

    def test_learns_the_underlying_order(self):
        train = self.table[self.table.circuit_id.isin(["C0", "C1", "C2", "C3"])]
        test = self.table[self.table.circuit_id.isin(["C4", "C5"])]
        model = PairwiseLogisticRanker(l2=0.0, epochs=2000, learning_rate=2.0)
        model.fit(train[["x1", "x2"]].to_numpy(), train.circuit_id.to_numpy(),
                  train.true_score.to_numpy())
        predicted = model.predict(test[["x1", "x2"]].to_numpy())
        for circuit in ("C4", "C5"):
            mask = (test.circuit_id == circuit).to_numpy()
            self.assertEqual(list(np.argsort(-predicted[mask])),
                             list(np.argsort(-test.true_score.to_numpy()[mask])))
        self.assertGreater(model.n_pairs, 0)

    def test_pairs_within_the_gap_are_ignored(self):
        table = pd.DataFrame({
            "circuit_id": ["C0", "C0", "C0", "C0", "C1", "C1", "C1", "C1"],
            "backend_name": ["a", "b", "c", "d"] * 2,
            "x": [1.0, 2.0, 3.0, 4.0] * 2,
            "score": [0.5, 0.5005, 0.9, 0.9005] * 2,  # two near-identical pairs per circuit
        })
        model = PairwiseLogisticRanker(min_gap=1e-3, epochs=10)
        model.fit(table[["x"]].to_numpy(), table.circuit_id.to_numpy(), table.score.to_numpy())
        # Only the four cross-cluster comparisons per circuit are comparable.
        self.assertEqual(model.n_pairs, 8)

    def test_rank_within_group_is_a_permutation(self):
        scores = np.array([0.1, 0.9, 0.5, 0.3, 0.7, 0.2])
        table = pd.DataFrame({"circuit_id": ["C0", "C0", "C0", "C1", "C1", "C1"],
                              "backend_name": list("abcdef")})
        ranks = rank_within_group(table, scores)
        self.assertEqual(sorted(ranks[:3]), [1, 2, 3])
        self.assertEqual(sorted(ranks[3:]), [1, 2, 3])
        self.assertEqual(ranks[1], 1)

    def test_predictions_frame_matches_evaluate_contract(self):
        table = self.table[self.table.circuit_id == "C0"].reset_index(drop=True)
        frame = predictions_frame(table, table.true_score.to_numpy())
        self.assertEqual(sorted(frame.predicted_rank), [1, 2, 3, 4, 5])
        self.assertEqual(list(frame.columns), ["circuit_id", "backend_name", "predicted_rank"])

    def test_out_of_fold_covers_every_row(self):
        fold_of = {f"C{i}": i % 3 for i in range(6)}
        scores = fit_out_of_fold(self.table, ["x1", "x2"], fold_of,
                                 label_column="true_score",
                                 model_factory=lambda: PairwiseLogisticRanker(epochs=50))
        self.assertEqual(len(scores), len(self.table))
        self.assertFalse(np.isnan(scores).any())

    def test_unfitted_and_empty_inputs_are_errors(self):
        with self.assertRaises(ValueError):
            PairwiseLogisticRanker().predict(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            PairwiseLogisticRanker().fit(np.zeros((3, 2)), np.array(["C0"] * 3), np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            fit_out_of_fold(self.table, ["x1"], {"C0": 0}, label_column="true_score")


class TestListwiseSoftmaxRanker(unittest.TestCase):
    def setUp(self):
        self.table = synthetic_table().rename(columns={"true_score": "relevance"})

    def test_learns_the_underlying_order(self):
        train = self.table[self.table.circuit_id.isin(["C0", "C1", "C2", "C3"])]
        test = self.table[self.table.circuit_id.isin(["C4", "C5"])]
        model = ListwiseSoftmaxRanker(l2=0.0, epochs=1500, learning_rate=1.0)
        model.fit(train[["x1", "x2"]].to_numpy(), train.circuit_id.to_numpy(),
                  train.relevance.to_numpy())
        predicted = model.predict(test[["x1", "x2"]].to_numpy())
        self.assertEqual(model.n_groups, 4)
        for circuit in ("C4", "C5"):
            mask = (test.circuit_id == circuit).to_numpy()
            self.assertEqual(list(np.argsort(-predicted[mask])),
                             list(np.argsort(-test.relevance.to_numpy()[mask])))

    def test_tied_candidates_share_the_probability_mass(self):
        # Two devices the simulation cannot separate must not be split arbitrarily.
        table = pd.DataFrame({
            "circuit_id": ["C0", "C0", "C1", "C1"],
            "backend_name": ["a", "b"] * 2,
            "x": [1.0, 2.0] * 2,
            "relevance": [1.0, 1.0, 1.0, 1.0],
        })
        model = ListwiseSoftmaxRanker(l2=0.0, epochs=200, learning_rate=0.5)
        model.fit(table[["x"]].to_numpy(), table.circuit_id.to_numpy(), table.relevance.to_numpy())
        scores = model.predict(table[["x"]].to_numpy())
        self.assertAlmostEqual(scores[0], scores[1], places=6)

    def test_validation(self):
        with self.assertRaises(ValueError):
            ListwiseSoftmaxRanker().predict(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            ListwiseSoftmaxRanker().fit(np.zeros((2, 2)), np.array(["C0", "C0"]), np.array([1.0, 1.0]))
        with self.assertRaises(ValueError):
            ListwiseSoftmaxRanker(temperature=0)

    def test_works_through_out_of_fold(self):
        fold_of = {f"C{i}": i % 3 for i in range(6)}
        scores = fit_out_of_fold(self.table, ["x1", "x2"], fold_of,
                                 label_column="relevance",
                                 model_factory=lambda: ListwiseSoftmaxRanker(epochs=50))
        self.assertEqual(len(scores), len(self.table))
        self.assertFalse(np.isnan(scores).any())


class TestFeatureTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BENCHMARK / "features.csv").exists():
            raise unittest.SkipTest("run scripts.build_benchmark first")
        cls.table = build_feature_table(BENCHMARK)

    def test_shape_and_columns(self):
        # Derive the expected size from the labels so the test survives a dataset
        # rebuild, while still catching a dropped or duplicated row in the join.
        labels = pd.read_csv(BENCHMARK / "ground_truth.csv")
        self.assertEqual(len(self.table), len(labels))
        for column in FEATURE_COLUMNS:
            self.assertIn(column, self.table)
        self.assertFalse(self.table[list(FEATURE_COLUMNS)].isna().any().any())
        self.assertEqual(self.table.circuit_id.nunique(), labels.circuit_id.nunique())
        self.assertEqual(self.table.backend_name.nunique(), 28)

    def test_labels_are_carried_over(self):
        for column in ("mean_fidelity", "tie_group", "ground_truth_relevance",
                       "ground_truth_rank", "label_confident", "fidelity_standard_error"):
            self.assertIn(column, self.table)
        self.assertTrue((self.table.ground_truth_rank >= 1).all())

    def test_physics_columns_agree_with_the_pair_rows(self):
        row = self.table.iloc[0]
        self.assertLessEqual(row.log_success_probability, 0.0)
        self.assertGreaterEqual(row.mean_layer_error, 0.0)
        self.assertLessEqual(row.mean_layer_error, 1.0)
        self.assertGreaterEqual(row.gate_count, row.transpiled_two_qubit_gates)

    def test_model_matrix_order_is_stable(self):
        matrix = model_features(self.table)
        self.assertEqual(matrix.shape, (len(self.table), len(FEATURE_COLUMNS)))
        self.assertTrue(np.isfinite(matrix).all())

    def test_coherence_times_are_metadata_not_features(self):
        # The ablation showed t1/t2 never reach the label, so they must stay out of the
        # model input while remaining available as diagnostic columns.
        for column in METADATA_COLUMNS:
            self.assertNotIn(column, FEATURE_COLUMNS)
            self.assertIn(column, self.table)

    def test_device_features_are_positive(self):
        from src.benchmark.devices import load_devices

        spec = load_devices(BENCHMARK / "devices.json")[0]
        features = device_features(spec)
        self.assertGreater(features["mean_1q_error"], 0)
        self.assertGreater(features["mean_2q_error"], features["mean_1q_error"])
        self.assertLess(features["log10_mean_t1"], 0)  # coherence times are sub-second
        self.assertGreater(features["mean_coupling_degree"], 0)

    def test_baseline_score_is_a_probability(self):
        row = self.table.iloc[0]
        from src.benchmark.devices import load_devices

        spec = {s.name: s for s in load_devices(BENCHMARK / "devices.json")}[row.backend_name]
        static = row[["single_qubit_gates", "two_qubit_gates", "num_qubits"]]
        score = calibration_baseline_score(static, spec)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        self.assertAlmostEqual(score, float(row.calibration_baseline_score), places=12)


if __name__ == "__main__":
    unittest.main()
