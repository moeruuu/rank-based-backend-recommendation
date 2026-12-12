import unittest
import numpy as np
import pandas as pd
from src.ranking.metrics import (spearman_rho, kendall_tau, mrr, ndcg_at_k,
                                 top_k_hit, precision_at_k, evaluate_ranking,
                                 bootstrap_ci, paired_bootstrap_ci)
from src.ranking.ground_truth import build_ground_truth, ambiguous_circuits
from src.ranking.evaluate import evaluate_predictions
from src.simulation.noise import distribution_fidelity, total_variation_distance, observed_probabilities
from src.ranking.baseline import save_baseline


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.actual = ["a", "b", "c", "d"]
        self.relevance = {"a": 1.0, "b": .8, "c": .5, "d": .1}

    def test_perfect(self):
        scores = evaluate_ranking(self.actual, self.actual, self.relevance)
        for key, val in scores.items():
            self.assertAlmostEqual(val, 1., msg=key)

    def test_reversed(self):
        other = list(reversed(self.actual))
        self.assertAlmostEqual(spearman_rho(self.actual, other), -1.)
        self.assertAlmostEqual(kendall_tau(self.actual, other), -1.)
        self.assertAlmostEqual(mrr(self.actual, other), .25)
        self.assertEqual(top_k_hit(self.actual, other, 1), 0.)
        self.assertEqual(top_k_hit(self.actual, other, 2), 0.)
        self.assertEqual(precision_at_k(self.actual, other, 2), 0.)
        self.assertLess(ndcg_at_k(other, self.relevance, 4), 1)

    def test_invalid_candidates(self):
        with self.assertRaises(ValueError):
            spearman_rho(["a", "b"], ["a", "c"])
        with self.assertRaises(ValueError):
            ndcg_at_k(["a"], {"a": -1}, 1)

    def test_truth_and_evaluation(self):
        source = pd.DataFrame([
            {"circuit_id": "GHZ_3", "backend_name": "b", "mean_fidelity": .9, "mean_tvd": .1, "runs": 3},
            {"circuit_id": "GHZ_3", "backend_name": "a", "mean_fidelity": .9, "mean_tvd": .1, "runs": 3},
        ])
        truth = build_ground_truth(source)
        self.assertEqual(truth.backend_name.tolist(), ["a", "b"])
        pred = pd.DataFrame({"circuit_id": ["GHZ_3", "GHZ_3"],
                             "backend_name": ["b", "a"], "predicted_rank": [1, 2]})
        detail, summary = evaluate_predictions(truth, pred)
        self.assertEqual(detail.iloc[0].top1_accuracy, 0)
        self.assertEqual(summary.iloc[0].num_circuits, 1)

    def test_distribution(self):
        p = np.array([.5, .5, 0, 0])
        self.assertAlmostEqual(distribution_fidelity(p, p), 1)
        self.assertAlmostEqual(total_variation_distance(p, p), 0)
        self.assertAlmostEqual(distribution_fidelity(p, np.array([0, 0, .5, .5])), 0)
        obs = observed_probabilities({"00": 1, "11": 3}, 2)
        np.testing.assert_allclose(obs, [.25, 0, 0, .75])

    def test_baseline_existing_data(self):
        output = save_baseline()
        self.assertEqual(len(output), 40)
        self.assertEqual(output.circuit_id.nunique(), 10)
        self.assertTrue(output.predicted_score.between(0, 1).all())


class TestTieAwareLabels(unittest.TestCase):
    def _summary(self, fidelities, std, runs):
        rows = []
        for name, fidelity in fidelities.items():
            rows.append({"circuit_id": "C1", "backend_name": name, "num_qubits": 5,
                         "mean_fidelity": fidelity, "std_fidelity": std, "mean_tvd": 1 - fidelity,
                         "runs": runs})
        return pd.DataFrame(rows)

    def test_close_gap_becomes_one_tie_group(self):
        # gap 1e-4 with runs=10, std=1e-3 -> se ~3.2e-4 per side, 2*se ~9e-4 > gap
        truth = build_ground_truth(self._summary({"device_a": .90000, "device_b": .89990,
                                                  "device_c": .80000}, std=1e-3, runs=10))
        groups = dict(zip(truth.backend_name, truth.tie_group))
        self.assertEqual(groups["device_a"], groups["device_b"])
        self.assertGreater(groups["device_c"], groups["device_a"])
        self.assertEqual(truth.ground_truth_rank.tolist(), [1, 2, 3])
        self.assertEqual(truth.ground_truth_relevance.tolist(), [1.0, 1.0, 0.5])
        self.assertEqual(ambiguous_circuits(truth).has_ambiguous_pairs.tolist(), [True])

    def test_wide_gap_stays_separately_ranked(self):
        truth = build_ground_truth(self._summary({"device_a": .90, "device_b": .80},
                                                 std=1e-4, runs=10))
        self.assertEqual(truth.tie_group.tolist(), [1, 2])
        self.assertTrue(truth.label_confident.all())
        self.assertEqual(truth.ground_truth_relevance.tolist(), [1.0, 0.5])

    def test_sigma_multiplier_controls_ties(self):
        summary = self._summary({"device_a": .9000, "device_b": .8990}, std=1e-3, runs=10)
        strict = build_ground_truth(summary, sigma_multiplier=0.5)
        loose = build_ground_truth(summary, sigma_multiplier=50.0)
        self.assertEqual(strict.tie_group.nunique(), 2)
        self.assertEqual(loose.tie_group.nunique(), 1)
        self.assertEqual(loose.ground_truth_relevance.tolist(), [1.0, 1.0])

    def test_missing_spread_is_not_guessed(self):
        single = pd.DataFrame([
            {"circuit_id": "C1", "backend_name": "a", "mean_fidelity": .9, "mean_tvd": .1, "runs": 1},
            {"circuit_id": "C1", "backend_name": "b", "mean_fidelity": .89, "mean_tvd": .11, "runs": 1},
        ])
        truth = build_ground_truth(single)
        self.assertEqual(truth.tie_group.tolist(), [1, 2])
        self.assertTrue((truth.fidelity_standard_error == 0).all())


class TestTieAwareMetrics(unittest.TestCase):
    def setUp(self):
        self.actual = ["a", "b", "c", "d"]
        self.relevance = {"a": 1.0, "b": .8, "c": .5, "d": .1}

    def test_swapping_tied_candidates_costs_nothing(self):
        # a and b are indistinguishable for the simulation: predicting b then a is fine.
        groups = {"a": 1, "b": 1, "c": 2, "d": 3}
        predicted = ["b", "a", "c", "d"]
        self.assertAlmostEqual(spearman_rho(self.actual, predicted, groups), 1.0)
        # tau-b is normalised by the pairs a tied label can never separate, so it does
        # not reach 1.0 - what matters is that the swap itself changes nothing.
        self.assertAlmostEqual(kendall_tau(self.actual, predicted, groups),
                               kendall_tau(self.actual, self.actual, groups))
        self.assertAlmostEqual(kendall_tau(self.actual, predicted, groups), 5 / np.sqrt(30))
        self.assertEqual(evaluate_ranking(self.actual, predicted, self.relevance, groups)["top1_accuracy_tie_tolerant"], 1.0)
        # The strict, tie-blind score still reports the disagreement.
        self.assertEqual(evaluate_ranking(self.actual, predicted, self.relevance, groups)["top1_accuracy"], 0.0)

    def test_reverse_of_a_real_order_is_still_penalised(self):
        groups = {"a": 1, "b": 1, "c": 2, "d": 3}
        predicted = ["d", "c", "a", "b"]
        self.assertAlmostEqual(spearman_rho(self.actual, predicted, groups), -1.0)
        self.assertAlmostEqual(kendall_tau(self.actual, predicted, groups), -5 / np.sqrt(30))

    def test_tau_b_shrinks_when_labels_are_tied(self):
        groups = {"a": 1, "b": 1, "c": 2, "d": 3}
        predicted = ["a", "b", "d", "c"]
        tied = kendall_tau(self.actual, predicted, groups)
        blind = kendall_tau(self.actual, predicted)
        self.assertLess(abs(tied), abs(blind))
        # 4 concordant, 1 discordant, 1 pair tied in the labels.
        self.assertAlmostEqual(tied, 3 / np.sqrt(30), places=6)

    def test_rank_relevance_ignores_fidelity_scale(self):
        # Two circuits with the same ranks but different absolute fidelity levels
        # must not produce near-identical NDCG values any more.
        shallow = {"a": 1.0, "b": .5, "c": .25, "d": .01}
        deep = {"a": .25, "b": .19, "c": .12, "d": .06}
        wrong = ["d", "c", "b", "a"]
        self.assertLess(ndcg_at_k(wrong, shallow, 2), 1.0)
        self.assertLess(ndcg_at_k(wrong, deep, 2), 1.0)

    def test_tie_group_validation(self):
        with self.assertRaises(ValueError):
            spearman_rho(self.actual, self.actual, {"a": 1})
        with self.assertRaises(ValueError):
            kendall_tau(self.actual, self.actual, {"a": 0, "b": 1, "c": 2, "d": 3})

    def test_bootstrap_interval(self):
        low, high = bootstrap_ci([1.0, 0.5, 0.0, 0.5], n_resamples=500, seed=3)
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)
        low, high = paired_bootstrap_ci([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], n_resamples=200)
        self.assertAlmostEqual(low, 1.0)
        self.assertAlmostEqual(high, 1.0)
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([1.0, 2.0], [1.0])


class TestEvaluationWithTies(unittest.TestCase):
    def _ground_truth(self):
        source = pd.DataFrame([
            {"circuit_id": "GHZ_3", "backend_name": "a", "mean_fidelity": .9000,
             "std_fidelity": 0.0, "mean_tvd": .10, "runs": 1},
            {"circuit_id": "GHZ_3", "backend_name": "b", "mean_fidelity": .8900,
             "std_fidelity": 0.0, "mean_tvd": .11, "runs": 1},
            {"circuit_id": "GHZ_3", "backend_name": "c", "mean_fidelity": .7000,
             "std_fidelity": 0.0, "mean_tvd": .30, "runs": 1},
        ])
        return build_ground_truth(source, sigma_multiplier=2.0)

    def test_summary_reports_ambiguity_and_intervals(self):
        truth = self._ground_truth()
        pred = pd.DataFrame({"circuit_id": ["GHZ_3"] * 3, "backend_name": ["c", "b", "a"],
                             "predicted_rank": [1, 2, 3]})
        detail, summary = evaluate_predictions(truth, pred, n_resamples=200)
        self.assertEqual(detail.iloc[0].num_backends, 3)
        self.assertFalse(detail.iloc[0].has_ambiguous_pairs)
        self.assertEqual(summary.iloc[0].num_ambiguous_circuits, 0)
        self.assertLessEqual(summary.iloc[0].spearman_rho_ci_low, summary.iloc[0].spearman_rho)
        self.assertGreaterEqual(summary.iloc[0].spearman_rho_ci_high, summary.iloc[0].spearman_rho)
        self.assertIn("top1_accuracy_tie_tolerant", summary.columns)

    def test_tied_best_counts_only_in_the_tolerant_score(self):
        source = pd.DataFrame([
            {"circuit_id": "C1", "backend_name": "a", "mean_fidelity": .90000,
             "std_fidelity": 1e-3, "mean_tvd": .10, "runs": 10},
            {"circuit_id": "C1", "backend_name": "b", "mean_fidelity": .89990,
             "std_fidelity": 1e-3, "mean_tvd": .11, "runs": 10},
        ])
        truth = build_ground_truth(source)
        pred = pd.DataFrame({"circuit_id": ["C1", "C1"], "backend_name": ["b", "a"],
                             "predicted_rank": [1, 2]})
        detail, _ = evaluate_predictions(truth, pred, n_resamples=50)
        self.assertEqual(detail.iloc[0].has_ambiguous_pairs, True)
        self.assertEqual(detail.iloc[0].top1_accuracy, 0.0)
        self.assertEqual(detail.iloc[0].top1_accuracy_tie_tolerant, 1.0)


if __name__ == '__main__':
    unittest.main()
