import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.features import FEATURE_COLUMNS
from src.benchmark.ranker import fit_out_of_fold
from src.models.model_c import RandomForestRanker, from_target, to_target

FEATURES = Path("data/benchmark/features.csv")


class TargetTests(unittest.TestCase):
    def test_roundtrip_and_order(self):
        f = np.array([0.1, 0.5, 0.9, 0.999])
        self.assertTrue(np.allclose(from_target(to_target(f)), f, atol=1e-9))
        self.assertTrue(np.all(np.diff(to_target(f)) < 0))  # higher fidelity -> lower infidelity

    def test_out_of_range_fidelity_is_clipped(self):
        self.assertTrue(np.isfinite(to_target([-0.2, 1.3])).all())


class ForestTests(unittest.TestCase):
    def test_learns_a_monotone_signal_and_ranks_by_it(self):
        rng = np.random.default_rng(0)
        x = rng.random((200, 3))
        fidelity = 1.0 - 0.8 * x[:, 0]
        model = RandomForestRanker(0, n_estimators=50).fit(x, np.zeros(200), fidelity)
        score = model.predict(x)
        self.assertGreater(np.corrcoef(score, fidelity)[0, 1], 0.85)
        self.assertEqual(model.tree_predictions(x[:5]).shape, (50, 5))

    def test_deterministic_for_a_seed_and_handles_nan(self):
        x = np.random.default_rng(1).random((60, 4)); x[3, 2] = np.nan
        y = np.random.default_rng(2).random(60)
        a = RandomForestRanker(7, n_estimators=20).fit(x, np.zeros(60), y).predict(x)
        b = RandomForestRanker(7, n_estimators=20).fit(x, np.zeros(60), y).predict(x)
        self.assertTrue(np.array_equal(a, b))

    def test_predict_before_fit_fails(self):
        with self.assertRaises(RuntimeError):
            RandomForestRanker().predict(np.zeros((1, 2)))
        with self.assertRaises(ValueError):
            RandomForestRanker().fit(np.zeros((0, 2)), np.zeros(0), np.zeros(0))


@unittest.skipUnless(FEATURES.exists(), "benchmark feature table not present")
class BenchmarkTests(unittest.TestCase):
    def test_out_of_fold_ranking_beats_chance(self):
        import json
        from scripts.run_model_c import circuit_metrics, load
        table, ground_truth, fold_of, _ = load(Path("data/benchmark"))
        scores = fit_out_of_fold(table, list(FEATURE_COLUMNS), fold_of,
                                 model_factory=lambda: RandomForestRanker(0, n_estimators=60))
        self.assertFalse(np.isnan(scores).any())
        metrics = circuit_metrics(ground_truth, table, scores)
        self.assertGreater(metrics.spearman_rho.mean(), 0.6)


if __name__ == "__main__":
    unittest.main()
