import unittest

import pandas as pd

from scripts.compare_benchmarks import compare


def results(spearman, top1=0.5):
    return pd.DataFrame({
        "model": ["model_a", "listwise_softmax"],
        "test": ["B_unseen_devices", "B_unseen_devices"],
        "spearman_rho": spearman,
        "top1_accuracy_tie_tolerant": [top1, top1],
        "ndcg_at_2": [0.8, 0.9],
    })


class TestCompareBenchmarks(unittest.TestCase):
    def test_delta_is_candidate_minus_baseline(self):
        merged = compare(results([0.20, 0.30]), results([0.35, 0.31]))
        self.assertEqual(list(merged.model), ["listwise_softmax", "model_a"])
        deltas = dict(zip(merged.model, merged.spearman_rho_delta.round(6)))
        self.assertAlmostEqual(deltas["model_a"], 0.15)
        self.assertAlmostEqual(deltas["listwise_softmax"], 0.01)

    def test_mismatched_models_keep_only_shared_rows(self):
        left = results([0.2, 0.3])
        right = results([0.4, 0.3]).iloc[[0]]  # only model_a survives
        merged = compare(left, right)
        self.assertEqual(list(merged.model), ["model_a"])

    def test_empty_intersection_is_an_error(self):
        left = results([0.2, 0.3])
        right = results([0.2, 0.3]).assign(test="A_unseen_circuits")
        with self.assertRaises(ValueError):
            compare(left, right)

    def test_missing_column_is_an_error(self):
        from pathlib import Path
        import tempfile

        from scripts.compare_benchmarks import load_results

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "eval_results.csv").write_text("model,test\nx,y\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_results(directory)


if __name__ == "__main__":
    unittest.main()
