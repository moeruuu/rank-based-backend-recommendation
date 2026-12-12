"""CLI: score every model on the benchmark dataset under one protocol.

Two tests, following docs/benchmark-protocol.md:

* Test A - unseen circuits: 5-fold cross-validation grouped by circuit.
* Test B - unseen devices: train on synthetic devices only, test on the four real
  fake backends.

Per-family averages are printed as well, because QFT at 3-5 qubits cannot separate
good devices from each other (see docs/benchmark-dataset.md section 7).

python -m scripts.run_benchmark_eval [--benchmark-dir data/benchmark] [--output ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.features import FEATURE_COLUMNS, build_feature_table
from src.benchmark.ranker import PairwiseLogisticRanker, fit_out_of_fold, predictions_frame
from src.ranking.evaluate import SCORE_METRICS, evaluate_predictions

BASELINES = {
    "baseline_calibration": lambda table: table["calibration_baseline_score"].to_numpy(dtype=float),
    "model_a_gate_success": lambda table: table["log_success_probability"].to_numpy(dtype=float),
    "model_b_layer_quality": lambda table: -table["mean_layer_error"].to_numpy(dtype=float),
}


def family_of(circuit_id: str) -> str:
    return circuit_id.split("_")[0]


def restrict_ground_truth(ground_truth: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Keep the labels of the candidates in ``table`` and renumber their ranks 1..N.

    Needed for Test B and the per-family breakdown, where a circuit is scored
    against fewer candidates than the full device zoo.
    """
    keys = pd.MultiIndex.from_arrays([table["circuit_id"].to_numpy(),
                                      table["backend_name"].to_numpy()])
    subset = ground_truth.set_index(["circuit_id", "backend_name"]).loc[keys].reset_index()
    subset = subset.sort_values(["circuit_id", "ground_truth_rank"]).reset_index(drop=True)
    subset["ground_truth_rank"] = subset.groupby("circuit_id").cumcount() + 1
    return subset


def evaluate_subset(ground_truth: pd.DataFrame, table: pd.DataFrame,
                    scores: np.ndarray, name: str, subset: str) -> dict:
    predictions = predictions_frame(table, scores)
    labels = restrict_ground_truth(ground_truth, table)
    detail, summary = evaluate_predictions(labels, predictions, n_resamples=400)
    row = {"model": name, "test": subset, "num_circuits": int(summary.iloc[0]["num_circuits"]),
           "num_ambiguous": int(summary.iloc[0]["num_ambiguous_circuits"])}
    row.update({metric: float(summary.iloc[0][metric]) for metric in SCORE_METRICS})
    row["spearman_ci"] = (f"[{summary.iloc[0].spearman_rho_ci_low:.3f}, "
                          f"{summary.iloc[0].spearman_rho_ci_high:.3f}]")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate physics and learned rankers")
    parser.add_argument("--benchmark-dir", default="data/benchmark")
    parser.add_argument("--output", default=None,
                        help="CSV path (default: <benchmark-dir>/eval_results.csv)")
    parser.add_argument("--l2", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=600)
    args = parser.parse_args(argv)

    root = Path(args.benchmark_dir)
    table = build_feature_table(root)
    ground_truth = pd.read_csv(root / "ground_truth.csv")
    manifest = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    fold_of = manifest["circuit_folds"]
    fold_of = {str(key): int(value) for key, value in fold_of.items()}
    real_devices = set(manifest["test_devices"])
    table["family"] = table["circuit_id"].map(family_of)

    def factory():
        return PairwiseLogisticRanker(l2=args.l2, epochs=args.epochs)

    # Test A: unseen circuits, all devices.
    scores_a = dict(BASELINES)
    scores_a = {name: getter(table) for name, getter in scores_a.items()}
    scores_a["pairwise_logistic"] = fit_out_of_fold(table, list(FEATURE_COLUMNS), fold_of,
                                                    model_factory=factory)

    # Test B: unseen devices - train on synthetic only, predict the four real backends.
    is_real = table["backend_name"].isin(real_devices).to_numpy()
    synthetic = table[~is_real].reset_index(drop=True)
    held_out = table[is_real].reset_index(drop=True)
    scores_b = {name: getter(held_out) for name, getter in BASELINES.items()}
    model = factory().fit(synthetic[list(FEATURE_COLUMNS)].to_numpy(dtype=float),
                          synthetic["circuit_id"].to_numpy(),
                          synthetic["mean_fidelity"].to_numpy(dtype=float))
    scores_b["pairwise_logistic"] = model.predict(held_out[list(FEATURE_COLUMNS)].to_numpy(dtype=float))

    rows = []
    for name in scores_a:
        rows.append(evaluate_subset(ground_truth, table, scores_a[name], name, "A_unseen_circuits"))
    for name in scores_b:
        rows.append(evaluate_subset(ground_truth, held_out, scores_b[name], name, "B_unseen_devices"))

    # Per-family breakdown, Test A only: the average hides that QFT is not identifiable.
    for family in sorted(table["family"].unique()):
        mask = (table["family"] == family).to_numpy()
        subset_table = table[mask].reset_index(drop=True)
        for name in scores_a:
            rows.append(evaluate_subset(ground_truth, subset_table, scores_a[name][mask], name,
                                        f"A_{family}"))

    results = pd.DataFrame(rows)
    output = Path(args.output) if args.output else root / "eval_results.csv"
    results.to_csv(output, index=False)

    display = results[["model", "test", "num_circuits", "spearman_rho", "spearman_ci",
                       "top1_accuracy_tie_tolerant", "ndcg_at_2"]]
    print(display.round(3).to_string(index=False))
    print(f"\ntrained pairwise pairs (Test B): {model.n_pairs}")
    print(f"results written to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
