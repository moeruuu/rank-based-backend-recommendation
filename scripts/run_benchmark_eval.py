"""CLI: score every model on the benchmark dataset under one protocol.

Two tests, following docs/benchmark-protocol.md:

* Test A - unseen circuits: cross-validation grouped by circuit.
* Test B - unseen devices: train on synthetic devices only, test on the four real
  fake backends.

Per-family averages are printed too, because QFT at 3-5 qubits cannot separate
good devices from each other (see docs/benchmark-dataset.md section 7).

Extra modes:
  --ablation          drop feature groups / the t1-t2 metadata and compare
  --learning-curve    how the ranker behaves with 50, 100, 300, ... training pairs

python -m scripts.run_benchmark_eval --ablation --learning-curve 50,100,300,672
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.features import (BASELINE_FEATURES, CIRCUIT_FEATURES, DEVICE_FEATURES,
                                    FEATURE_COLUMNS, PHYSICS_FEATURES, build_feature_table)
from src.benchmark.ranker import PairwiseLogisticRanker, fit_out_of_fold, predictions_frame
from src.ranking.evaluate import SCORE_METRICS, evaluate_predictions

BASELINES = {
    "baseline_calibration": lambda table: table["calibration_baseline_score"].to_numpy(dtype=float),
    "model_a_gate_success": lambda table: table["log_success_probability"].to_numpy(dtype=float),
    "model_b_layer_quality": lambda table: -table["mean_layer_error"].to_numpy(dtype=float),
}

METADATA_COLUMNS = ("log10_mean_t1", "log10_mean_t2")

FEATURE_SETS = {
    "full": tuple(FEATURE_COLUMNS),
    "no_t1_t2": tuple(column for column in FEATURE_COLUMNS if column not in METADATA_COLUMNS),
    "circuit_only": CIRCUIT_FEATURES,
    "device_only": DEVICE_FEATURES,
    "physics_only": PHYSICS_FEATURES + BASELINE_FEATURES,
    "no_physics": CIRCUIT_FEATURES + DEVICE_FEATURES + BASELINE_FEATURES,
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
                    scores: np.ndarray, name: str, test: str) -> dict:
    predictions = predictions_frame(table, scores)
    labels = restrict_ground_truth(ground_truth, table)
    _, summary = evaluate_predictions(labels, predictions, n_resamples=400)
    row = {"model": name, "test": test, "num_circuits": int(summary.iloc[0]["num_circuits"]),
           "num_ambiguous": int(summary.iloc[0]["num_ambiguous_circuits"])}
    row.update({metric: float(summary.iloc[0][metric]) for metric in SCORE_METRICS})
    row["spearman_ci"] = (f"[{summary.iloc[0].spearman_rho_ci_low:.3f}, "
                          f"{summary.iloc[0].spearman_rho_ci_high:.3f}]")
    return row


def run_ablation(table, ground_truth, fold_of, factory) -> pd.DataFrame:
    rows = []
    for name, columns in FEATURE_SETS.items():
        scores = fit_out_of_fold(table, list(columns), fold_of, model_factory=factory)
        row = evaluate_subset(ground_truth, table, scores, "pairwise_logistic", "A_unseen_circuits")
        row["feature_set"] = name
        row["num_features"] = len(columns)
        rows.append(row)
    return pd.DataFrame(rows)[["feature_set", "num_features", "num_circuits", "spearman_rho",
                               "spearman_ci", "top1_accuracy_tie_tolerant", "ndcg_at_2"]]


def run_learning_curve(table, ground_truth, fold_of, factory, sizes) -> pd.DataFrame:
    pairs_per_circuit = len(table) / table["circuit_id"].nunique()
    rows = []
    for size in sizes:
        circuits = max(2, min(table["circuit_id"].nunique(), round(size / pairs_per_circuit)))
        scores = fit_out_of_fold(table, list(FEATURE_COLUMNS), fold_of, model_factory=factory,
                                 max_train_circuits=circuits, seed=0)
        row = evaluate_subset(ground_truth, table, scores, "pairwise_logistic", "A_unseen_circuits")
        row["train_pairs_target"] = size
        row["train_circuits"] = circuits
        row["train_pairs_actual"] = circuits * round(pairs_per_circuit)
        rows.append(row)
    return pd.DataFrame(rows)[["train_pairs_target", "train_pairs_actual", "train_circuits",
                               "num_circuits", "spearman_rho", "spearman_ci",
                               "top1_accuracy_tie_tolerant", "ndcg_at_2"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate physics and learned rankers")
    parser.add_argument("--benchmark-dir", default="data/benchmark")
    parser.add_argument("--output", default=None,
                        help="CSV path (default: <benchmark-dir>/eval_results.csv)")
    parser.add_argument("--l2", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--ablation", action="store_true",
                        help="Compare feature sets, including dropping the t1/t2 metadata")
    parser.add_argument("--learning-curve", default=None,
                        help="Comma separated training-pair budgets, e.g. 50,100,300,672")
    args = parser.parse_args(argv)

    root = Path(args.benchmark_dir)
    table = build_feature_table(root)
    ground_truth = pd.read_csv(root / "ground_truth.csv")
    manifest = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    fold_of = {str(key): int(value) for key, value in manifest["circuit_folds"].items()}
    real_devices = set(manifest["test_devices"])
    table["family"] = table["circuit_id"].map(family_of)

    def factory():
        return PairwiseLogisticRanker(l2=args.l2, epochs=args.epochs)

    # Test A: unseen circuits, all devices.
    scores_a = {name: getter(table) for name, getter in BASELINES.items()}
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

    if args.ablation:
        ablation = run_ablation(table, ground_truth, fold_of, factory)
        ablation.to_csv(root / "ablation.csv", index=False)
        print("\n=== ablation (Test A, unseen circuits) ===")
        print(ablation.round(3).to_string(index=False))
        print(f"written to {root / 'ablation.csv'}")

    if args.learning_curve:
        sizes = [int(value) for value in args.learning_curve.split(",") if value.strip()]
        curve = run_learning_curve(table, ground_truth, fold_of, factory, sizes)
        curve.to_csv(root / "learning_curve.csv", index=False)
        print("\n=== learning curve (Test A, unseen circuits) ===")
        print(curve.round(3).to_string(index=False))
        print(f"written to {root / 'learning_curve.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
