"""CLI: Model A with and without readout error, under the benchmark protocol.

Model A used to multiply only the gate success probabilities. The noise simulation that
produces the labels measures every logical qubit, so readout error reaches the label;
``gate_readout_success`` adds prod(1 - readout_error) over the measured qubits.

Both scores need no training, so Tests A, A4 and B score the same formula on different
candidate sets (all 28 devices, four synthetic devices, the four fake backends). The
comparison is paired per circuit with a bootstrap over circuits.

It also pairs Model A with readout against Model C (forest, scores averaged over seeds),
because Model C was so far only compared with the gate-only Model A.

A second, independent check uses the M3 pipeline: data/results/ground_truth.csv (the
circuits of data/circuits on the four fake backends, Aer ``from_backend`` noise) against
data/processed/model_a_scores.csv (run ``python -m src.models.model_a`` first).

python -m scripts.run_readout_ablation          # writes data/benchmark/model_a_readout*.csv
                                                #    and data/results/model_a_readout_m3.csv
python -m scripts.run_readout_ablation --seeds 0   # skip the Model C comparison
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.run_benchmark_eval import evaluate_subset, four_device_table
from scripts.run_model_c import FEATURE_SETS, PER_CIRCUIT, circuit_metrics, forest_scores, load
from src.ranking.evaluate import evaluate_predictions
from src.ranking.metrics import paired_bootstrap_ci

SCORES = {
    "model_a_gate_success": "log_success_probability",
    "model_a_gate_readout": "log_success_with_readout",
    "readout_only": "log_readout_success",
}
METRICS = ["spearman_rho", "kendall_tau", "top1_accuracy", "top1_accuracy_tie_tolerant", "mrr", "ndcg_at_2"]


def tests(table: pd.DataFrame, real_devices: set) -> dict:
    is_real = table["backend_name"].isin(real_devices)
    return {
        "A_unseen_circuits": table.reset_index(drop=True),
        "A4_four_candidates": four_device_table(table).reset_index(drop=True),
        "B_unseen_devices": table[is_real].reset_index(drop=True),
    }


def forest_metrics(forest_inputs, frame, label, ground_truth, seeds) -> pd.DataFrame:
    """Per-circuit metrics of Model C on the candidates of ``frame``, averaged over seeds."""
    full, _, fold_of, real_devices = forest_inputs
    kind = "B" if label.startswith("B") else "A"
    keys = pd.MultiIndex.from_frame(full[["circuit_id", "backend_name"]])
    wanted = pd.MultiIndex.from_frame(frame[["circuit_id", "backend_name"]])
    if kind == "B":
        keys = keys[full["backend_name"].isin(real_devices).to_numpy()]
    position = pd.Series(range(len(keys)), index=keys).loc[wanted].to_numpy()
    runs = []
    for seed in range(seeds):
        scores = forest_scores(full, FEATURE_SETS["forest_full"], fold_of, real_devices, seed, kind)
        runs.append(circuit_metrics(ground_truth, frame, scores[position]))
    return sum(runs) / len(runs)


def m3_check(ground_truth_path: Path, scores_path: Path, output: Path) -> pd.DataFrame | None:
    """Model A gate-only vs gate + readout on the M3 ground truth (fake backends)."""
    if not ground_truth_path.exists() or not scores_path.exists():
        print(f"skip M3 check: {ground_truth_path} or {scores_path} missing")
        return None
    ground_truth = pd.read_csv(ground_truth_path)
    scores = pd.read_csv(scores_path)
    if "total_success_probability" not in scores:
        print(f"skip M3 check: {scores_path} has no readout columns, run src.models.model_a")
        return None
    scores = scores[scores.circuit_id.isin(ground_truth.circuit_id)]
    details = {}
    for name, column in (("model_a_gate_success", "success_probability"),
                         ("model_a_gate_readout", "total_success_probability")):
        predictions = scores[["circuit_id", "backend_name"]].copy()
        predictions["predicted_rank"] = (scores.groupby("circuit_id")[column]
                                         .rank(method="first", ascending=False).astype(int))
        details[name], _ = evaluate_predictions(ground_truth, predictions, n_resamples=1)
        details[name] = details[name].set_index("circuit_id")
    mine, theirs = details["model_a_gate_readout"], details["model_a_gate_success"]
    family = mine.index.to_series().str.split("_").str[0].str.upper()
    rows = []
    for metric in PER_CIRCUIT:
        low, high = paired_bootstrap_ci(mine[metric].tolist(), theirs.loc[mine.index, metric].tolist(),
                                        n_resamples=2000)
        rows.append({"circuit_type": "all", "metric": metric, "num_circuits": len(mine),
                     "gate_only": float(theirs[metric].mean()), "with_readout": float(mine[metric].mean()),
                     "mean_diff": float((mine[metric] - theirs[metric]).mean()),
                     "ci_low": low, "ci_high": high, "ci_excludes_zero": bool(low > 0 or high < 0)})
        for kind, index in mine.groupby(family).groups.items():
            rows.append({"circuit_type": kind, "metric": metric, "num_circuits": len(index),
                         "gate_only": float(theirs.loc[index, metric].mean()),
                         "with_readout": float(mine.loc[index, metric].mean()),
                         "mean_diff": float((mine.loc[index, metric] - theirs.loc[index, metric]).mean()),
                         "ci_low": float("nan"), "ci_high": float("nan"), "ci_excludes_zero": False})
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-dir", default="data/benchmark")
    parser.add_argument("--results-dir", default="data/results")
    parser.add_argument("--scores", default="data/processed/model_a_scores.csv")
    parser.add_argument("--seeds", type=int, default=5, help="forest seeds for the Model C comparison")
    args = parser.parse_args(argv)
    root = Path(args.benchmark_dir)
    table = pd.read_csv(root / "features.csv")
    missing = [c for c in SCORES.values() if c not in table]
    if missing:
        raise SystemExit(f"{root / 'features.csv'} lacks {missing}: rebuild it with "
                         "src.benchmark.features.write_feature_table")
    ground_truth = pd.read_csv(root / "ground_truth.csv")
    real_devices = set(json.loads((root / "splits.json").read_text(encoding="utf-8"))["test_devices"])

    rows, paired = [], []
    forest_inputs = load(root) if args.seeds > 0 else None
    for label, frame in tests(table, real_devices).items():
        per_circuit = {}
        for name, column in SCORES.items():
            scores = frame[column].to_numpy(dtype=float)
            row = evaluate_subset(ground_truth, frame, scores, name, label)
            rows.append(row)
            metrics = circuit_metrics(ground_truth, frame, scores)
            metrics = metrics.join(frame.groupby("circuit_id")["circuit_type"].first())
            per_circuit[name] = metrics
        if forest_inputs is not None:
            per_circuit["model_c_forest"] = forest_metrics(forest_inputs, frame, label, ground_truth, args.seeds)
        mine, theirs = per_circuit["model_a_gate_readout"], per_circuit["model_a_gate_success"]
        if "model_c_forest" in per_circuit:
            forest = per_circuit["model_c_forest"]
            for metric in PER_CIRCUIT:
                low, high = paired_bootstrap_ci(mine[metric].tolist(), forest.loc[mine.index, metric].tolist(),
                                                n_resamples=2000)
                paired.append({"test": label, "metric": metric, "circuit_type": "all",
                               "versus": "model_c_forest", "with_readout": float(mine[metric].mean()),
                               "gate_only": float("nan"), "other": float(forest[metric].mean()),
                               "mean_diff": float((mine[metric] - forest.loc[mine.index, metric]).mean()),
                               "ci_low": low, "ci_high": high, "ci_excludes_zero": bool(low > 0 or high < 0)})
        for metric in PER_CIRCUIT:
            low, high = paired_bootstrap_ci(mine[metric].tolist(), theirs.loc[mine.index, metric].tolist(),
                                            n_resamples=2000)
            paired.append({"test": label, "metric": metric, "circuit_type": "all",
                           "versus": "model_a_gate_success", "other": float(theirs[metric].mean()),
                           "with_readout": float(mine[metric].mean()),
                           "gate_only": float(theirs[metric].mean()),
                           "mean_diff": float((mine[metric] - theirs.loc[mine.index, metric]).mean()),
                           "ci_low": low, "ci_high": high, "ci_excludes_zero": bool(low > 0 or high < 0)})
            for kind, part in mine.groupby("circuit_type"):
                other = theirs.loc[part.index, metric]
                paired.append({"test": label, "metric": metric, "circuit_type": kind,
                               "versus": "model_a_gate_success", "other": float(other.mean()),
                               "with_readout": float(part[metric].mean()), "gate_only": float(other.mean()),
                               "mean_diff": float((part[metric] - other).mean()),
                               "ci_low": float("nan"), "ci_high": float("nan"), "ci_excludes_zero": False})

    results = pd.DataFrame(rows)
    results.to_csv(root / "model_a_readout.csv", index=False)
    pd.DataFrame(paired).to_csv(root / "model_a_readout_paired.csv", index=False)
    print(results[["test", "model"] + METRICS].round(3).to_string(index=False))
    print()
    columns = ["test", "versus", "metric", "with_readout", "other", "mean_diff", "ci_low", "ci_high",
               "ci_excludes_zero"]
    print(pd.DataFrame(paired).query("circuit_type == 'all'")[columns].round(3).to_string(index=False))
    m3 = m3_check(Path(args.results_dir) / "ground_truth.csv", Path(args.scores),
                  Path(args.results_dir) / "model_a_readout_m3.csv")
    if m3 is not None:
        print("\nM3 ground truth (fake backends):")
        print(m3.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
