"""CLI: score every model on the benchmark dataset under one protocol.

Tests, following docs/benchmark-protocol.md:

* Test A  - unseen circuits, cross-validation grouped by circuit, 28 candidates.
* Test A4 - the same, but each circuit is ranked against four synthetic devices,
  which is the candidate count of Test B. It separates "transfer to real devices
  failed" from "four candidates cannot be ordered reliably".
* Test B  - unseen devices: train on synthetic only, test on the four fake backends.

Extra modes:
  --ablation          drop feature groups and add the t1/t2 metadata back
  --learning-curve    how the rankers behave with 50, 100, 300, ... training pairs

python -m scripts.run_benchmark_eval --ablation --learning-curve 50,100,300,672
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.features import (BASELINE_FEATURES, CIRCUIT_FEATURES, DEVICE_FEATURES,
                                    FEATURE_COLUMNS, METADATA_COLUMNS, PHYSICS_FEATURES,
                                    build_feature_table)
from src.benchmark.ranker import (ListwiseSoftmaxRanker, PairwiseLogisticRanker,
                                  fit_out_of_fold, predictions_frame)
from src.models.model_c import RandomForestRanker
from src.benchmark.sequence import (AttentionPoolRanker, align_sequences, build_sequences,
                                    fit_sequences_out_of_fold)
from src.benchmark import torch_sequence
from src.ranking.evaluate import SCORE_METRICS, evaluate_predictions

BASELINES = {
    "baseline_calibration": lambda table: table["calibration_baseline_score"].to_numpy(dtype=float),
    "model_a_gate_success": lambda table: table["log_success_probability"].to_numpy(dtype=float),
    "model_a_gate_readout": lambda table: table["log_success_with_readout"].to_numpy(dtype=float),
    "model_b_layer_quality": lambda table: -table["mean_layer_error"].to_numpy(dtype=float),
}

FEATURE_SETS = {
    "full": tuple(FEATURE_COLUMNS),
    "with_t1_t2": tuple(FEATURE_COLUMNS) + tuple(METADATA_COLUMNS),
    "with_interactions": tuple(FEATURE_COLUMNS) + (
        "gates_x_1q", "twoq_x_2q", "depth_x_2q", "qubits_x_readout",
        "log_2q_over_1q", "layers_per_gate"),
    "circuit_only": CIRCUIT_FEATURES,
    "device_only": DEVICE_FEATURES,
    "physics_only": PHYSICS_FEATURES + BASELINE_FEATURES,
    "no_physics": CIRCUIT_FEATURES + DEVICE_FEATURES + BASELINE_FEATURES,
}

INTERACTION_COLUMNS = ("gates_x_1q", "twoq_x_2q", "depth_x_2q", "qubits_x_readout",
                       "log_2q_over_1q", "layers_per_gate")

FUSION_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)

# Label each model is trained on: the pairwise model compares fidelities directly,
# the listwise one needs the tie-aware relevance so tied devices share the mass.
LEARNED_MODELS = {
    "pairwise_logistic": ("mean_fidelity", "pairwise"),
    "listwise_softmax": ("ground_truth_relevance", "listwise"),
    "random_forest": ("mean_fidelity", "forest"),
}


def family_of(circuit_id: str) -> str:
    return circuit_id.split("_")[0]


def add_interactions(table: pd.DataFrame) -> pd.DataFrame:
    """Circuit x device cross terms.

    The aggregate features are additive by nature: a model can learn "more gates is
    worse" and "higher error is worse" but not "this circuit punishes two-qubit error
    more than that one", which is exactly the effect a ranking has to capture.
    """
    table = table.copy()
    table["gates_x_1q"] = table["gate_count"] * table["mean_1q_error"]
    table["twoq_x_2q"] = table["transpiled_two_qubit_gates"] * table["mean_2q_error"]
    table["depth_x_2q"] = table["depth"] * table["max_2q_error"]
    table["qubits_x_readout"] = table["num_qubits"] * table["mean_readout_error"]
    table["log_2q_over_1q"] = np.log(table["mean_2q_error"] / table["mean_1q_error"])
    table["layers_per_gate"] = table["num_layers"] / table["gate_count"]
    return table


def zscore_within(scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Standardise a score inside each circuit, so two models can be blended."""
    result = np.zeros(len(scores), dtype=float)
    for group in np.unique(groups):
        mask = groups == group
        block = np.asarray(scores, dtype=float)[mask]
        spread = block.std()
        result[mask] = (block - block.mean()) / (spread if spread > 0 else 1.0)
    return result


def fuse(learned: np.ndarray, physics: np.ndarray, groups: np.ndarray,
         alpha: float) -> np.ndarray:
    """``alpha`` of the learned ranker plus the rest of the physics prior."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must live in [0, 1]")
    return alpha * zscore_within(learned, groups) + (1.0 - alpha) * zscore_within(physics, groups)


def restrict_ground_truth(ground_truth: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Keep the labels of the candidates in ``table`` and renumber their ranks 1..N.

    Needed wherever a circuit is scored against fewer candidates than the full zoo.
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


def four_device_table(table: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """One circuit -> four synthetic devices, the candidate count Test B faces."""
    rng = random.Random(seed)
    blocks = []
    for _, group in table.groupby("circuit_id", sort=True):
        pool = sorted(group[group.device_kind == "synthetic"].backend_name)
        if len(pool) < 4:
            raise ValueError(f"Not enough synthetic devices for {group.circuit_id.iloc[0]}")
        keep = set(rng.sample(pool, 4))
        blocks.append(group[group.backend_name.isin(keep)])
    return pd.concat(blocks)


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
                        help="Compare feature sets, including adding the t1/t2 metadata back")
    parser.add_argument("--learning-curve", default=None,
                        help="Comma separated training-pair budgets, e.g. 50,100,300,672")
    parser.add_argument("--sequence-epochs", type=int, default=300,
                        help="Epochs for the numpy attention-pooling ranker")
    parser.add_argument("--torch-epochs", type=int, default=60,
                        help="Epochs per fold for the torch LSTM/Transformer")
    parser.add_argument("--no-torch", action="store_true",
                        help="Skip the torch sequence models even if torch is installed")
    parser.add_argument("--fusion", action="store_true",
                        help="Blend the learned ranker with Model A and sweep the weight")
    args = parser.parse_args(argv)

    root = Path(args.benchmark_dir)
    table = add_interactions(build_feature_table(root).reset_index(drop=True))
    ground_truth = pd.read_csv(root / "ground_truth.csv")
    manifest = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    fold_of = {str(key): int(value) for key, value in manifest["circuit_folds"].items()}
    real_devices = set(manifest["test_devices"])
    table["family"] = table["circuit_id"].map(family_of)

    def factory(kind: str):
        if kind == "forest":
            return lambda: RandomForestRanker(random_state=0)
        if kind == "pairwise":
            return lambda: PairwiseLogisticRanker(l2=args.l2, epochs=args.epochs)
        return lambda: ListwiseSoftmaxRanker(l2=args.l2, epochs=args.epochs)

    features = list(FEATURE_COLUMNS)

    # Test A: unseen circuits, all 28 devices.
    scores_a = {name: getter(table) for name, getter in BASELINES.items()}
    for name, (label_column, kind) in LEARNED_MODELS.items():
        scores_a[name] = fit_out_of_fold(table, features, fold_of, label_column=label_column,
                                         model_factory=factory(kind))

    # Layer-token models: does the shape of the sequence add anything to the aggregates?
    sequences_raw, sequence_labels = build_sequences(root)
    sequences = align_sequences(sequences_raw, sequence_labels, table)
    scores_a["attention_pool_numpy"] = fit_sequences_out_of_fold(
        sequences, table, fold_of,
        model_factory=lambda: AttentionPoolRanker(l2=args.l2, epochs=args.sequence_epochs))
    if torch_sequence.torch_available() and not args.no_torch:
        for kind in ("lstm", "transformer"):
            scores_a[f"{kind}_sequence"] = torch_sequence.fit_out_of_fold(
                kind, sequences, table, fold_of, epochs=args.torch_epochs, seed=0)
    else:
        print("! torch sequence models skipped (torch not installed or --no-torch)")

    # Test A4: same circuits, four synthetic devices - isolates the candidate count.
    subset = four_device_table(table)
    positions = subset.index.to_numpy()
    scores_a4 = {name: values[positions] for name, values in scores_a.items()}

    # Test B: unseen devices - train on synthetic only, predict the four real backends.
    is_real = table["backend_name"].isin(real_devices).to_numpy()
    synthetic = table[~is_real].reset_index(drop=True)
    held_out = table[is_real].reset_index(drop=True)
    scores_b = {name: getter(held_out) for name, getter in BASELINES.items()}
    trained_pairs = {}
    for name, (label_column, kind) in LEARNED_MODELS.items():
        model = factory(kind)().fit(synthetic[features].to_numpy(dtype=float),
                                    synthetic["circuit_id"].to_numpy(),
                                    synthetic[label_column].to_numpy(dtype=float))
        scores_b[name] = model.predict(held_out[features].to_numpy(dtype=float))
        trained_pairs[name] = getattr(model, "n_pairs", getattr(model, "n_groups", 0))

    rows = []
    for name in scores_a:
        rows.append(evaluate_subset(ground_truth, table, scores_a[name], name, "A_unseen_circuits"))
    for name in scores_a4:
        rows.append(evaluate_subset(ground_truth, subset.reset_index(drop=True),
                                    scores_a4[name], name, "A4_four_candidates"))
    for name in scores_b:
        rows.append(evaluate_subset(ground_truth, held_out, scores_b[name], name, "B_unseen_devices"))
    test_b = held_out[["circuit_id", "backend_name"]].copy()
    for name, values in scores_b.items():
        test_b[name] = values
    test_b.to_csv(root / "test_b_scores.csv", index=False)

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
    print(f"\ntraining size (Test B): {trained_pairs}")
    print(f"results written to {output}")

    if args.ablation:
        ablation = run_ablation(table, ground_truth, fold_of, factory("pairwise"))
        ablation.to_csv(root / "ablation.csv", index=False)
        print("\n=== ablation (Test A, unseen circuits) ===")
        print(ablation.round(3).to_string(index=False))
        print(f"written to {root / 'ablation.csv'}")

    if args.learning_curve:
        sizes = [int(value) for value in args.learning_curve.split(",") if value.strip()]
        curve = run_learning_curve(table, ground_truth, fold_of, factory("pairwise"), sizes)
        curve.to_csv(root / "learning_curve.csv", index=False)
        print("\n=== learning curve (Test A, unseen circuits) ===")
        print(curve.round(3).to_string(index=False))
        print(f"written to {root / 'learning_curve.csv'}")

    if args.fusion:
        groups = table["circuit_id"].to_numpy()
        fused_rows = []
        for alpha in FUSION_ALPHAS:
            blended = fuse(scores_a["listwise_softmax"], scores_a["model_a_gate_success"],
                           groups, alpha)
            row = evaluate_subset(ground_truth, table, blended, f"fusion_alpha_{alpha}",
                                  "A_unseen_circuits")
            row["alpha"] = alpha
            fused_rows.append(row)
        fusion_frame = pd.DataFrame(fused_rows)[["alpha", "model", "num_circuits",
                                                 "spearman_rho", "spearman_ci",
                                                 "top1_accuracy_tie_tolerant", "ndcg_at_2"]]
        fusion_frame.to_csv(root / "fusion.csv", index=False)
        print("\n=== fusion: listwise softmax + Model A (Test A) ===")
        print(fusion_frame.round(3).to_string(index=False))
        print(f"written to {root / 'fusion.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
