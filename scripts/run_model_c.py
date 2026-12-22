"""CLI: evaluate Model C (Random Forest) under the benchmark protocol, with several seeds.

Reuses the tables, folds and scoring of ``scripts.run_benchmark_eval`` so the numbers are
directly comparable with ``data/benchmark/eval_results.csv``.

    python -m scripts.run_model_c                 # 5 seeds, writes data/benchmark/model_c_*.csv

Outputs (all in the benchmark directory):
  model_c_results.csv      per-seed mean and sd for Test A / A4 / B, plus reference models
  model_c_paired.csv       paired bootstrap of Model C against Model A and the learned rankers
  model_c_importance.csv   impurity importance of the features (forest trained on all 42 circuits)
  model_c_learning.csv     Test A as a function of the number of training circuits
  model_c_sensitivity.csv  Test A/B for a few hyperparameter settings (a check, never used to tune)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_benchmark_eval import (BASELINES, add_interactions, evaluate_subset, family_of,
                                        four_device_table, restrict_ground_truth)
from src.benchmark.features import (BASELINE_FEATURES, CIRCUIT_FEATURES, DEVICE_FEATURES,
                                    FEATURE_COLUMNS, PHYSICS_FEATURES)
from src.benchmark.ranker import (ListwiseSoftmaxRanker, PairwiseLogisticRanker, fit_out_of_fold,
                                  predictions_frame)
from src.models.model_c import RandomForestRanker
from src.ranking.evaluate import evaluate_predictions
from src.ranking.metrics import paired_bootstrap_ci

FEATURE_SETS = {
    "forest_full": tuple(FEATURE_COLUMNS),
    "forest_no_physics": CIRCUIT_FEATURES + DEVICE_FEATURES + BASELINE_FEATURES,
}
PER_CIRCUIT = ("spearman_rho", "top1_accuracy_tie_tolerant", "ndcg_at_2")


def load(root: Path):
    table = pd.read_csv(root / "features.csv")
    table = add_interactions(table).reset_index(drop=True)
    ground_truth = pd.read_csv(root / "ground_truth.csv")
    manifest = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    fold_of = {str(k): int(v) for k, v in manifest["circuit_folds"].items()}
    table["family"] = table["circuit_id"].map(family_of)
    return table, ground_truth, fold_of, set(manifest["test_devices"])


def circuit_metrics(ground_truth, table, scores) -> pd.DataFrame:
    """Per-circuit metrics of one score vector (index = circuit_id)."""
    labels = restrict_ground_truth(ground_truth, table)
    details, _ = evaluate_predictions(labels, predictions_frame(table, scores), n_resamples=1)
    return details.set_index("circuit_id")[list(PER_CIRCUIT)]


def forest_scores(table, columns, fold_of, real_devices, seed, test, **params):
    """Scores of the forest for one test: ``A`` (unseen circuits, all devices) or ``B``."""
    features = list(columns)
    if test == "A":
        return fit_out_of_fold(table, features, fold_of, label_column="mean_fidelity",
                               model_factory=lambda: RandomForestRanker(seed, **params))
    is_real = table["backend_name"].isin(real_devices).to_numpy()
    train, held_out = table[~is_real], table[is_real]
    model = RandomForestRanker(seed, **params).fit(
        train[features].to_numpy(float), train["circuit_id"].to_numpy(),
        train["mean_fidelity"].to_numpy(float))
    return model.predict(held_out[features].to_numpy(float))


def physics_and_learned(table, fold_of, real_devices, l2=1e-2):
    """Reference scores (Model A, calibration baseline, pairwise, listwise) for Test A and B."""
    features = list(FEATURE_COLUMNS)
    is_real = table["backend_name"].isin(real_devices).to_numpy()
    out = {"A": {n: g(table) for n, g in BASELINES.items()}, "B": {}}
    out["A"]["pairwise_logistic"] = fit_out_of_fold(
        table, features, fold_of, label_column="mean_fidelity",
        model_factory=lambda: PairwiseLogisticRanker(l2=l2))
    out["A"]["listwise_softmax"] = fit_out_of_fold(
        table, features, fold_of, label_column="ground_truth_relevance",
        model_factory=lambda: ListwiseSoftmaxRanker(l2=l2))
    train, held = table[~is_real], table[is_real]
    out["B"] = {n: g(held) for n, g in BASELINES.items()}
    for name, label, cls in (("pairwise_logistic", "mean_fidelity", PairwiseLogisticRanker),
                             ("listwise_softmax", "ground_truth_relevance", ListwiseSoftmaxRanker)):
        model = cls(l2=l2).fit(train[features].to_numpy(float), train["circuit_id"].to_numpy(),
                               train[label].to_numpy(float))
        out["B"][name] = model.predict(held[features].to_numpy(float))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-dir", default="data/benchmark")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args(argv)
    root = Path(args.benchmark_dir)
    table, ground_truth, fold_of, real_devices = load(root)
    is_real = table["backend_name"].isin(real_devices).to_numpy()
    held_out = table[is_real].reset_index(drop=True)
    subset = four_device_table(table)
    positions = subset.index.to_numpy()
    subset = subset.reset_index(drop=True)
    references = physics_and_learned(table, fold_of, real_devices)
    seeds = list(range(args.seeds))

    # --- main comparison: per-seed rows for the forests, one row for each deterministic reference
    rows, per_circuit = [], {}
    tests = {"A_unseen_circuits": ("A", table, None), "A4_four_candidates": ("A", subset, positions),
             "B_unseen_devices": ("B", held_out, None)}
    for label, (kind, frame, pos) in tests.items():
        for name, scores in references[kind].items():
            values = scores if pos is None else scores[pos]
            row = evaluate_subset(ground_truth, frame, values, name, label)
            row.update(seed=-1, n_seeds=1)
            rows.append(row)
            per_circuit[(label, name)] = [circuit_metrics(ground_truth, frame, values)]
        for set_name, columns in FEATURE_SETS.items():
            runs = []
            for seed in seeds:
                scores = forest_scores(table, columns, fold_of, real_devices, seed, kind)
                values = scores if pos is None else scores[pos]
                row = evaluate_subset(ground_truth, frame, values, set_name, label)
                row.update(seed=seed)
                rows.append(row)
                runs.append(circuit_metrics(ground_truth, frame, values))
            per_circuit[(label, set_name)] = runs
    results = pd.DataFrame(rows)
    metric_cols = ["spearman_rho", "kendall_tau", "top1_accuracy", "top1_accuracy_tie_tolerant", "mrr", "ndcg_at_2"]
    summary = (results.groupby(["test", "model"], sort=False)[metric_cols].agg(["mean", "std"])
               .pipe(lambda d: d.set_axis(["_".join(c) for c in d.columns], axis=1)).reset_index())
    summary.insert(2, "n_seeds", results.groupby(["test", "model"], sort=False).size().to_numpy())
    summary.to_csv(root / "model_c_results.csv", index=False)

    # --- paired bootstrap over circuits (forest scores averaged over seeds first)
    def mean_over_runs(key):
        runs = per_circuit[key]
        return sum(runs) / len(runs)

    paired = []
    for label in tests:
        mine = mean_over_runs((label, "forest_full"))
        for other in ("model_a_gate_success", "baseline_calibration", "pairwise_logistic",
                      "listwise_softmax", "forest_no_physics"):
            theirs = mean_over_runs((label, other))
            for metric in PER_CIRCUIT:
                low, high = paired_bootstrap_ci(mine[metric].tolist(), theirs.loc[mine.index, metric].tolist(),
                                                n_resamples=2000)
                diff = float((mine[metric] - theirs.loc[mine.index, metric]).mean())
                paired.append({"test": label, "model": "forest_full", "versus": other, "metric": metric,
                               "mean_diff": diff, "ci_low": low, "ci_high": high,
                               "ci_excludes_zero": bool(low > 0 or high < 0)})
    pd.DataFrame(paired).to_csv(root / "model_c_paired.csv", index=False)

    # --- feature importance (all circuits, all devices)
    features = list(FEATURE_COLUMNS)
    forest = RandomForestRanker(0).fit(table[features].to_numpy(float), table["circuit_id"].to_numpy(),
                                       table["mean_fidelity"].to_numpy(float))
    importance = pd.DataFrame({"feature": features, "importance": forest.feature_importances_})
    group_of = {**{f: "circuit" for f in CIRCUIT_FEATURES}, **{f: "device" for f in DEVICE_FEATURES},
                **{f: "physics" for f in PHYSICS_FEATURES}, **{f: "baseline" for f in BASELINE_FEATURES}}
    importance["group"] = importance.feature.map(group_of)
    importance.sort_values("importance", ascending=False).to_csv(root / "model_c_importance.csv", index=False)

    # --- learning curve (number of training circuits), Test A
    curve = []
    for n in (5, 10, 20, 33):
        for seed in seeds[:3]:
            scores = fit_out_of_fold(table, features, fold_of, label_column="mean_fidelity",
                                     model_factory=lambda s=seed: RandomForestRanker(s),
                                     max_train_circuits=n, seed=seed)
            row = evaluate_subset(ground_truth, table, scores, "forest_full", "A_unseen_circuits")
            row.update(train_circuits=n, seed=seed)
            curve.append(row)
    (pd.DataFrame(curve).groupby("train_circuits")[metric_cols].mean().reset_index()
     .to_csv(root / "model_c_learning.csv", index=False))

    # --- hyperparameter sensitivity: a check that the fixed setting is not a lucky one
    sens = []
    for params in ({}, {"min_samples_leaf": 1}, {"min_samples_leaf": 5}, {"max_features": 1.0},
                   {"max_features": 0.3}, {"n_estimators": 100}, {"n_estimators": 600}):
        for kind, frame in (("A", table), ("B", held_out)):
            scores = forest_scores(table, FEATURE_COLUMNS, fold_of, real_devices, 0, kind, **params)
            row = evaluate_subset(ground_truth, frame, scores, "forest_full",
                                  "A_unseen_circuits" if kind == "A" else "B_unseen_devices")
            row["params"] = json.dumps(params) if params else "default"
            sens.append(row)
    pd.DataFrame(sens)[["test", "params", "spearman_rho", "top1_accuracy_tie_tolerant", "ndcg_at_2"]].to_csv(
        root / "model_c_sensitivity.csv", index=False)

    print(summary[["test", "model", "n_seeds", "spearman_rho_mean", "spearman_rho_std",
                   "top1_accuracy_tie_tolerant_mean", "ndcg_at_2_mean"]].round(3).to_string(index=False))
    print("\npaired (forest_full vs ...), Spearman:")
    pf = pd.DataFrame(paired)
    print(pf[pf.metric == "spearman_rho"][["test", "versus", "mean_diff", "ci_low", "ci_high",
                                           "ci_excludes_zero"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
