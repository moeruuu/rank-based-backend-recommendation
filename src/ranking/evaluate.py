"""Per-circuit and macro-average ranking evaluation with strict candidate validation.

Ground truth produced by :func:`src.ranking.ground_truth.build_ground_truth` carries
tie groups; they are handed to the metrics so a model is not penalised for picking
either order inside a pair the simulation cannot separate. Ambiguity is reported
next to the scores instead of being hidden by them.
"""
from pathlib import Path

import pandas as pd

from src.ranking.metrics import bootstrap_ci, evaluate_ranking

SCORE_METRICS = (
    "spearman_rho",
    "kendall_tau",
    "top1_accuracy",
    "top1_accuracy_tie_tolerant",
    "top2_hit",
    "precision_at_2",
    "mrr",
    "ndcg_at_2",
    "ndcg_at_all",
)

CI_METRICS = ("spearman_rho", "top1_accuracy", "top1_accuracy_tie_tolerant", "ndcg_at_2")


def evaluate_predictions(gt: pd.DataFrame, predictions: pd.DataFrame,
                         n_resamples: int = 1000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    for column in ("circuit_id", "backend_name", "ground_truth_rank", "ground_truth_relevance"):
        if column not in gt:
            raise ValueError(f"Missing ground truth column: {column}")
    for column in ("circuit_id", "backend_name", "predicted_rank"):
        if column not in predictions:
            raise ValueError(f"Missing prediction column: {column}")
    if gt.empty or predictions.empty:
        raise ValueError("Empty ground truth or predictions")
    if gt.duplicated(["circuit_id", "backend_name"]).any() or predictions.duplicated(["circuit_id", "backend_name"]).any():
        raise ValueError("Duplicate candidates")
    if set(gt["circuit_id"]) != set(predictions["circuit_id"]):
        raise ValueError("Circuit coverage differs between ground truth and predictions")
    result = []
    for circuit_id, g in gt.groupby("circuit_id", sort=True):
        p = predictions[predictions["circuit_id"] == circuit_id]
        if set(g.backend_name) != set(p.backend_name):
            raise ValueError(f"Candidate mismatch for {circuit_id}")
        if (sorted(g.ground_truth_rank.astype(int)) != list(range(1, len(g) + 1)) or
            sorted(p.predicted_rank.astype(int)) != list(range(1, len(p) + 1))):
            raise ValueError("Ranks must be consecutive 1..N")
        actual = g.sort_values("ground_truth_rank").backend_name.tolist()
        predicted = p.sort_values("predicted_rank").backend_name.tolist()
        relevance = dict(zip(g.backend_name, g.ground_truth_relevance))
        # Older ground-truth files have no tie groups: then every backend counts as its own group.
        tie_groups = dict(zip(g.backend_name, g.tie_group)) if "tie_group" in g else None
        result.append({"circuit_id": circuit_id, "num_backends": len(actual),
                       "num_tie_groups": len(set(tie_groups.values())) if tie_groups else len(actual),
                       "has_ambiguous_pairs": bool(tie_groups) and len(set(tie_groups.values())) < len(actual),
                       **evaluate_ranking(actual, predicted, relevance, tie_groups)})
    details = pd.DataFrame(result)
    aggregate = pd.DataFrame([{
        "num_circuits": len(details),
        "num_ambiguous_circuits": int(details["has_ambiguous_pairs"].sum()),
        **details[list(SCORE_METRICS)].mean().to_dict(),
    }])
    for metric in CI_METRICS:
        low, high = bootstrap_ci(details[metric].tolist(), n_resamples=n_resamples, seed=seed)
        aggregate[f"{metric}_ci_low"] = low
        aggregate[f"{metric}_ci_high"] = high
    return details, aggregate


def save_evaluation(gt_path="data/results/ground_truth.csv",
                    predictions_path="data/results/baseline_predictions.csv",
                    output_dir="data/results"):
    details, aggregate = evaluate_predictions(pd.read_csv(gt_path), pd.read_csv(predictions_path))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    details.to_csv(out / "ranking_metrics_per_circuit.csv", index=False)
    aggregate.to_csv(out / "ranking_metrics_summary.csv", index=False)
    return details, aggregate
