"""CLI: why does the ranking break on real devices?

`scripts.run_benchmark_eval` writes ``test_b_scores.csv``: the score every model gives
each real device on each circuit. This script reads it and asks three questions:

1. Does the model learn a *device prior* rather than a circuit-device interaction? If
   the predicted rank of each device barely moves across circuits, the model answers
   "athens is the best device" no matter the circuit - and the truth is not constant.
2. How far is the predicted device order from the true device order (4 candidates)?
3. Is the model systematically confusing a specific pair of devices?

python -m scripts.diagnose_test_b [--benchmark-dir data/benchmark]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.ranking.metrics import spearman_rho

MODELS = ("baseline_calibration", "model_a_gate_success", "model_b_layer_quality",
          "pairwise_logistic", "listwise_softmax")


def load_scores(directory: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(directory)
    scores_path = root / "test_b_scores.csv"
    if not scores_path.exists():
        raise FileNotFoundError(
            f"{scores_path} missing; run `python -m scripts.run_benchmark_eval` first")
    return pd.read_csv(scores_path), pd.read_csv(root / "ground_truth.csv")


def predicted_ranks(frame: pd.DataFrame, column: str) -> pd.Series:
    """Rank 1..n inside each circuit, higher score first, ties broken by device name.

    Returned indexed by ``frame.index`` so callers can align it back onto the frame;
    ranking in sorted order and pasting ``.values`` onto an unsorted frame silently
    attaches every rank to the wrong row.
    """
    ordered = frame.sort_values(["circuit_id", column, "backend_name"],
                                ascending=[True, False, True])
    ranks = ordered.groupby("circuit_id").cumcount() + 1
    return ranks.reindex(frame.index)


def device_summary(frame: pd.DataFrame, ground_truth: pd.DataFrame,
                   column: str) -> pd.DataFrame:
    """Per device: mean score, mean true fidelity, and how much its rank moves."""
    ranks = predicted_ranks(frame, column)
    ranked = frame.assign(predicted_rank=ranks)
    truth = ground_truth[["circuit_id", "backend_name", "mean_fidelity"]]
    merged = ranked.merge(truth, on=["circuit_id", "backend_name"], how="left",
                          validate="many_to_one")
    summary = merged.groupby("backend_name", as_index=False).agg(
        mean_score=(column, "mean"),
        mean_true_fidelity=("mean_fidelity", "mean"),
        mean_rank=("predicted_rank", "mean"),
        rank_std=("predicted_rank", "std"),
    )
    summary["rank_std"] = summary["rank_std"].fillna(0.0)
    return summary.sort_values("mean_rank").reset_index(drop=True)


def order_stability(frame: pd.DataFrame, column: str) -> dict:
    """How often the predicted top-1 is the same device, and how often the truth varies."""
    ranks = predicted_ranks(frame, column)
    ranked = frame.assign(predicted_rank=ranks)
    winners = ranked[ranked.predicted_rank == 1]["backend_name"]
    most_common = winners.value_counts().idxmax()
    return {
        "circuits": int(winners.size),
        "distinct_predicted_winners": int(winners.nunique()),
        "most_common_winner": most_common,
        "most_common_share": float(winners.value_counts().iloc[0] / winners.size),
    }


def true_winner_variety(ground_truth: pd.DataFrame, frame: pd.DataFrame | None = None) -> dict:
    """Among the devices actually scored: how many are genuinely best somewhere?.

    ``frame`` restricts the truth to the candidates of the test set - without it the
    function would count winners among all 28 devices while the model only sees four.
    """
    truth = ground_truth
    if frame is not None:
        keys = pd.MultiIndex.from_arrays([frame["circuit_id"], frame["backend_name"]])
        truth = ground_truth.set_index(["circuit_id", "backend_name"]).loc[keys].reset_index()
    ranked = truth.sort_values(["circuit_id", "ground_truth_rank"])
    winners = ranked.groupby("circuit_id").head(1)["backend_name"]
    return {"circuits": int(winners.size), "distinct_true_winners": int(winners.nunique()),
            "top_share": float(winners.value_counts().iloc[0] / winners.size)}


def device_order_correlation(summary: pd.DataFrame) -> float:
    """Spearman between the model's device order and the true device order."""
    predicted = summary.sort_values("mean_score", ascending=False).backend_name.tolist()
    actual = summary.sort_values("mean_true_fidelity", ascending=False).backend_name.tolist()
    return spearman_rho(actual, predicted)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diagnose the unseen-device gap")
    parser.add_argument("--benchmark-dir", default="data/benchmark")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    frame, ground_truth = load_scores(args.benchmark_dir)
    thresholds = {name: value for name, value in frame.items() if name not in
                  ("circuit_id", "backend_name")}
    models = [name for name in MODELS if name in thresholds] or list(thresholds)

    rows = []
    for model in models:
        summary = device_summary(frame, ground_truth, model)
        stability = order_stability(frame, model)
        rows.append({
            "model": model,
            "device_order_spearman": device_order_correlation(summary),
            "predicted_winners": stability["distinct_predicted_winners"],
            "most_common_winner": stability["most_common_winner"],
            "most_common_share": stability["most_common_share"],
            "mean_rank_std": float(summary["rank_std"].mean()),
        })
    result = pd.DataFrame(rows)
    variety = true_winner_variety(ground_truth, frame)
    output = Path(args.output) if args.output else Path(args.benchmark_dir) / "test_b_diagnosis.csv"
    result.to_csv(output, index=False)

    print(f"true top-1 across {variety['circuits']} circuits: "
          f"{variety['distinct_true_winners']} distinct devices, "
          f"the most common one wins {variety['top_share']:.0%} of the time")
    print(result.round(3).to_string(index=False))
    print("\nper device (listwise_softmax):")
    if "listwise_softmax" in models:
        print(device_summary(frame, ground_truth, "listwise_softmax").round(3).to_string(index=False))
    print(f"\nwritten to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
