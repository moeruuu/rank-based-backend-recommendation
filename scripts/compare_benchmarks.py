"""CLI: compare two benchmark datasets model by model (A/B experiments).

Use it when the only thing that changed is how the data was generated - for example
the same devices and calibration simulated with depolarizing noise versus relaxation
plus ZZ crosstalk. Because the calibration tables are identical, any difference in a
row is down to the physics, not to a different feature table.

python -m scripts.compare_benchmarks --baseline data/benchmark --candidate data/benchmark-relaxed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

COMPARED = ("spearman_rho", "top1_accuracy_tie_tolerant", "ndcg_at_2")


def load_results(directory: str | Path) -> pd.DataFrame:
    path = Path(directory) / "eval_results.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run scripts.run_benchmark_eval on {directory} first")
    frame = pd.read_csv(path)
    for column in ("model", "test", *COMPARED):
        if column not in frame:
            raise ValueError(f"{path} is missing column {column}")
    return frame


def compare(baseline: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Side-by-side scores for every (model, test) present in both files."""
    keys = ["model", "test"]
    left = baseline[keys + list(COMPARED)].rename(
        columns={metric: f"{metric}_baseline" for metric in COMPARED})
    right = candidate[keys + list(COMPARED)].rename(
        columns={metric: f"{metric}_candidate" for metric in COMPARED})
    merged = left.merge(right, on=keys, how="inner", validate="one_to_one")
    for metric in COMPARED:
        merged[f"{metric}_delta"] = merged[f"{metric}_candidate"] - merged[f"{metric}_baseline"]
    if merged.empty:
        raise ValueError("The two result files share no (model, test) row")
    return merged.sort_values(keys).reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare two benchmark evaluations")
    parser.add_argument("--baseline", default="data/benchmark")
    parser.add_argument("--candidate", default="data/benchmark-relaxed")
    parser.add_argument("--test", default="B_unseen_devices",
                        help="Only show one test, or 'all'")
    parser.add_argument("--output", default=None, help="CSV path for the comparison")
    args = parser.parse_args(argv)

    comparison = compare(load_results(args.baseline), load_results(args.candidate))
    output = Path(args.output) if args.output else \
        Path(args.candidate) / "comparison.csv"
    comparison.to_csv(output, index=False)

    shown = comparison if args.test == "all" else comparison[comparison.test == args.test]
    if shown.empty:
        print(f"No rows for test={args.test}; available: {sorted(comparison.test.unique())}")
        return 1
    display = shown[["model", "test", "spearman_rho_baseline", "spearman_rho_candidate",
                     "spearman_rho_delta", "top1_accuracy_tie_tolerant_delta"]]
    print(display.round(3).to_string(index=False))
    print(f"\ncomparison written to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
