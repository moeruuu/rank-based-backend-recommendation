"""Build ranking labels from measured noise-simulation results.

Labels are **tie-aware**: two backends are only ordered when the gap between
their mean distribution fidelities is larger than the combined standard error of
the two means (``sigma_multiplier`` standard errors, 2 by default). Candidates
whose gap stays under that threshold share one tie group, and the ranking
metrics score any order inside the group as equivalent.

Why: with a handful of simulation seeds the ordering of two nearly identical
backends is noise, not signal. Publishing such a pair as rank 1 vs rank 2 lets a
model be "right" or "wrong" purely by chance, and the correlation metrics become
unstable for reasons that have nothing to do with the models.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"circuit_id", "backend_name", "mean_fidelity", "mean_tvd", "runs"}


def _gap_in_sigma(gap: float, sigma: float) -> float:
    """Gap expressed in standard errors; infinite when a gap exists but sigma is 0."""
    if gap == 0:
        return 0.0
    return math.inf if sigma == 0 else gap / sigma


def fidelity_standard_errors(summary: pd.DataFrame) -> pd.Series:
    """Standard error of each mean fidelity: std over seeds / sqrt(runs).

    Returns zeros when a circuit/backend pair has a single run, because a single
    run carries no estimate of its own spread.
    """
    runs = summary["runs"].astype(float)
    if "std_fidelity" in summary:
        std = summary["std_fidelity"].astype(float).fillna(0.0)
    else:
        std = pd.Series(0.0, index=summary.index)
    return pd.Series(
        np.where(runs > 1, std / np.sqrt(runs.where(runs > 0, 1.0)), 0.0),
        index=summary.index,
    )


def _circuit_labels(ordered: pd.DataFrame, sigma_multiplier: float) -> pd.DataFrame:
    """Assign tie groups to one circuit whose candidates are already sorted best first."""
    means = ordered["mean_fidelity"].astype(float).tolist()
    errors = ordered["fidelity_standard_error"].astype(float).tolist()
    group_of = [1]
    leader_of = [0]
    leader = 0
    for index in range(1, len(means)):
        gap = means[leader] - means[index]
        sigma = math.hypot(errors[leader], errors[index])
        if gap <= 0 or gap < sigma_multiplier * sigma:
            group_of.append(group_of[leader])
            leader_of.append(leader)
        else:
            leader = index
            group_of.append(group_of[-1] + 1)
            leader_of.append(leader)
    total_groups = group_of[-1]
    spans: dict[int, list[int]] = {}
    for position, group in enumerate(group_of):
        spans.setdefault(group, []).append(position + 1)
    ordered = ordered.copy()
    ordered["tie_group"] = group_of
    ordered["ground_truth_rank"] = list(range(1, len(means) + 1))
    ordered["rank_min"] = [min(spans[g]) for g in group_of]
    ordered["rank_max"] = [max(spans[g]) for g in group_of]
    ordered["tie_size"] = ordered["rank_max"] - ordered["rank_min"] + 1
    ordered["label_confident"] = ordered["tie_size"] == 1
    ordered["gap_to_leader"] = [means[anchor] - means[i] for i, anchor in enumerate(leader_of)]
    ordered["gap_to_leader_sigma"] = [
        _gap_in_sigma(means[anchor] - means[i], math.hypot(errors[anchor], errors[i]))
        for i, anchor in enumerate(leader_of)
    ]
    # Rank-based relevance: best tie group 1.0, worst group 1/G. Independent of the
    # absolute fidelity scale, which saturates near 1 for shallow circuits.
    ordered["ground_truth_relevance"] = [(total_groups - g + 1) / total_groups for g in group_of]
    return ordered


def build_ground_truth(summary: pd.DataFrame, sigma_multiplier: float = 2.0) -> pd.DataFrame:
    """Rank every circuit's backends by measured fidelity, keeping ambiguous pairs tied."""
    missing = REQUIRED_COLUMNS - set(summary.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if sigma_multiplier < 0 or not math.isfinite(sigma_multiplier):
        raise ValueError("sigma_multiplier must be finite and nonnegative")
    if summary.duplicated(["circuit_id", "backend_name"]).any():
        raise ValueError("Duplicate circuit/backend pairs")
    if summary.empty or summary[["mean_fidelity", "mean_tvd", "runs"]].isna().any().any():
        raise ValueError("Missing measurements")
    if not summary["mean_fidelity"].between(0, 1).all():
        raise ValueError("Fidelity out of range")
    if (summary["runs"] <= 0).any():
        raise ValueError("Runs must be positive")

    frame = summary.copy()
    frame["fidelity_standard_error"] = fidelity_standard_errors(frame)
    labelled = []
    for _, group in frame.groupby("circuit_id", sort=True):
        # Deterministic ordering, so equal scores do not produce unstable labels.
        ordered = group.sort_values(
            ["mean_fidelity", "mean_tvd", "backend_name"],
            ascending=[False, True, True],
        ).reset_index(drop=True)
        labelled.append(_circuit_labels(ordered, sigma_multiplier))
    result = pd.concat(labelled, ignore_index=True)
    return result.sort_values(["circuit_id", "ground_truth_rank"]).reset_index(drop=True)


def ambiguous_circuits(ground_truth: pd.DataFrame) -> pd.DataFrame:
    """Circuits that contain at least one tie group larger than one candidate."""
    if "tie_group" not in ground_truth:
        raise ValueError("Ground truth has no tie_group column; rebuild it with build_ground_truth")
    counts = ground_truth.groupby("circuit_id")["tie_group"].nunique()
    candidates = ground_truth.groupby("circuit_id").size()
    ambiguous = ground_truth.groupby("circuit_id")["label_confident"].apply(lambda s: not s.all())
    return pd.DataFrame({
        "circuit_id": counts.index,
        "num_backends": candidates.values,
        "num_tie_groups": counts.values,
        "has_ambiguous_pairs": ambiguous.values,
    }).reset_index(drop=True)


def save_ground_truth(summary_path="data/results/noise_simulation_summary.csv",
                      output_path="data/results/ground_truth.csv",
                      sigma_multiplier: float = 2.0):
    gt = build_ground_truth(pd.read_csv(summary_path), sigma_multiplier=sigma_multiplier)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    gt.to_csv(output, index=False)
    return gt
