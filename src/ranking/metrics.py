"""Ranking metrics for ordered backend recommendations, without Qiskit dependencies.

Two conventions matter here:

* Ground truth may be **tied**: two backends that the simulation cannot separate
  share a tie group. Pass ``tie_groups`` (backend name -> group id, 1 = best) and
  the correlation metrics stop charging a model for choosing either order inside
  a group.
* Relevance is **rank-based**, so a shallow circuit whose fidelities all sit near
  1.0 no longer looks "perfectly ranked" no matter what the model predicts.
"""
from __future__ import annotations
import math
import random
from typing import Mapping, Sequence


def _check(actual: Sequence[str], predicted: Sequence[str]) -> None:
    if not actual or len(set(actual)) != len(actual):
        raise ValueError("Ground-truth ranking must contain unique backends and be nonempty")
    if len(set(predicted)) != len(predicted) or set(actual) != set(predicted):
        raise ValueError("Predicted ranking must contain exactly the same unique backend names")


def _check_ties(actual: Sequence[str], tie_groups: Mapping[str, int]) -> None:
    if set(tie_groups) != set(actual):
        raise ValueError("Tie groups must cover exactly the ground-truth candidates")
    if any(int(group) < 1 for group in tie_groups.values()):
        raise ValueError("Tie group ids must be positive integers (1 = best)")


def _group_rank_means(order: Sequence[str], tie_groups: Mapping[str, int]) -> dict:
    """Average 1-based rank of every candidate, averaged inside its tie group.

    Every member of a tie group gets the mean position of the group in ``order``,
    so swapping two tied candidates leaves all ranks unchanged.
    """
    positions = {name: index + 1.0 for index, name in enumerate(order)}
    members: dict[int, list[float]] = {}
    for name in order:
        members.setdefault(int(tie_groups[name]), []).append(positions[name])
    means = {group: sum(values) / len(values) for group, values in members.items()}
    return {name: means[int(tie_groups[name])] for name in order}


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        # One side has no ordering to disagree with (all candidates tied).
        return 1.0
    return cov / math.sqrt(var_x * var_y)


def spearman_rho(actual: Sequence[str], predicted: Sequence[str],
                 tie_groups: Mapping[str, int] | None = None) -> float:
    """Spearman rank correlation, tied labels aware. 1.0 for a one-backend ranking."""
    _check(actual, predicted)
    if len(actual) == 1:
        return 1.0
    if tie_groups is None:
        positions = {name: i for i, name in enumerate(predicted)}
        sum_sq = sum((i - positions[name]) ** 2 for i, name in enumerate(actual))
        return 1.0 - 6.0 * sum_sq / (len(actual) * (len(actual) ** 2 - 1))
    _check_ties(actual, tie_groups)
    truth = _group_rank_means(actual, tie_groups)
    guess = _group_rank_means(predicted, tie_groups)
    names = sorted(actual)
    return _pearson([truth[n] for n in names], [guess[n] for n in names])


def kendall_tau(actual: Sequence[str], predicted: Sequence[str],
                tie_groups: Mapping[str, int] | None = None) -> float:
    """Kendall tau-b: concordance over all pairs, corrected for tied labels."""
    _check(actual, predicted)
    if len(actual) == 1:
        return 1.0
    groups = tie_groups if tie_groups is not None else {name: i + 1 for i, name in enumerate(actual)}
    if tie_groups is not None:
        _check_ties(actual, tie_groups)
    rank = {name: i for i, name in enumerate(predicted)}
    concordant = discordant = tied_truth = 0
    for i in range(len(actual)):
        for j in range(i + 1, len(actual)):
            left, right = actual[i], actual[j]
            gap_truth = int(groups[left]) - int(groups[right])
            gap_guess = rank[left] - rank[right]
            if gap_truth == 0:
                tied_truth += 1
            elif gap_truth * gap_guess > 0:
                concordant += 1
            else:
                discordant += 1
    untied = concordant + discordant
    if untied == 0:
        return 1.0
    denominator = math.sqrt((untied + tied_truth) * untied)
    return (concordant - discordant) / denominator


def top_k_hit(actual: Sequence[str], predicted: Sequence[str], k: int = 1) -> float:
    """1 if the actual best backend is within the model's top k, else 0."""
    _check(actual, predicted)
    if not 1 <= k <= len(actual):
        raise ValueError("k must be between 1 and the number of candidates")
    return float(actual[0] in predicted[:k])


def top1_hit_tie_tolerant(actual: Sequence[str], predicted: Sequence[str],
                          tie_groups: Mapping[str, int] | None = None) -> float:
    """1 if the predicted best backend sits in the ground truth's best tie group."""
    _check(actual, predicted)
    if tie_groups is None:
        return top_k_hit(actual, predicted, 1)
    _check_ties(actual, tie_groups)
    best_group = min(int(group) for group in tie_groups.values())
    return float(int(tie_groups[predicted[0]]) == best_group)


def precision_at_k(actual: Sequence[str], predicted: Sequence[str], k: int) -> float:
    """Fraction of predicted top-k that belong to the actual top-k."""
    _check(actual, predicted)
    if not 1 <= k <= len(actual):
        raise ValueError("k must be between 1 and the number of candidates")
    return len(set(actual[:k]) & set(predicted[:k])) / k


def mrr(actual: Sequence[str], predicted: Sequence[str]) -> float:
    """Reciprocal rank of actual best candidate in the predicted list."""
    _check(actual, predicted)
    return 1.0 / (predicted.index(actual[0]) + 1)


def ndcg_at_k(predicted: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    """Graded normalized discounted cumulative gain (nonnegative relevance)."""
    if len(set(predicted)) != len(predicted) or set(predicted) != set(relevance):
        raise ValueError("Predicted backends must exactly match the relevance mapping")
    if not 1 <= k <= len(predicted):
        raise ValueError("Invalid k")
    if any(not math.isfinite(float(v)) or v < 0 for v in relevance.values()):
        raise ValueError("Relevance must be finite and nonnegative")
    def dcg(items):
        return sum((2.0 ** float(relevance[x]) - 1.0) / math.log2(i + 2) for i, x in enumerate(items))
    ideal = sorted(relevance, key=lambda x: (-relevance[x], x))[:k]
    denom = dcg(ideal)
    return dcg(predicted[:k]) / denom if denom > 0 else 1.0


def evaluate_ranking(actual: Sequence[str], predicted: Sequence[str],
                     relevance: Mapping[str, float],
                     tie_groups: Mapping[str, int] | None = None) -> dict:
    """All ranking scores for one circuit; every value is a score, not a count."""
    _check(actual, predicted)
    if set(relevance) != set(actual):
        raise ValueError("All candidates need ground-truth relevance")
    return {
        "spearman_rho": spearman_rho(actual, predicted, tie_groups),
        "kendall_tau": kendall_tau(actual, predicted, tie_groups),
        "top1_accuracy": top_k_hit(actual, predicted, 1),
        "top1_accuracy_tie_tolerant": top1_hit_tie_tolerant(actual, predicted, tie_groups),
        "top2_hit": top_k_hit(actual, predicted, min(2, len(actual))),
        "precision_at_2": precision_at_k(actual, predicted, min(2, len(actual))),
        "mrr": mrr(actual, predicted),
        "ndcg_at_2": ndcg_at_k(predicted, relevance, min(2, len(actual))),
        "ndcg_at_all": ndcg_at_k(predicted, relevance, len(actual)),
    }


def bootstrap_ci(values: Sequence[float], level: float = 0.95, n_resamples: int = 1000,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean of ``values``."""
    data = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not data:
        raise ValueError("Bootstrap needs at least one value")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = random.Random(seed)
    size = len(data)
    means = sorted(sum(data[rng.randrange(size)] for _ in range(size)) / size
                   for _ in range(n_resamples))
    low_index = int(round((1.0 - level) / 2.0 * (n_resamples - 1)))
    high_index = int(round((1.0 + level) / 2.0 * (n_resamples - 1)))
    return means[low_index], means[high_index]


def paired_bootstrap_ci(scores_a: Sequence[float], scores_b: Sequence[float],
                        level: float = 0.95, n_resamples: int = 1000,
                        seed: int = 0) -> tuple[float, float]:
    """Confidence interval of mean(scores_a - scores_b) over the same circuits."""
    if len(scores_a) != len(scores_b):
        raise ValueError("Paired comparison needs one score per circuit on both sides")
    differences = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    return bootstrap_ci(differences, level=level, n_resamples=n_resamples, seed=seed)
