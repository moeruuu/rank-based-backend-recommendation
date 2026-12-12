"""CLI: python -m scripts.run_pipeline [--shots 16384] [--seeds ...] [--sigma-multiplier 2]

Steps: noise simulation -> tie-aware ground truth -> calibration baseline -> ranking metrics.
"""
import argparse

from src.ranking.baseline import save_baseline
from src.ranking.evaluate import save_evaluation
from src.ranking.ground_truth import ambiguous_circuits, save_ground_truth
from src.simulation.noise import DEFAULT_SEEDS, DEFAULT_SHOTS, run_simulation


def main():
    parser = argparse.ArgumentParser(description="Noise simulation -> ground truth -> ranking metrics")
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS,
                        help="Shots per simulation run (default: %(default)s)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
                        help="Simulator seeds; more seeds shrink the tie threshold")
    parser.add_argument("--optimization-level", type=int, default=1, choices=[0, 1, 2, 3])
    parser.add_argument("--sigma-multiplier", type=float, default=2.0,
                        help="Two backends are tied unless their fidelity gap exceeds this many "
                             "combined standard errors (default: %(default)s)")
    args = parser.parse_args()
    _, summary = run_simulation(shots=args.shots, seeds=args.seeds,
                               optimization_level=args.optimization_level)
    gt = save_ground_truth(sigma_multiplier=args.sigma_multiplier)
    predictions = save_baseline()
    detail, mean = save_evaluation()
    report = ambiguous_circuits(gt)
    print(f"Simulation: {len(summary)} circuit/backend pairs over {len(set(args.seeds))} seeds")
    print(f"Ground truth: {len(gt)} labels, {report.has_ambiguous_pairs.sum()}/{len(report)} circuits "
          f"contain an ambiguous pair at sigma_multiplier={args.sigma_multiplier}")
    print(f"Baseline: {len(predictions)} predictions; evaluated circuits: {len(detail)}")
    print(mean.to_string(index=False))
    print("Results saved under data/results/")


if __name__ == "__main__":
    main()
