"""CLI: build the benchmark dataset (synthetic devices x circuit catalog -> labels).

Examples
--------
python -m scripts.build_benchmark --estimate-only
python -m scripts.build_benchmark --pilot
python -m scripts.build_benchmark --per-family 10 --random-seeds 42 100 202 7 13 21 --jobs 8
"""
import argparse
import os
import time
import sys

from src.benchmark.circuits import DEFAULT_RANDOM_SEEDS, circuit_catalog
from src.benchmark.dataset import compatible_pairs, run_benchmark, simulate_pair
from src.benchmark.devices import NOISE_MODELS, load_real_devices, synthetic_devices
from src.simulation.noise import DEFAULT_SEEDS, DEFAULT_SHOTS


def build_parser():
    parser = argparse.ArgumentParser(description="Build the benchmark dataset for backend ranking")
    parser.add_argument("--output-dir", default="data/benchmark")
    parser.add_argument("--per-family", type=int, default=6,
                        help="Synthetic devices per real backend family (default: %(default)s)")
    parser.add_argument("--device-seed", type=int, default=0,
                        help="Seed for the calibration perturbation")
    parser.add_argument("--ghz-sizes", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--qft-sizes", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--random-sizes", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--random-seeds", type=int, nargs="+",
                        default=list(DEFAULT_RANDOM_SEEDS),
                        help="Random-circuit seeds; more seeds means more circuits and a "
                             "narrower standard error on the ranking metrics")
    parser.add_argument("--noise-model", default="depolarizing", choices=list(NOISE_MODELS),
                        help="Synthetic device physics: depolarizing only, or relaxation "
                             "plus ZZ crosstalk (looks like real hardware)")
    parser.add_argument("--random-depth", type=int, default=5)
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 202, 7, 13])
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="Parallel worker processes (default: half the cores)")
    parser.add_argument("--optimization-level", type=int, default=1, choices=[0, 1, 2, 3])
    parser.add_argument("--sigma-multiplier", type=float, default=2.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--pilot", action="store_true",
                        help="Small config to smoke-test the builder end to end")
    parser.add_argument("--estimate-only", action="store_true",
                        help="Print the pair count and a cost estimate, then exit")
    parser.add_argument("--protocol-label", action="store_true",
                        help=f"Use the protocol label settings ({len(DEFAULT_SEEDS)} seeds x "
                             f"{DEFAULT_SHOTS} shots) instead of the cheaper defaults")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.pilot:
        args.per_family = 1
        args.random_seeds = [42, 100]
        args.shots = 4096
        args.seeds = [42, 100]
        args.output_dir = "data/benchmark/pilot"
    if args.protocol_label:
        args.shots = DEFAULT_SHOTS
        args.seeds = list(DEFAULT_SEEDS)

    circuits = circuit_catalog(
        ghz_sizes=args.ghz_sizes, qft_sizes=args.qft_sizes,
        random_sizes=args.random_sizes, random_seeds=args.random_seeds,
        random_depth=args.random_depth)
    real = load_real_devices()
    devices = real + synthetic_devices(real, per_family=args.per_family, seed=args.device_seed,
                                       noise_model=args.noise_model)
    pairs = compatible_pairs(circuits, devices)

    print(f"circuits={len(circuits)} (GHZ/QFT/Random)  devices={len(devices)} "
          f"(real={len(real)}, synthetic={len(devices) - len(real)})")
    print(f"compatible pairs={len(pairs)}  seeds={len(args.seeds)}  shots={args.shots}  "
          f"runs={len(pairs) * len(args.seeds)}  jobs={args.jobs}")

    if args.estimate_only:
        _estimate(pairs, args, sample=6)
        return 0

    started = time.time()

    def progress(done, total):
        elapsed = time.time() - started
        rate = elapsed / max(done, 1)
        print(f"  {done}/{total} pairs, {elapsed:.0f}s elapsed, ~{rate * (total - done):.0f}s left",
              flush=True)

    result = run_benchmark(
        circuits, devices, shots=args.shots, seeds=args.seeds, jobs=args.jobs,
        optimization_level=args.optimization_level, sigma_multiplier=args.sigma_multiplier,
        fold_count=args.folds, split_seed=args.split_seed, output_dir=args.output_dir,
        progress=progress)

    elapsed = time.time() - started
    print(f"\ndone in {elapsed / 60:.1f} min")
    print(f"pairs={result['num_pairs']}  circuits={result['num_circuits']}  "
          f"devices={result['num_devices']}  ambiguous circuits={result['ambiguous_circuits']}")
    print(f"artifacts under {result['output_dir']}/: calibration/, circuits/, devices.json, "
          f"runs.csv, summary.csv, ground_truth.csv, splits.json")
    return 0


def _estimate(pairs, args, sample=6):
    """Time a few real pairs instead of guessing: circuit cost spans orders of magnitude."""
    picks = pairs[:: max(1, len(pairs) // sample)][:sample]
    started = time.time()
    for circuit, device in picks:
        simulate_pair({
            "circuit": circuit.to_dict(),
            "device": device.to_dict(),
            "shots": args.shots,
            "seeds": [args.seeds[0]],
            "optimization_level": args.optimization_level,
        })
    per_run = (time.time() - started) / len(picks)
    runs = len(pairs) * len(args.seeds)
    serial = per_run * runs
    print(f"measured {per_run:.3f} s per run over {len(picks)} sample pairs "
          f"({[c.circuit_id for c, _ in picks]})")
    print(f"estimated total {runs} runs: serial ~{serial / 60:.1f} min; "
          f"with {args.jobs} jobs ~{serial / max(args.jobs, 1) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
