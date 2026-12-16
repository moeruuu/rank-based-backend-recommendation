"""Build the benchmark dataset: every compatible circuit/device pair, labelled.

The output is deliberately the same shape the rest of the repository already
consumes - a runs table, a per-pair summary with ``se_fidelity``, and tie-aware
labels from :func:`src.ranking.ground_truth.build_ground_truth` - so Model A,
Model B, the calibration baseline and anything trained later share one protocol.
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.benchmark.circuits import CircuitSpec, build_circuit, write_circuits
from src.benchmark.devices import (DeviceSpec, build_noise_model, load_real_devices,
                                   pair_key, parse_pair, save_devices, write_calibration)
from src.ranking.ground_truth import build_ground_truth
from src.simulation.noise import (distribution_fidelity, ideal_probabilities,
                                  observed_probabilities, total_variation_distance)

FAKE_PROVIDER = {
    "fake_manila": "FakeManilaV2",
    "fake_lima": "FakeLimaV2",
    "fake_belem": "FakeBelemV2",
    "fake_athens": "FakeAthensV2",
}


def real_backend(family: str):
    """The Qiskit backend providing topology and basis gates for a device family."""
    import qiskit_ibm_runtime.fake_provider as provider

    if family not in FAKE_PROVIDER:
        raise ValueError(f"Unknown device family: {family}")
    return getattr(provider, FAKE_PROVIDER[family])()


def compatible_pairs(circuits: Sequence[CircuitSpec],
                     devices: Sequence[DeviceSpec]) -> list[tuple[CircuitSpec, DeviceSpec]]:
    """Every pair the hardware can actually run."""
    return [(circuit, device) for circuit in circuits for device in devices
            if circuit.num_qubits <= device.num_qubits]


def simulate_pair(payload: dict) -> list[dict]:
    """Transpile and simulate one circuit on one device; returns one row per seed."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    spec = CircuitSpec(**payload["circuit"])
    circuit = build_circuit(spec)
    device = DeviceSpec.from_dict(payload["device"])
    shots = int(payload["shots"])
    seeds = payload["seeds"]
    optimization_level = int(payload["optimization_level"])

    backend = real_backend(device.family)
    simulator = (AerSimulator.from_backend(backend) if device.kind == "real"
                 else AerSimulator(noise_model=build_noise_model(device)))
    ideal = ideal_probabilities(circuit)
    measured = circuit.copy()
    measured.measure_all()
    compiled = transpile(measured, backend=backend, optimization_level=optimization_level,
                         seed_transpiler=42)
    rows = []
    for seed in seeds:
        counts = simulator.run(compiled, shots=shots, seed_simulator=int(seed)).result().get_counts()
        observed = observed_probabilities(counts, circuit.num_qubits)
        rows.append({
            "circuit_id": spec.circuit_id,
            "circuit_type": spec.circuit_type,
            "num_qubits": circuit.num_qubits,
            "backend_name": device.name,
            "device_family": device.family,
            "device_kind": device.kind,
            "seed": int(seed),
            "shots": shots,
            "optimization_level": optimization_level,
            "transpiled_depth": compiled.depth(),
            "transpiled_gates": int(sum(compiled.count_ops().values())),
            "distribution_fidelity": distribution_fidelity(ideal, observed),
            "tvd": total_variation_distance(ideal, observed),
            "counts_json": json.dumps(counts, sort_keys=True),
        })
    return rows


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean fidelity per pair plus the standard error used by the tie threshold."""
    if runs.empty:
        raise ValueError("No simulation runs to summarise")
    summary = runs.groupby(["circuit_id", "backend_name"], as_index=False).agg(
        num_qubits=("num_qubits", "first"),
        device_family=("device_family", "first"),
        device_kind=("device_kind", "first"),
        mean_fidelity=("distribution_fidelity", "mean"),
        std_fidelity=("distribution_fidelity", "std"),
        mean_tvd=("tvd", "mean"),
        runs=("seed", "size"),
    )
    summary["std_fidelity"] = summary["std_fidelity"].fillna(0.0)
    summary["se_fidelity"] = np.where(
        summary["runs"] > 1,
        summary["std_fidelity"] / np.sqrt(summary["runs"].where(summary["runs"] > 0, 1)),
        0.0,
    )
    return summary.sort_values(["circuit_id", "mean_fidelity"], ascending=[True, False]).reset_index(drop=True)


def split_manifest(circuits: Sequence[CircuitSpec], devices: Sequence[DeviceSpec],
                   folds: int = 5, seed: int = 0) -> dict:
    """Circuit folds plus device roles, so no circuit or device leaks across sets.

    Real devices are the held-out *device* test set: they never take part in
    training once learned models arrive. Circuit folds stratify by family so every
    fold holds shallow and deep circuits.
    """
    if folds < 2:
        raise ValueError("Need at least two folds")
    rng = random.Random(seed)
    by_family: dict[str, list[str]] = {}
    for circuit in circuits:
        by_family.setdefault(circuit.circuit_type, []).append(circuit.circuit_id)
    assignment: dict[str, int] = {}
    queues = {}
    for family in sorted(by_family):
        names = sorted(by_family[family])
        rng.shuffle(names)
        queues[family] = names
    # Deal one circuit per family per round, so every fold gets a similar mix of
    # families instead of fold k being empty whenever a family is small.
    counter = 0
    while any(queues.values()):
        for family in sorted(queues):
            if not queues[family]:
                continue
            assignment[queues[family].pop()] = counter % folds
            counter += 1
    roles = {device.name: ("test_device" if device.kind == "real" else "train_device")
             for device in devices}
    return {
        "folds": folds,
        "seed": seed,
        "circuit_folds": dict(sorted(assignment.items())),
        "device_roles": dict(sorted(roles.items())),
        "test_devices": sorted(name for name, role in roles.items() if role == "test_device"),
        "train_devices": sorted(name for name, role in roles.items() if role == "train_device"),
    }


def write_transpiled(circuits: Sequence[CircuitSpec], devices: Sequence[DeviceSpec],
                     directory: str | Path, optimization_level: int = 1) -> dict[str, Path]:
    """Transpile each circuit once per device family, unmeasured, like ``data/transpiled``.

    Devices of one family share a topology, so the compiled circuit is identical for
    them; it is written once per device name anyway, so the legacy Model A / Model B
    scripts (which split the file stem on ``__``) see all 28 devices and not just the
    four families.
    """
    from qiskit import qpy, transpile

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    by_family: dict[str, list[str]] = {}
    for device in devices:
        by_family.setdefault(device.family, []).append(device.name)
    written = {}
    for spec in circuits:
        circuit = build_circuit(spec)
        for family, names in sorted(by_family.items()):
            backend = real_backend(family)
            if circuit.num_qubits > backend.num_qubits:
                continue
            compiled = transpile(circuit, backend=backend, optimization_level=optimization_level,
                                 seed_transpiler=42)
            for name in names:
                path = target / f"{spec.circuit_id}__{name}.qpy"
                with path.open("wb") as stream:
                    qpy.dump(compiled, stream)
                written[f"{spec.circuit_id}__{name}"] = path
    return written


def run_benchmark(circuits: Sequence[CircuitSpec], devices: Sequence[DeviceSpec],
                  shots: int = 4096, seeds: Sequence[int] = (42, 100, 202),
                  jobs: int = 1, optimization_level: int = 1,
                  sigma_multiplier: float = 2.0, fold_count: int = 5, split_seed: int = 0,
                  output_dir: str | Path = "data/benchmark", progress=None) -> dict:
    """Simulate every compatible pair and write the full dataset under ``output_dir``."""
    if shots < 1:
        raise ValueError("shots must be positive")
    if not seeds or len(set(int(s) for s in seeds)) != len(seeds):
        raise ValueError("Seeds must be nonempty and unique")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) for seed in seeds]

    write_calibration(devices, output / "calibration")
    save_devices(devices, output / "devices.json")
    write_circuits(circuits, output / "circuits")
    write_transpiled(circuits, devices, output / "transpiled", optimization_level=optimization_level)

    pairs = compatible_pairs(circuits, devices)
    if not pairs:
        raise ValueError("No compatible circuit/device pair")
    payloads = [{
        "circuit": circuit.to_dict(),
        "device": device.to_dict(),
        "shots": shots,
        "seeds": seeds,
        "optimization_level": optimization_level,
    } for circuit, device in pairs]

    rows: list[dict] = []
    if jobs <= 1:
        for index, payload in enumerate(payloads, start=1):
            rows.extend(simulate_pair(payload))
            if progress and index % 25 == 0:
                progress(index, len(payloads))
    else:
        with ProcessPoolExecutor(max_workers=int(jobs)) as pool:
            futures = [pool.submit(simulate_pair, payload) for payload in payloads]
            for index, future in enumerate(as_completed(futures), start=1):
                rows.extend(future.result())
                if progress and index % 25 == 0:
                    progress(index, len(payloads))

    runs = pd.DataFrame(rows).sort_values(["circuit_id", "backend_name", "seed"]).reset_index(drop=True)
    runs.to_csv(output / "runs.csv", index=False)
    summary = summarise(runs)
    summary.to_csv(output / "summary.csv", index=False)
    labels = build_ground_truth(summary, sigma_multiplier=sigma_multiplier)
    labels.to_csv(output / "ground_truth.csv", index=False)
    manifest = split_manifest(circuits, devices, folds=fold_count, seed=split_seed)
    manifest["sigma_multiplier"] = sigma_multiplier
    manifest["shots"] = shots
    manifest["seeds"] = seeds
    (output / "splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "output_dir": output,
        "runs": runs,
        "summary": summary,
        "labels": labels,
        "manifest": manifest,
        "ambiguous_circuits": int(
            labels.groupby("circuit_id")["label_confident"].apply(lambda s: not s.all()).sum()
        ),
        "num_pairs": len(summary),
        "num_circuits": labels["circuit_id"].nunique(),
        "num_devices": len(devices),
    }
