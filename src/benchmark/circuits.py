"""Circuit catalog for the benchmark dataset.

Reuses the generators in ``src/circuits`` so the expanded dataset keeps the exact
circuit families and naming the repository already documents (``GHZ_3``,
``QFT_5``, ``RANDOM_3_42``), just with more sizes and seeds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

DEFAULT_GHZ_SIZES = (3, 4, 5)
DEFAULT_QFT_SIZES = (3, 4, 5)
DEFAULT_RANDOM_SIZES = (3, 4, 5)
# Twelve distinct seeds: three sizes x twelve seeds = 36 random circuits, 42 in total.
# More circuits is what narrows the standard error of the top-1 score.
DEFAULT_RANDOM_SEEDS = (42, 100, 202, 7, 13, 21, 8, 9, 10, 11, 12, 14)
DEFAULT_RANDOM_DEPTH = 5


@dataclass(frozen=True)
class CircuitSpec:
    circuit_id: str
    circuit_type: str
    num_qubits: int
    random_seed: int | None = None
    random_depth: int = DEFAULT_RANDOM_DEPTH

    def to_dict(self) -> dict:
        return {
            "circuit_id": self.circuit_id,
            "circuit_type": self.circuit_type,
            "num_qubits": self.num_qubits,
            "random_seed": self.random_seed,
            "random_depth": self.random_depth,
        }


def circuit_catalog(ghz_sizes: Sequence[int] = DEFAULT_GHZ_SIZES,
                    qft_sizes: Sequence[int] = DEFAULT_QFT_SIZES,
                    random_sizes: Sequence[int] = DEFAULT_RANDOM_SIZES,
                    random_seeds: Sequence[int] = DEFAULT_RANDOM_SEEDS,
                    random_depth: int = DEFAULT_RANDOM_DEPTH) -> list[CircuitSpec]:
    """Build the catalog in a stable order; identical arguments give identical output."""
    if any(size < 2 for size in ghz_sizes):
        raise ValueError("GHZ needs at least 2 qubits")
    if any(size < 1 for size in qft_sizes):
        raise ValueError("QFT needs at least 1 qubit")
    if any(size < 1 for size in random_sizes):
        raise ValueError("Random circuits need at least 1 qubit")
    if random_depth < 1:
        raise ValueError("Random depth must be positive")

    specs = []
    for size in sorted(set(ghz_sizes)):
        specs.append(CircuitSpec(f"GHZ_{size}", "GHZ", int(size)))
    for size in sorted(set(qft_sizes)):
        specs.append(CircuitSpec(f"QFT_{size}", "QFT", int(size)))
    for size in sorted(set(random_sizes)):
        for seed in sorted(set(random_seeds)):
            specs.append(CircuitSpec(f"RANDOM_{size}_{seed}", "Random", int(size),
                                     random_seed=int(seed), random_depth=int(random_depth)))
    return specs


def build_circuit(spec: CircuitSpec):
    """Instantiate the Qiskit circuit for one catalog entry."""
    from src.circuits.ghz import create_ghz
    from src.circuits.qft import create_qft
    from src.circuits.random_circuit import create_random_circuit

    if spec.circuit_type == "GHZ":
        return create_ghz(spec.num_qubits)
    if spec.circuit_type == "QFT":
        return create_qft(spec.num_qubits)
    if spec.circuit_type == "Random":
        if spec.random_seed is None:
            raise ValueError(f"{spec.circuit_id} needs a random seed")
        return create_random_circuit(spec.num_qubits, spec.random_depth, spec.random_seed)
    raise ValueError(f"Unknown circuit type: {spec.circuit_type}")


def write_circuits(specs: Sequence[CircuitSpec], directory: str | Path) -> dict[str, Path]:
    """Dump every circuit as QPY plus the feature table, like data/circuits does."""
    from qiskit import qpy

    from src.circuits.extract_features import extract_features

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    features = []
    for spec in specs:
        circuit = build_circuit(spec)
        with (target / f"{spec.circuit_id}.qpy").open("wb") as stream:
            qpy.dump(circuit, stream)
        features.append(extract_features(circuit, spec.circuit_id, spec.circuit_type,
                                         spec.random_seed))
    features_path = target / "circuit_features.csv"
    pd.DataFrame(features).to_csv(features_path, index=False)
    return {"features": features_path, "directory": target}


def catalog_frame(specs: Sequence[CircuitSpec]) -> pd.DataFrame:
    """The catalog without touching Qiskit, for manifests and tests."""
    return pd.DataFrame([
        {"circuit_id": spec.circuit_id, "circuit_type": spec.circuit_type,
         "num_qubits": spec.num_qubits, "random_seed": spec.random_seed,
         "random_depth": spec.random_depth}
        for spec in specs
    ])


def save_catalog(specs: Sequence[CircuitSpec], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([spec.to_dict() for spec in specs], indent=2), encoding="utf-8")
    return output


def load_catalog(path: str | Path | None = None) -> list[CircuitSpec]:
    if path is None:
        return circuit_catalog()
    return [CircuitSpec(**item) for item in json.loads(Path(path).read_text(encoding="utf-8"))]
