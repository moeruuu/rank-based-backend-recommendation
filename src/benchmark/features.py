"""Tabular feature table for every (circuit, device) pair of the benchmark dataset.

Three groups of columns, deliberately kept apart so an ablation can drop one:

* ``circuit_*`` - size and structure of the transpiled circuit.
* ``device_*``  - calibration summaries of the device.
* ``physics_*`` - Model A / Model B scores, i.e. the physics prior a learned model
  has to earn its place against.

Everything is derived from the benchmark artifacts, so the table can be rebuilt
from ``data/benchmark`` alone (no simulation, no Qiskit needed for the tabular part).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.devices import DeviceSpec, gate_error, load_devices, pair_key
from src.benchmark.physics import gate_success, layer_quality, readout_success

CIRCUIT_FEATURES = (
    "num_qubits",
    "depth",
    "num_gates",
    "single_qubit_gates",
    "two_qubit_gates",
    "transpiled_depth",
    "transpiled_gates",
    "transpiled_two_qubit_gates",
)

DEVICE_FEATURES = (
    "mean_1q_error",
    "max_1q_error",
    "mean_2q_error",
    "max_2q_error",
    "mean_readout_error",
    "max_readout_error",
    "mean_coupling_degree",
)

PHYSICS_FEATURES = (
    "gate_count",
    "log_success_probability",
    "num_layers",
    "mean_layer_error",
    "max_layer_error",
    "layer_error_std",
)

BASELINE_FEATURES = ("calibration_baseline_score",)

FEATURE_COLUMNS = CIRCUIT_FEATURES + DEVICE_FEATURES + PHYSICS_FEATURES + BASELINE_FEATURES

# Coherence times are kept as diagnostic columns but are not features: synthetic
# devices do not simulate relaxation, so they never reach the label. The ablation in
# docs/benchmark-dataset.md (0.868 -> 0.864, overlapping intervals) confirmed it.
METADATA_COLUMNS = ("log10_mean_t1", "log10_mean_t2")

# Model A with readout (``gate_readout_success``). Scored as its own baseline, not fed to
# the learned rankers, so adding it leaves FEATURE_COLUMNS and every trained model as before.
READOUT_COLUMNS = ("log_readout_success", "log_success_with_readout")

LABEL_COLUMNS = ("mean_fidelity", "tie_group", "ground_truth_relevance", "ground_truth_rank",
                 "label_confident", "fidelity_standard_error")


def _error_of(spec: DeviceSpec):
    def error_of(gate_name, qubits):
        return gate_error(spec, gate_name, qubits)

    return error_of


def calibration_baseline_score(circuit_features: pd.Series, spec: DeviceSpec) -> float:
    """Calibration-only heuristic: independent gate and readout reliability."""
    one = float(np.mean(list(spec.one_qubit_error.values())))
    two = float(np.mean(list(spec.two_qubit_error.values())))
    readout = float(np.mean(list(spec.readout_error.values())))
    return float(
        (1.0 - one) ** int(circuit_features.single_qubit_gates)
        * (1.0 - two) ** int(circuit_features.two_qubit_gates)
        * (1.0 - readout) ** int(circuit_features.num_qubits)
    )


def device_features(spec: DeviceSpec) -> dict:
    one = list(spec.one_qubit_error.values())
    two = list(spec.two_qubit_error.values())
    readout = list(spec.readout_error.values())
    degrees = [0] * spec.num_qubits
    for edge in spec.coupling_map:
        for qubit in edge:
            degrees[int(qubit)] += 1
    return {
        "mean_1q_error": float(np.mean(one)),
        "max_1q_error": float(np.max(one)),
        "mean_2q_error": float(np.mean(two)),
        "max_2q_error": float(np.max(two)),
        "mean_readout_error": float(np.mean(readout)),
        "max_readout_error": float(np.max(readout)),
        "log10_mean_t1": math.log10(float(np.mean(list(spec.t1.values())))),
        "log10_mean_t2": math.log10(float(np.mean(list(spec.t2.values())))),
        "mean_coupling_degree": float(np.mean(degrees)),
    }


def build_feature_table(benchmark_dir: str | Path = "data/benchmark") -> pd.DataFrame:
    """One row per (circuit, device) pair, with physics scores and labels."""
    root = Path(benchmark_dir)
    devices = {spec.name: spec for spec in load_devices(root / "devices.json")}
    circuits = pd.read_csv(root / "circuits/circuit_features.csv")
    labels = pd.read_csv(root / "ground_truth.csv")

    rows = []
    for label in labels.itertuples():
        spec = devices[label.backend_name]
        static = circuits[circuits.circuit_id == label.circuit_id]
        if static.empty:
            raise ValueError(f"No circuit features for {label.circuit_id}")
        static = static.iloc[0]

        transpiled_path = root / "transpiled" / f"{label.circuit_id}__{spec.name}.qpy"
        if not transpiled_path.exists():
            raise FileNotFoundError(f"Missing transpiled circuit: {transpiled_path}")
        from qiskit import qpy

        with transpiled_path.open("rb") as stream:
            transpiled = qpy.load(stream)[0]

        error_of = _error_of(spec)
        success = gate_success(transpiled, error_of)
        layers = layer_quality(transpiled, error_of)
        readout = readout_success(transpiled, lambda qubit: spec.readout_error[int(qubit)])
        composition = transpiled.count_ops()
        two_qubit = sum(count for gate, count in composition.items() if gate == "cx")

        rows.append({
            "circuit_id": label.circuit_id,
            "backend_name": label.backend_name,
            "circuit_type": static.circuit_type,
            "device_kind": spec.kind,
            "device_family": spec.family,
            # circuit structure
            "num_qubits": int(static.num_qubits),
            "depth": int(static.depth),
            "num_gates": int(static.num_gates),
            "single_qubit_gates": int(static.single_qubit_gates),
            "two_qubit_gates": int(static.two_qubit_gates),
            "transpiled_depth": int(transpiled.depth()),
            "transpiled_gates": int(sum(composition.values())),
            "transpiled_two_qubit_gates": int(two_qubit),
            # device
            **device_features(spec),
            # physics prior
            "gate_count": int(success["gate_count"]),
            "log_success_probability": float(success["log_success_probability"]),
            "num_layers": int(layers["num_layers"]),
            "mean_layer_error": float(layers["mean_layer_error"]),
            "max_layer_error": float(layers["max_layer_error"]),
            "layer_error_std": float(layers["layer_error_std"]),
            "calibration_baseline_score": calibration_baseline_score(static, spec),
            "log_readout_success": float(readout["log_readout_success"]),
            "log_success_with_readout": float(success["log_success_probability"]
                                              + readout["log_readout_success"]),
            # labels
            "mean_fidelity": float(label.mean_fidelity),
            "tie_group": int(label.tie_group),
            "ground_truth_relevance": float(label.ground_truth_relevance),
            "ground_truth_rank": int(label.ground_truth_rank),
            "label_confident": bool(label.label_confident),
            "fidelity_standard_error": float(label.fidelity_standard_error),
        })

    table = pd.DataFrame(rows)
    missing = [column for column in FEATURE_COLUMNS if column not in table]
    if missing:
        raise ValueError(f"Feature table is missing columns: {missing}")
    if table[list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("Feature table contains NaN")
    return table.sort_values(["circuit_id", "ground_truth_rank"]).reset_index(drop=True)


def write_feature_table(benchmark_dir: str | Path = "data/benchmark") -> Path:
    root = Path(benchmark_dir)
    table = build_feature_table(root)
    path = root / "features.csv"
    table.to_csv(path, index=False)
    return path


def model_features(table: pd.DataFrame, columns=FEATURE_COLUMNS) -> np.ndarray:
    """Numeric matrix in a fixed column order, with infinities clipped."""
    matrix = table[list(columns)].to_numpy(dtype=float)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
