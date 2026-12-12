
import ast
import json
from pathlib import Path

import pandas as pd
from qiskit import qpy

from src.benchmark.physics import layer_quality


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GATE_FILE = PROJECT_ROOT / "data/calibration/gate_calibration.csv"
TRANSPILED_DIR = PROJECT_ROOT / "data/transpiled"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

OUTPUT_FILE = OUTPUT_DIR / "model_b_scores.csv"


def load_gate_calibration():
    df = pd.read_csv(GATE_FILE)

    calibration = {}

    for _, row in df.iterrows():
        qubits = tuple(json.loads(row["qubits"]))

        key = (
            row["backend_name"],
            row["gate_name"],
            qubits
        )

        error = float(row["gate_error"])

        if not 0 <= error < 1:
            raise ValueError(
                f"Invalid gate error: {key}, error={error}"
            )

        calibration[key] = error

    return calibration


def load_transpiled_circuits():
    circuit_files = sorted(TRANSPILED_DIR.glob("*.qpy"))

    if not circuit_files:
        raise FileNotFoundError(
            f"No QPY files found in {TRANSPILED_DIR}"
        )

    circuits = {}

    for file_path in circuit_files:
        circuit_id, backend_name = file_path.stem.rsplit("__", 1)

        with open(file_path, "rb") as file:
            loaded = qpy.load(file)

        if len(loaded) != 1:
            raise ValueError(
                f"Expected one circuit in {file_path}"
            )

        circuits[(circuit_id, backend_name)] = loaded[0]

    return circuits


def calculate_layer_error(circuit, backend_name, calibration):
    """Layer-aware quality; the maths lives in src/benchmark/physics.py."""

    def error_of(gate_name, physical_qubits):
        key = (backend_name, gate_name, physical_qubits)
        if key not in calibration:
            raise KeyError(f"Missing calibration: {key}")
        return calibration[key]

    return layer_quality(circuit, error_of)


def main():
    print("========== MODEL B STARTED ==========")

    calibration = load_gate_calibration()
    circuits = load_transpiled_circuits()

    print("Calibration records:", len(calibration))
    print("Transpiled circuits:", len(circuits))

    results = []

    for (circuit_id, backend_name), circuit in circuits.items():

        score = calculate_layer_error(
            circuit,
            backend_name,
            calibration
        )

        results.append({
            "circuit_id": circuit_id,
            "backend_name": backend_name,
            "num_layers": score["num_layers"],
            "total_gates": score["total_gates"],
            "mean_layer_error": score["mean_layer_error"],
            "mean_layer_success": score["mean_layer_success"],
            "max_layer_error": score["max_layer_error"],
            "layer_error_std": score["layer_error_std"]
        })

        print(
            f"{circuit_id:15s} | "
            f"{backend_name:12s} | "
            f"Mean layer success: "
            f"{score['mean_layer_success']:.8f}"
        )

    df = pd.DataFrame(results)

    df["rank"] = (
        df.groupby("circuit_id")["mean_layer_success"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    df = df.sort_values(["circuit_id", "rank"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== MODEL B SUMMARY ==========")
    print("Total predictions:", len(df))
    print("Unique circuits:", df["circuit_id"].nunique())
    print("Unique backends:", df["backend_name"].nunique())

    for circuit_id, group in df.groupby("circuit_id"):
        print(f"\n{circuit_id}")
        print(
            group[
                [
                    "backend_name",
                    "mean_layer_success",
                    "mean_layer_error",
                    "rank"
                ]
            ].to_string(index=False)
        )

    print("\nCSV saved to:", OUTPUT_FILE)
    print("Model B completed successfully!")


if __name__ == "__main__":
    main()
