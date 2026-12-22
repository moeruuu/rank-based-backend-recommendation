
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from qiskit import qpy

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Allow the documented `python src/models/model_a.py` as well as `python -m src.models.model_a`.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark.physics import gate_readout_success, gate_success

GATE_FILE = PROJECT_ROOT / "data/calibration/gate_calibration.csv"
QUBIT_FILE = PROJECT_ROOT / "data/calibration/qubit_calibration.csv"
TRANSPILED_DIR = PROJECT_ROOT / "data/transpiled"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "model_a_scores.csv"


# ==========================================
# 2. LOAD CALIBRATION DATA
# ==========================================

def load_gate_calibration(gate_file=GATE_FILE):

    df = pd.read_csv(gate_file)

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
                f"Invalid gate error: {key} = {error}"
            )

        calibration[key] = error

    return calibration


def load_readout_calibration(qubit_file=QUBIT_FILE):
    """(backend_name, qubit) -> readout error, from qubit_calibration.csv."""
    df = pd.read_csv(qubit_file)
    readout = {}
    for _, row in df.iterrows():
        error = float(row["readout_error"])
        if not 0 <= error < 1:
            raise ValueError(f"Invalid readout error: {row['backend_name']} q{row['qubit']} = {error}")
        readout[(row["backend_name"], int(row["qubit"]))] = error
    return readout


# ==========================================
# 3. CALCULATE MODEL A SCORE
# ==========================================

def calculate_success_probability(
    circuit,
    backend_name,
    calibration
):
    """Gate-level success probability; the maths lives in src/benchmark/physics.py."""

    def error_of(gate_name, physical_qubits):
        key = (backend_name, gate_name, physical_qubits)
        if key not in calibration:
            raise KeyError(f"Missing calibration: {key}")
        return calibration[key]

    return gate_success(circuit, error_of)


def calculate_total_success_probability(circuit, backend_name, calibration, readout):
    """Gate success times readout success of the measured physical qubits.

    P_A = prod(1 - gate_error) * prod over measured qubits (1 - readout_error).
    The measured qubits are those holding the logical qubits after transpilation
    (see ``measured_qubits`` in src/benchmark/physics.py).
    """

    def error_of(gate_name, physical_qubits):
        key = (backend_name, gate_name, physical_qubits)
        if key not in calibration:
            raise KeyError(f"Missing calibration: {key}")
        return calibration[key]

    def readout_of(qubit):
        key = (backend_name, int(qubit))
        if key not in readout:
            raise KeyError(f"Missing readout calibration: {key}")
        return readout[key]

    return gate_readout_success(circuit, error_of, readout_of)


# ==========================================
# 4. LOAD TRANSPILED CIRCUITS
# ==========================================

def load_transpiled_circuits(directory=TRANSPILED_DIR):

    directory = Path(directory)

    circuit_files = sorted(
        directory.glob("*.qpy")
    )

    if not circuit_files:
        raise FileNotFoundError(
            f"No QPY files found in {directory}"
        )

    circuits = {}

    for file_path in circuit_files:

        with open(file_path, "rb") as file:
            loaded_circuits = qpy.load(file)

        if len(loaded_circuits) != 1:
            raise ValueError(
                f"Expected one circuit in {file_path}"
            )

        circuit = loaded_circuits[0]

        circuit_id, backend_name = (
            file_path.stem.rsplit("__", 1)
        )

        circuits[(circuit_id, backend_name)] = circuit

    return circuits


# ==========================================
# 5. RUN MODEL A
# ==========================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Model A: gate-level success probability")
    parser.add_argument("--gate-file", default=str(GATE_FILE))
    parser.add_argument("--qubit-file", default=str(QUBIT_FILE))
    parser.add_argument("--transpiled-dir", default=str(TRANSPILED_DIR))
    parser.add_argument("--gate-only", action="store_true",
                        help="rank by gate success only (the Model A of 11/2026, without readout)")
    parser.add_argument("--output", default=str(OUTPUT_FILE))
    return parser.parse_args(argv)


def main(argv=None):

    args = parse_args(argv)

    print("========== MODEL A STARTED ==========")

    calibration = load_gate_calibration(args.gate_file)
    readout = load_readout_calibration(args.qubit_file)
    circuits = load_transpiled_circuits(args.transpiled_dir)

    print("Calibration records:", len(calibration))
    print("Transpiled circuits:", len(circuits))

    results = []

    for (circuit_id, backend_name), circuit in circuits.items():

        score = calculate_total_success_probability(
            circuit,
            backend_name,
            calibration,
            readout
        )

        row = {
            "circuit_id": circuit_id,
            "backend_name": backend_name,
            "gate_count": score["gate_count"],
            "log_success_probability":
                score["log_success_probability"],
            "success_probability":
                score["success_probability"],
            "measured_qubits": json.dumps(list(score["measured_qubits"])),
            "log_readout_success": score["log_readout_success"],
            "readout_success": score["readout_success"],
            "log_total_success_probability":
                score["log_total_success_probability"],
            "total_success_probability":
                score["total_success_probability"]
        }

        results.append(row)

        print(
            f"{circuit_id:15s} | "
            f"{backend_name:12s} | "
            f"Gate: {score['success_probability']:.6f} | "
            f"Gate+readout: {score['total_success_probability']:.6f}"
        )

    # ======================================
    # 6. SAVE SCORES AND RANK BACKENDS
    # ======================================

    df = pd.DataFrame(results)

    # rank = gate + readout (default); rank_gate_only keeps the old ordering for comparison
    df["rank_gate_only"] = (
        df.groupby("circuit_id")["success_probability"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    ranking_column = "success_probability" if args.gate_only else "total_success_probability"
    df["rank"] = (
        df.groupby("circuit_id")[ranking_column]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    df = df.sort_values(
        ["circuit_id", "rank"]
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print("\n========== MODEL A SUMMARY ==========")
    print("Total predictions:", len(df))
    print("Unique circuits:", df["circuit_id"].nunique())
    print("Unique backends:", df["backend_name"].nunique())

    print("\nRanking preview:")

    for circuit_id, group in df.groupby("circuit_id"):

        print(f"\n{circuit_id}")

        print(
            group[
                [
                    "backend_name",
                    "success_probability",
                    "total_success_probability",
                    "rank_gate_only",
                    "rank"
                ]
            ].to_string(index=False)
        )

    print("\nCSV saved to:", args.output)
    print("\nModel A completed successfully!")


if __name__ == "__main__":
    main()
