from pathlib import Path
import pandas as pd

from src.circuits.dataset import build_circuit_dataset


def extract_features(item):
    """Extract structural features from one quantum circuit."""

    qc = item["circuit"]
    counts = qc.count_ops()

    single_qubit_gates = 0
    two_qubit_gates = 0
    entangling_gate_count = 0

    for gate, count in counts.items():
        if gate == "measure" or gate == "barrier":
            continue

        if gate in ("cx", "cz", "ecr", "cp", "swap", "rzz", "rxx"):
            entangling_gate_count += count

        if gate == "cx" or gate == "cz" or gate == "ecr" or gate == "cp" or gate == "swap" or gate == "rzz" or gate == "rxx":
            two_qubit_gates += count
        else:
            single_qubit_gates += count

    total_gates = single_qubit_gates + two_qubit_gates

    two_qubit_ratio = (
        two_qubit_gates / total_gates if total_gates > 0 else 0
    )

    return {
        "circuit_id": item["circuit_id"],
        "circuit_type": item["circuit_type"],
        "num_qubits": qc.num_qubits,
        "depth": qc.depth(),
        "requested_depth": item["requested_depth"],
        "num_gates": total_gates,
        "single_qubit_gates": single_qubit_gates,
        "two_qubit_gates": two_qubit_gates,
        "two_qubit_ratio": two_qubit_ratio,
        "entangling_gate_count": entangling_gate_count,
        "h_count": counts.get("h", 0),
        "cx_count": counts.get("cx", 0),
        "cp_count": counts.get("cp", 0),
        "swap_count": counts.get("swap", 0),
        "gate_composition": str(dict(counts)),
        "random_seed": item["random_seed"],
    }


def main():
    project_root = Path(__file__).resolve().parents[2]
    output_path = project_root / "data" / "circuits" / "circuit_features.csv"

    circuits = build_circuit_dataset()

    features = [
        extract_features(item)
        for item in circuits
    ]

    df = pd.DataFrame(features)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("Feature extraction completed!")
    print(f"Total circuits: {len(df)}")
    print(f"Output file: {output_path}")
    print("\nCircuit types:")
    print(df["circuit_type"].value_counts())
    print("\nFeature preview:")
    print(df.head())


if __name__ == "__main__":
    main()
