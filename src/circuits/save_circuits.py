
from pathlib import Path

from qiskit import qpy

from src.circuits.dataset import build_circuit_dataset


def main():
    # Xac dinh thu muc goc cua project
    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "data" / "circuits"

    # Tao thu muc neu chua ton tai
    output_dir.mkdir(parents=True, exist_ok=True)

    # Lay danh sach circuits tu dataset.py
    circuits = build_circuit_dataset()

    # Luu tung circuit thanh file QPY
    for item in circuits:
        circuit_id = item["circuit_id"]
        circuit = item["circuit"]

        output_path = output_dir / f"{circuit_id}.qpy"

        with output_path.open("wb") as file:
            qpy.dump(circuit, file)

        print(f"Saved: {output_path.name}")

    print("\nDataset export completed!")
    print(f"Total circuits: {len(circuits)}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
