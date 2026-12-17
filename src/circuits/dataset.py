
from src.circuits.ghz import create_ghz
from src.circuits.qft import create_qft
from src.circuits.random_circuit import create_random_circuit


# Cau hinh bo du lieu
GHZ_QUBITS = [3, 4, 5]
QFT_QUBITS = [3, 4, 5]

RANDOM_QUBITS = [3, 4, 5]
RANDOM_DEPTHS = [3, 5, 8]
RANDOM_SEEDS = [42, 100, 202, 303, 404]


def build_circuit_dataset():
    """
    Tao danh sach circuits dung chung cho:
    - save_circuits.py
    - extract_features.py
    """

    circuits = []

    # 1. GHZ circuits
    for n in GHZ_QUBITS:
        qc = create_ghz(n)

        circuits.append({
            "circuit_id": f"ghz_n{n}",
            "circuit_type": "ghz",
            "num_qubits": n,
            "requested_depth": None,
            "random_seed": None,
            "circuit": qc,
        })

    # 2. QFT circuits
    for n in QFT_QUBITS:
        qc = create_qft(n)

        circuits.append({
            "circuit_id": f"qft_n{n}",
            "circuit_type": "qft",
            "num_qubits": n,
            "requested_depth": None,
            "random_seed": None,
            "circuit": qc,
        })

    # 3. Random circuits
    for n in RANDOM_QUBITS:
        for depth in RANDOM_DEPTHS:
            for seed in RANDOM_SEEDS:
                qc = create_random_circuit(
                    n=n,
                    depth=depth,
                    seed=seed,
                )

                circuits.append({
                    "circuit_id": f"random_n{n}_d{depth}_s{seed}",
                    "circuit_type": "random",
                    "num_qubits": n,
                    "requested_depth": depth,
                    "random_seed": seed,
                    "circuit": qc,
                })

    return circuits
