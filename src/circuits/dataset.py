
from src.circuits.ghz import create_ghz
from src.circuits.qft import create_qft
from src.circuits.random_circuit import create_random_circuit

from src.benchmark.additional_circuits import (
    build_bernstein_vazirani,
    build_qaoa_maxcut,
)


# ============================================================
# 1. Existing circuit configurations
# ============================================================

GHZ_QUBITS = [3, 4, 5]
QFT_QUBITS = [3, 4, 5]

RANDOM_QUBITS = [3, 4, 5]
RANDOM_DEPTHS = [3, 5, 8]
RANDOM_SEEDS = [42, 100, 202, 303, 404]


# ============================================================
# 2. New circuit configurations
# ============================================================

# BV total qubits = input qubits + 1 ancilla.
# Keep maximum input size at 4 for 5-qubit backends.
BV_CONFIGS = [
    (2, "10"),
    (3, "101"),
    (4, "1011"),
]

# (number of qubits, p, graph_type)
QAOA_CONFIGS = [
    (3, 1, "ring"),
    (3, 2, "ring"),
    (4, 1, "ring"),
    (4, 2, "line"),
    (5, 2, "ring"),
    (5, 3, "line"),
]


# ============================================================
# 3. Build complete circuit dataset
# ============================================================

def build_circuit_dataset():
    """
    Create all circuits used by the project pipeline:
    GHZ, QFT, Random, Bernstein-Vazirani and QAOA.
    """

    circuits = []

    # --------------------------------------------------------
    # GHZ circuits
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # QFT circuits
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Random circuits
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Bernstein-Vazirani circuits
    # --------------------------------------------------------

    for n_input, secret in BV_CONFIGS:
        qc = build_bernstein_vazirani(
            n_input=n_input,
            secret=secret,
        )

        circuits.append({
            "circuit_id": f"bv_n{n_input}_s{secret}",
            "circuit_type": "bernstein_vazirani",
            "num_qubits": qc.num_qubits,
            "requested_depth": None,
            "random_seed": None,
            "circuit": qc,
        })

    # --------------------------------------------------------
    # QAOA MaxCut circuits
    # --------------------------------------------------------

    for n, p, graph_type in QAOA_CONFIGS:
        qc = build_qaoa_maxcut(
            n_qubits=n,
            p=p,
            graph_type=graph_type,
        )

        circuits.append({
            "circuit_id": f"qaoa_{graph_type}_n{n}_p{p}",
            "circuit_type": "qaoa",
            "num_qubits": qc.num_qubits,
            "requested_depth": None,
            "random_seed": None,
            "circuit": qc,
        })

    return circuits
