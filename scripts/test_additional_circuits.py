
import sys
from pathlib import Path

# Add project root to Python module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark.additional_circuits import (
    build_bernstein_vazirani,
    build_qaoa_maxcut,
)


print("BERNSTEIN-Vazirani")

bv_configs = [
    (2, "10"),
    (3, "101"),
    (4, "1011"),
    (5, "11001"),
]

for n, secret in bv_configs:
    qc = build_bernstein_vazirani(n, secret)

    print(
        qc.name,
        "| Qubits:", qc.num_qubits,
        "| Depth:", qc.depth(),
        "| Gates:", qc.count_ops()
    )


print("\nQAOA MAXCUT")

qaoa_configs = [
    (3, 1, "ring"),
    (3, 2, "ring"),
    (4, 1, "ring"),
    (4, 2, "line"),
    (5, 2, "ring"),
    (5, 3, "line"),
]

for n, p, graph in qaoa_configs:
    qc = build_qaoa_maxcut(n, p, graph)

    print(
        qc.name,
        "| Qubits:", qc.num_qubits,
        "| Depth:", qc.depth(),
        "| Gates:", qc.count_ops()
    )
