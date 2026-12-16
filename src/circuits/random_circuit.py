
from qiskit.circuit.random import random_circuit


def create_random_circuit(n, depth, seed):
    if n < 1 or n > 5:
        raise ValueError("Number of qubits must be between 1 and 5.")

    if depth < 1:
        raise ValueError("Circuit depth must be positive.")

    return random_circuit(
        num_qubits=n,
        depth=depth,
        max_operands=2,
        measure=False,
        seed=seed
    )

if __name__ == "__main__":

    circuit = create_random_circuit(
        n=3,
        depth=5,
        seed=42
    )

    print("\nRANDOM CIRCUIT")
    print(circuit.draw())

    print("Number of qubits:", circuit.num_qubits)
    print("Circuit depth:", circuit.depth())
    print("Gate counts:", circuit.count_ops())
