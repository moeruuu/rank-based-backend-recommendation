
from qiskit import QuantumCircuit



def build_bernstein_vazirani(n_input: int, secret: str):
    """
    Create a Bernstein-Vazirani circuit.

    n_input: number of input qubits
    secret: hidden binary string, e.g. '101'
    """

    if len(secret) != n_input:
        raise ValueError("secret length must equal n_input")

    if any(bit not in "01" for bit in secret):
        raise ValueError("secret must contain only 0 and 1")

    # n input qubits + 1 ancilla qubit
    qc = QuantumCircuit(n_input + 1)

    ancilla = n_input

    # Prepare ancilla in |1>
    qc.x(ancilla)

    # Hadamard on all qubits
    qc.h(range(n_input + 1))

    # Oracle: apply CNOT for each secret bit equal to 1
    for i, bit in enumerate(secret):
        if bit == "1":
            qc.cx(i, ancilla)

    # Final Hadamard on input qubits
    qc.h(range(n_input))

    qc.name = f"BV_n{n_input}_s{secret}"

    return qc


def build_qaoa_maxcut(n_qubits: int, p: int, graph_type="ring"):
    """
    Create a QAOA circuit for the MaxCut problem.

    n_qubits: number of graph vertices / qubits
    p: number of QAOA layers
    graph_type: 'ring' or 'line'
    """

    if n_qubits < 2:
        raise ValueError("n_qubits must be at least 2")

    if p < 1:
        raise ValueError("p must be at least 1")

    if graph_type == "ring":
        edges = [
            (i, (i + 1) % n_qubits)
            for i in range(n_qubits)
        ]

    elif graph_type == "line":
        edges = [
            (i, i + 1)
            for i in range(n_qubits - 1)
        ]

    else:
        raise ValueError("graph_type must be 'ring' or 'line'")

    qc = QuantumCircuit(n_qubits)

    # Initial superposition
    qc.h(range(n_qubits))

    # Fixed parameters for reproducible benchmark circuits.
    # These are illustrative values, not optimized QAOA parameters.
    gamma_values = [0.35, 0.55, 0.75]
    beta_values = [0.20, 0.35, 0.50]

    for layer in range(p):

        gamma = gamma_values[layer % len(gamma_values)]
        beta = beta_values[layer % len(beta_values)]

        # Cost Hamiltonian: MaxCut edges
        for u, v in edges:
            qc.rzz(gamma, u, v)

        # Mixer Hamiltonian
        for qubit in range(n_qubits):
            qc.rx(2 * beta, qubit)

    qc.name = f"QAOA_{graph_type}_n{n_qubits}_p{p}"

    return qc
