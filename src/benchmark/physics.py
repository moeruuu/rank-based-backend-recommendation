"""Physics-based scores shared by Model A, Model B and the benchmark features.

One implementation, three consumers: the two model scripts, the benchmark feature
table, and the token sequences a learned ranker will read later. Every function
takes ``error_of(gate_name, qubits) -> float`` so the same code runs from a
calibration dict keyed by backend (the scripts) or straight from a device spec
(the benchmark dataset).
"""
from __future__ import annotations

import math
import statistics
from typing import Callable, Sequence

IGNORED_GATES = {"barrier", "measure", "delay"}

ErrorOf = Callable[[str, tuple[int, ...]], float]


def _validated(error: float, gate_name: str, qubits: Sequence[int]) -> float:
    if not 0 <= error < 1:
        raise ValueError(f"Invalid gate error: {gate_name} on {list(qubits)} = {error}")
    return error


def _physical_qubits(circuit, instruction) -> tuple[int, ...]:
    """Logical index of each qubit, independent of the layout the transpiler chose."""
    return tuple(circuit.find_bit(bit).index for bit in instruction.qubits)


def gate_success(circuit, error_of: ErrorOf) -> dict:
    """Model A: probability that every considered gate succeeds, accumulated in log space."""
    log_probability = 0.0
    gate_count = 0
    for instruction in circuit.data:
        gate_name = instruction.operation.name
        if gate_name in IGNORED_GATES:
            continue
        qubits = _physical_qubits(circuit, instruction)
        log_probability += math.log1p(-_validated(error_of(gate_name, qubits), gate_name, qubits))
        gate_count += 1
    return {
        "gate_count": gate_count,
        "log_success_probability": log_probability,
        "success_probability": math.exp(log_probability),
    }


ReadoutOf = Callable[[int], float]


def measured_qubits(circuit) -> tuple[int, ...]:
    """Physical qubits that get measured when the circuit runs.

    * explicit ``measure`` instructions win;
    * otherwise a transpiled circuit is measured on the physical qubits that hold its
      logical qubits at the end (``measure_all`` before transpiling, as the benchmark
      and noise simulation do, lands on the same qubits in 167 of 168 benchmark pairs);
    * an untranspiled circuit falls back to every qubit a gate touches.
    """
    explicit = sorted({circuit.find_bit(bit).index for instruction in circuit.data
                       if instruction.operation.name == "measure" for bit in instruction.qubits})
    if explicit:
        return tuple(explicit)
    if getattr(circuit, "layout", None) is not None:
        return tuple(sorted(circuit.layout.final_index_layout(filter_ancillas=True)))
    touched = sorted({circuit.find_bit(bit).index for instruction in circuit.data
                      if instruction.operation.name not in IGNORED_GATES for bit in instruction.qubits})
    return tuple(touched) if touched else tuple(range(circuit.num_qubits))


def readout_success(circuit, readout_of: ReadoutOf, qubits: Sequence[int] | None = None) -> dict:
    """Probability that every measured qubit is read correctly: prod(1 - readout_error)."""
    measured = measured_qubits(circuit) if qubits is None else tuple(int(q) for q in qubits)
    log_probability = 0.0
    for qubit in measured:
        error = float(readout_of(qubit))
        if not 0 <= error < 1:
            raise ValueError(f"Invalid readout error: qubit {qubit} = {error}")
        log_probability += math.log1p(-error)
    return {
        "measured_qubits": measured,
        "log_readout_success": log_probability,
        "readout_success": math.exp(log_probability),
    }


def gate_readout_success(circuit, error_of: ErrorOf, readout_of: ReadoutOf,
                         qubits: Sequence[int] | None = None) -> dict:
    """Model A with readout: P = prod(1 - gate_error) * prod over measured qubits (1 - readout_error).

    ``gate_success`` stays gate-only so the benchmark features (and every model trained
    on them) are unchanged; this is the score the Model A script now ranks by.
    """
    gates = gate_success(circuit, error_of)
    readout = readout_success(circuit, readout_of, qubits)
    total = gates["log_success_probability"] + readout["log_readout_success"]
    return {
        **gates,
        **readout,
        "log_total_success_probability": total,
        "total_success_probability": math.exp(total),
    }


def layers(circuit, error_of: ErrorOf) -> list[dict]:
    """Per-layer gate errors of the transpiled circuit, in DAG order."""
    from qiskit.converters import circuit_to_dag

    dag = circuit_to_dag(circuit)
    result = []
    for layer_index, layer in enumerate(dag.layers()):
        errors = []
        for node in layer["graph"].op_nodes():
            if node.name in IGNORED_GATES:
                continue
            qubits = tuple(circuit.find_bit(qubit).index for qubit in node.qargs)
            errors.append(_validated(error_of(node.name, qubits), node.name, qubits))
        if not errors:
            continue
        layer_success = math.prod(1.0 - error for error in errors)
        result.append({
            "layer_index": layer_index,
            "gate_count": len(errors),
            "layer_error": 1.0 - layer_success,
            "layer_success": layer_success,
        })
    if not result:
        raise ValueError(f"No valid gates found in {circuit.name}")
    return result


def layer_quality(circuit, error_of: ErrorOf) -> dict:
    """Model B: average layer-level quality (EPLG-inspired), plus its spread."""
    per_layer = layers(circuit, error_of)
    layer_errors = [item["layer_error"] for item in per_layer]
    mean_layer_error = sum(layer_errors) / len(layer_errors)
    return {
        "num_layers": len(per_layer),
        "total_gates": sum(item["gate_count"] for item in per_layer),
        "mean_layer_error": mean_layer_error,
        "mean_layer_success": 1.0 - mean_layer_error,
        "max_layer_error": max(layer_errors),
        "layer_error_std": statistics.pstdev(layer_errors),
    }


def layer_tokens(circuit, error_of: ErrorOf) -> list[dict]:
    """Per-layer vectors for sequence models: gate mix, size and worst error in the layer.

    Layers of a transpiled circuit run in parallel, so a token describes a whole
    layer rather than a step in a time series - a distinction the LSTM/Transformer
    comparison has to state explicitly.
    """
    from qiskit.converters import circuit_to_dag

    dag = circuit_to_dag(circuit)
    tokens = []
    for layer in dag.layers():
        names: list[str] = []
        errors: list[float] = []
        qubits_touched: set[int] = set()
        for node in layer["graph"].op_nodes():
            if node.name in IGNORED_GATES:
                continue
            qubits = tuple(circuit.find_bit(qubit).index for qubit in node.qargs)
            names.append(node.name)
            errors.append(_validated(error_of(node.name, qubits), node.name, qubits))
            qubits_touched.update(qubits)
        if not errors:
            continue
        tokens.append({
            "num_gates": len(errors),
            "num_qubits_touched": len(qubits_touched),
            "two_qubit_gates": sum(1 for name in names if name == "cx"),
            "mean_error": sum(errors) / len(errors),
            "max_error": max(errors),
            "layer_error": 1.0 - math.prod(1.0 - error for error in errors),
            "gate_names": names,
        })
    return tokens
