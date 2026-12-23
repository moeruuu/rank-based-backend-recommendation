"""Backend recommender (prototype of M5), built on the benchmark of ``src.benchmark``.

Flow: circuit -> transpile for each real backend -> the same feature row as the benchmark
(``src.benchmark.features``) -> Model C (random forest) and the physics models -> ranking ->
confidence. The forest is trained on every pair of ``data/benchmark/features.csv``
(28 devices); the candidates are the four real fake backends.

Confidence is built from observable signals, none of which is a calibrated probability:

1. tree vote   - share of the forest's trees whose own top-1 equals the forest's top-1;
2. agreement   - does Model A (gate and readout success probability) pick the same backend;
3. margin      - predicted-fidelity gap between #1 and #2;
4. coverage    - qubit count / depth / two-qubit gates inside the benchmark's range.

If ``data/benchmark/recommender_confidence.csv`` exists (``scripts/calibrate_confidence.py``)
the level is also translated into the *historical* top-1 hit rate of that level on held-out
circuits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.dataset import real_backend
from src.benchmark.devices import DeviceSpec, gate_error, load_devices
from src.benchmark.features import (FEATURE_COLUMNS, calibration_baseline_score, device_features)
from src.benchmark.physics import gate_success, layer_quality, readout_success
from src.models.model_c import RandomForestRanker, from_target

MAX_QUBITS = 5
MIN_QUBITS = 2


class CircuitError(ValueError):
    """The user circuit cannot be handled (too many qubits, unreadable QASM, ...)."""


# ------------------------------------------------------------------ one worker thread
# Qiskit 2.6.1's Rust circuit core segfaulted on Python 3.13 when circuits were created from the
# short-lived script threads that Streamlit starts on every rerun. All Qiskit work of the web
# app goes through one long-lived thread.
_WORKER = None


def run_in_worker(fn, *args, **kwargs):
    global _WORKER
    from concurrent.futures import ThreadPoolExecutor
    if _WORKER is None:
        _WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qiskit-worker")
    return _WORKER.submit(fn, *args, **kwargs).result()


# ------------------------------------------------------------------ circuit input
def validate_circuit(circuit):
    clean = circuit.remove_final_measurements(inplace=False)
    if clean.num_qubits > MAX_QUBITS:
        raise CircuitError(f"Mạch có {clean.num_qubits} qubit, các backend hiện có chỉ {MAX_QUBITS} qubit.")
    if clean.num_qubits < MIN_QUBITS:
        raise CircuitError("Cần ít nhất 2 qubit.")
    ops = [inst.operation for inst in clean.data]
    if not any(op.name != "barrier" for op in ops):
        raise CircuitError("Mạch không có cổng nào.")
    if any(op.name in ("measure", "reset") or getattr(op, "condition", None) is not None for op in ops):
        raise CircuitError("Mạch chứa phép đo giữa mạch / reset / điều kiện cổng, chưa được hỗ trợ.")
    return clean


def parse_circuit(text: str):
    """OpenQASM 2 or 3 text -> QuantumCircuit (final measurements are dropped, they are re-added)."""
    from qiskit import qasm2, qasm3
    text = text.strip()
    if not text:
        raise CircuitError("Chưa có mạch (OpenQASM trống).")
    errors = []
    # LEGACY_CUSTOM_INSTRUCTIONS: qelib1.inc as Qiskit itself writes it (sx, cp, cu, rzz, ... ), which the
    # strict OpenQASM 2 spec library lacks; without it text exported by qasm2.dumps may not read back.
    loaders = (
        lambda t: qasm2.loads(t, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS),
        qasm3.loads,
    )
    for loader in loaders:
        try:
            return validate_circuit(loader(text))
        except CircuitError:
            raise
        except Exception as exc:  # noqa: BLE001 - the loaders raise several exception types
            errors.append(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
    raise CircuitError("Không đọc được OpenQASM 2/3: " + " | ".join(errors))


SAMPLE_KINDS = ("GHZ", "QFT", "Random", "Bernstein-Vazirani", "QAOA")
# Circuit families the benchmark (and so Model C) was trained on; the others are extrapolation.
TRAINED_KINDS = ("GHZ", "QFT", "Random")
# Same secrets as src/circuits/dataset.py (BV_CONFIGS), keyed by total qubits (inputs + 1 ancilla).
DEFAULT_BV_SECRET = {2: "1", 3: "10", 4: "101", 5: "1011"}


def default_bv_secret(n: int) -> str:
    return DEFAULT_BV_SECRET.get(n, "1" * (n - 1))


def sample_circuit(kind: str, n: int, seed: int = 42, *, secret: str | None = None,
                   p: int = 1, graph: str = "ring"):
    """A sample circuit with ``n`` qubits in total.

    Bernstein-Vazirani: ``n - 1`` input qubits plus one ancilla, hidden string ``secret``
    (default as in the M1 dataset). QAOA: MaxCut on a ``graph`` ("ring" or "line") with ``p``
    layers and the fixed angles of src/benchmark/additional_circuits.py.
    """
    from src.circuits.ghz import create_ghz
    from src.circuits.qft import create_qft
    from src.circuits.random_circuit import create_random_circuit
    if kind == "GHZ":
        return validate_circuit(create_ghz(n))
    if kind == "QFT":
        return validate_circuit(create_qft(n))
    if kind == "Random":
        return validate_circuit(create_random_circuit(n, 5, seed))
    if kind == "Bernstein-Vazirani":
        from src.benchmark.additional_circuits import build_bernstein_vazirani
        secret = default_bv_secret(n) if secret is None else secret.strip()
        if len(secret) != n - 1 or any(bit not in "01" for bit in secret):
            raise CircuitError(f"Chuỗi bí mật phải gồm đúng {n - 1} ký tự 0/1 (mạch {n} qubit = "
                               f"{n - 1} qubit đầu vào + 1 qubit phụ).")
        return validate_circuit(build_bernstein_vazirani(n - 1, secret))
    if kind == "QAOA":
        from src.benchmark.additional_circuits import build_qaoa_maxcut
        if graph not in ("ring", "line") or p not in (1, 2, 3):
            raise CircuitError("QAOA cần đồ thị ring hoặc line và số lớp p từ 1 đến 3.")
        return validate_circuit(build_qaoa_maxcut(n, p, graph))
    raise CircuitError(f"Mạch mẫu không hợp lệ: {kind}")


# ------------------------------------------------------------------ result objects
@dataclass
class Confidence:
    level: str                       # "Cao" | "Trung bình" | "Thấp"
    tree_vote: float
    models_agree: bool
    margin: float
    warnings: list = field(default_factory=list)
    historical_top1: float | None = None
    historical_n: int | None = None


@dataclass
class Recommendation:
    table: pd.DataFrame              # one row per backend, best first
    confidence: Confidence


def static_features(circuit) -> dict:
    """Pre-transpile counts, computed exactly like ``circuit_features.csv``."""
    one = two = 0
    for inst in circuit.data:
        op = inst.operation
        if op.name in ("barrier", "measure", "delay"):
            continue
        if op.num_qubits == 1:
            one += 1
        elif op.num_qubits == 2:
            two += 1
    return {"num_qubits": circuit.num_qubits, "depth": circuit.depth(),
            "num_gates": one + two, "single_qubit_gates": one, "two_qubit_gates": two}


def pair_features(circuit, spec: DeviceSpec) -> dict:
    """One feature row, identical to ``build_feature_table`` for the same (circuit, device)."""
    from qiskit import transpile
    static = static_features(circuit)
    backend = real_backend(spec.family)
    compiled = transpile(circuit, backend=backend, optimization_level=1, seed_transpiler=42)
    error_of = lambda gate, qubits: gate_error(spec, gate, qubits)  # noqa: E731
    success, layers = gate_success(compiled, error_of), layer_quality(compiled, error_of)
    readout = readout_success(compiled, lambda qubit: spec.readout_error[int(qubit)])
    composition = compiled.count_ops()
    row = {
        **static,
        "transpiled_depth": int(compiled.depth()),
        "transpiled_gates": int(sum(composition.values())),
        "transpiled_two_qubit_gates": int(composition.get("cx", 0)),
        **device_features(spec),
        "gate_count": int(success["gate_count"]),
        "log_success_probability": float(success["log_success_probability"]),
        "num_layers": int(layers["num_layers"]),
        "mean_layer_error": float(layers["mean_layer_error"]),
        "max_layer_error": float(layers["max_layer_error"]),
        "layer_error_std": float(layers["layer_error_std"]),
        "calibration_baseline_score": calibration_baseline_score(pd.Series(static), spec),
        "log_readout_success": float(readout["log_readout_success"]),
        "log_success_with_readout": float(success["log_success_probability"]
                                          + readout["log_readout_success"]),
    }
    return row


# ------------------------------------------------------------------ recommender
class Recommender:
    def __init__(self, benchmark_dir="data/benchmark", seed: int = 0):
        self.root = Path(benchmark_dir)
        table = pd.read_csv(self.root / "features.csv")
        self.devices = {d.name: d for d in load_devices(self.root / "devices.json")}
        self.real = [d for d in self.devices.values() if d.kind == "real"]
        self.model = RandomForestRanker(seed).fit(
            table[list(FEATURE_COLUMNS)].to_numpy(float), table["circuit_id"].to_numpy(),
            table["mean_fidelity"].to_numpy(float))
        self.range = {c: (float(table[c].min()), float(table[c].max()))
                      for c in ("num_qubits", "depth", "two_qubit_gates", "transpiled_depth")}
        path = self.root / "recommender_confidence.csv"
        self.calibration_table = pd.read_csv(path) if path.exists() else None

    def feature_frame(self, circuit) -> pd.DataFrame:
        rows = [{"backend": spec.name, **pair_features(circuit, spec)} for spec in self.real]
        return pd.DataFrame(rows)

    def recommend(self, circuit) -> Recommendation:
        circuit = validate_circuit(circuit)
        frame = self.feature_frame(circuit)
        matrix = frame[list(FEATURE_COLUMNS)].to_numpy(float)
        y = self.model.predict_y(matrix)
        votes = self.model.tree_predictions(matrix)
        best = int(np.argmin(y))
        tree_vote = float((votes.argmin(axis=1) == best).mean())
        out = pd.DataFrame({
            "backend": frame.backend, "predicted_fidelity": from_target(y),
            "model_a_score": frame.log_success_with_readout.map(np.exp),
            "uncertainty_y": votes.std(axis=0),
            "top_vote_share": [(votes.argmin(axis=1) == i).mean() for i in range(len(frame))],
            "gate_count": frame.gate_count, "two_qubit_gates": frame.transpiled_two_qubit_gates,
            "transpiled_depth": frame.transpiled_depth,
            "mean_readout_error": frame.mean_readout_error, "mean_2q_error": frame.mean_2q_error,
        })
        out["rank_model_c"] = out.predicted_fidelity.rank(ascending=False, method="first").astype(int)
        out["rank_model_a"] = out.model_a_score.rank(ascending=False, method="first").astype(int)
        out = out.sort_values("rank_model_c").reset_index(drop=True)
        agree = bool(out.loc[out.rank_model_c == 1, "rank_model_a"].iloc[0] == 1)
        margin = float(out.predicted_fidelity.iloc[0] - out.predicted_fidelity.iloc[1])
        warnings = self._warnings(frame, margin)
        level = self.level(tree_vote, agree, margin, warnings)
        conf = Confidence(level, tree_vote, agree, margin, warnings)
        if self.calibration_table is not None:
            row = self.calibration_table[self.calibration_table.level == level]
            if len(row):
                conf.historical_top1 = float(row.top1_tie_tolerant.iloc[0])
                conf.historical_n = int(row.n.iloc[0])
        return Recommendation(out, conf)

    def _warnings(self, frame, margin) -> list:
        warnings = []
        lo, hi = self.range["num_qubits"]
        n = int(frame.num_qubits.iloc[0])
        if not lo <= n <= hi:
            warnings.append(f"Mạch {n} qubit nằm ngoài vùng huấn luyện ({int(lo)}–{int(hi)} qubit).")
        for column, label in (("depth", "Độ sâu"), ("two_qubit_gates", "Số cổng 2 qubit"),
                              ("transpiled_depth", "Độ sâu sau biên dịch")):
            top = self.range[column][1]
            if float(frame[column].max()) > top:
                warnings.append(f"{label} ({int(frame[column].max())}) vượt vùng huấn luyện "
                                f"(tối đa {int(top)}): dự đoán là ngoại suy.")
        if margin < 0.01:
            warnings.append("Hai backend đầu chênh dưới 1% độ trung thực dự đoán: gần như hòa.")
        return warnings

    @staticmethod
    def level(tree_vote: float, agree: bool, margin: float, warnings: list) -> str:
        if warnings:
            return "Thấp" if (tree_vote < 0.6 or not agree) else "Trung bình"
        if tree_vote >= 0.7 and agree and margin >= 0.03:
            return "Cao"
        if tree_vote >= 0.5:
            return "Trung bình"
        return "Thấp"

    def verify_with_simulation(self, circuit, shots: int = 4096, seed: int = 42) -> pd.DataFrame:
        """Noisy Aer run of the circuit on each real backend (same protocol as the benchmark labels)."""
        from qiskit import transpile
        from qiskit_aer import AerSimulator
        from src.simulation.noise import (distribution_fidelity, ideal_probabilities,
                                          observed_probabilities)
        circuit = validate_circuit(circuit)
        ideal = ideal_probabilities(circuit)
        measured = circuit.copy()
        measured.measure_all()
        rows = []
        for spec in self.real:
            backend = real_backend(spec.family)
            compiled = transpile(measured, backend=backend, optimization_level=1, seed_transpiler=42)
            counts = AerSimulator.from_backend(backend).run(
                compiled, shots=shots, seed_simulator=seed).result().get_counts()
            rows.append({"backend": spec.name, "simulated_fidelity": distribution_fidelity(
                ideal, observed_probabilities(counts, circuit.num_qubits))})
        return pd.DataFrame(rows).sort_values("simulated_fidelity", ascending=False).reset_index(drop=True)
