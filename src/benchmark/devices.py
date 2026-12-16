"""Synthetic device zoo for the benchmark dataset.

The repository only has calibration for four real 5-qubit fake backends, so every
circuit can be ranked against four candidates at most - and a four-item ranking
carries almost no resolution. A synthetic device is a perturbed copy of one of
those four: same topology, same basis gates, different noise parameters.

Two kinds of device are produced, and they are simulated differently on purpose:

* ``real`` - the four fake backends, simulated with ``AerSimulator.from_backend``
  exactly as ``src/simulation/noise.py`` already does, so the existing 40-pair
  dataset stays directly comparable.
* ``synthetic`` - simulated from an explicit depolarizing noise model built here.

Self-consistency contract for synthetic devices: the gate error written to
``gate_calibration.csv`` **is** the depolarizing probability used by the noise
model. Models read those numbers as features and the simulator turns the same
numbers into the label, so the two can never drift apart. ``t1``/``t2`` are
recorded for feature completeness but are not simulated - that is stated again
in ``docs/benchmark-protocol.md`` so nobody reads them as a physical claim.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd

REAL_FAMILIES = ("fake_manila", "fake_lima", "fake_belem", "fake_athens")

# Perturbation ranges, all log-uniform. A device may end up several times better
# or worse than the backend it came from, but never at a physically absurd level.
GLOBAL_QUALITY_RANGE = (0.5, 2.0)
LOCAL_FACTOR_RANGE = (0.7, 1.4)
COHERENCE_RANGE = (0.6, 1.5)
ONE_QUBIT_ERROR_BOUNDS = (1e-5, 5e-3)
TWO_QUBIT_ERROR_BOUNDS = (5e-4, 5e-2)
READOUT_ERROR_BOUNDS = (1e-4, 5e-2)

# Fraction of a two-qubit gate error modelled as an always-on ZZ interaction between
# the gate's own qubits. Real hardware has neighbour crosstalk on top of this, which
# Aer cannot express (an error cannot depend on what a neighbouring qubit is doing),
# so that part stays unmodelled and is stated in docs/benchmark-dataset.md.
CROSSTALK_ZZ_FRACTION = 0.10
NOISE_MODELS = ("depolarizing", "relaxation")

# Gates the calibration table reports, mirroring data/calibration/gate_calibration.csv.
ONE_QUBIT_GATES = ("sx", "x")
VIRTUAL_GATES = ("id", "rz")


def pair_key(a: int, b: int) -> str:
    return f"{int(a)}-{int(b)}"


def parse_pair(key: str) -> tuple[int, int]:
    left, right = str(key).split("-")
    return int(left), int(right)


@dataclass(frozen=True)
class DeviceSpec:
    """Everything needed to build a calibration table and an Aer noise model."""

    name: str
    family: str
    kind: str  # "real" or "synthetic"
    num_qubits: int
    coupling_map: tuple[tuple[int, int], ...]
    basis_gates: tuple[str, ...]
    duration_1q: float
    duration_2q: Mapping[str, float]
    one_qubit_error: Mapping[int, float]
    two_qubit_error: Mapping[str, float]
    t1: Mapping[int, float]
    t2: Mapping[int, float]
    readout_error: Mapping[int, float]
    perturb_seed: int | None = None
    noise_model: str = "depolarizing"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "kind": self.kind,
            "num_qubits": self.num_qubits,
            "coupling_map": [list(edge) for edge in self.coupling_map],
            "basis_gates": list(self.basis_gates),
            "duration_1q": self.duration_1q,
            "duration_2q": dict(self.duration_2q),
            "one_qubit_error": {str(q): float(v) for q, v in self.one_qubit_error.items()},
            "two_qubit_error": {str(k): float(v) for k, v in self.two_qubit_error.items()},
            "t1": {str(q): float(v) for q, v in self.t1.items()},
            "t2": {str(q): float(v) for q, v in self.t2.items()},
            "readout_error": {str(q): float(v) for q, v in self.readout_error.items()},
            "perturb_seed": self.perturb_seed,
            "noise_model": self.noise_model,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "DeviceSpec":
        return cls(
            name=payload["name"],
            family=payload["family"],
            kind=payload["kind"],
            num_qubits=int(payload["num_qubits"]),
            coupling_map=tuple(tuple(int(q) for q in edge) for edge in payload["coupling_map"]),
            basis_gates=tuple(payload["basis_gates"]),
            duration_1q=float(payload["duration_1q"]),
            duration_2q={str(k): float(v) for k, v in payload["duration_2q"].items()},
            one_qubit_error={int(q): float(v) for q, v in payload["one_qubit_error"].items()},
            two_qubit_error={str(k): float(v) for k, v in payload["two_qubit_error"].items()},
            t1={int(q): float(v) for q, v in payload["t1"].items()},
            t2={int(q): float(v) for q, v in payload["t2"].items()},
            readout_error={int(q): float(v) for q, v in payload["readout_error"].items()},
            perturb_seed=payload.get("perturb_seed"),
            noise_model=payload.get("noise_model", "depolarizing"),
        )


def _clip(value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return min(max(value, low), high)


def _log_uniform(rng: random.Random, low: float, high: float) -> float:
    if low <= 0 or high <= 0 or high < low:
        raise ValueError("log-uniform range must be positive and ordered")
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def load_real_devices(families: Sequence[str] = REAL_FAMILIES) -> list[DeviceSpec]:
    """Read topology, gate errors and coherence times straight from the fake backends."""
    from qiskit_ibm_runtime.fake_provider import (
        FakeAthensV2,
        FakeBelemV2,
        FakeLimaV2,
        FakeManilaV2,
    )

    classes = {
        "fake_manila": FakeManilaV2,
        "fake_lima": FakeLimaV2,
        "fake_belem": FakeBelemV2,
        "fake_athens": FakeAthensV2,
    }
    unknown = [name for name in families if name not in classes]
    if unknown:
        raise ValueError(f"Unknown device family: {unknown}")

    devices = []
    for family in families:
        backend = classes[family]()
        target = backend.target
        edges = tuple(tuple(edge) for edge in backend.coupling_map)
        one, readout, t1, t2 = {}, {}, {}, {}
        for qubit in range(backend.num_qubits):
            one[qubit] = float(target["sx"][(qubit,)].error)
            readout[qubit] = float(target["measure"][(qubit,)].error)
            properties = backend.qubit_properties(qubit)
            t1[qubit] = float(properties.t1)
            t2[qubit] = float(properties.t2)
        two, duration_2q = {}, {}
        for edge in edges:
            properties = target["cx"][edge]
            two[pair_key(*edge)] = float(properties.error)
            duration_2q[pair_key(*edge)] = float(properties.duration)
        devices.append(DeviceSpec(
            name=family,
            family=family,
            kind="real",
            num_qubits=backend.num_qubits,
            coupling_map=edges,
            basis_gates=tuple(sorted(target.operation_names)),
            duration_1q=float(target["sx"][(0,)].duration),
            duration_2q=duration_2q,
            one_qubit_error=one,
            two_qubit_error=two,
            t1=t1,
            t2=t2,
            readout_error=readout,
            perturb_seed=None,
        ))
    return devices


def synthetic_devices(real_devices: Iterable[DeviceSpec], per_family: int = 6,
                      seed: int = 0,
                      noise_model: str = "depolarizing") -> list[DeviceSpec]:
    """Perturb each real device ``per_family`` times, deterministically."""
    if per_family < 0:
        raise ValueError("per_family must be nonnegative")
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"Unknown noise model: {noise_model}; expected {list(NOISE_MODELS)}")
    devices = []
    for base in real_devices:
        if base.kind != "real":
            raise ValueError("Synthetic devices must be derived from real ones")
        for index in range(per_family):
            # Seeding per device keeps the zoo independent of iteration order.
            rng = random.Random(f"{seed}:{base.family}:{index}")
            quality = _log_uniform(rng, *GLOBAL_QUALITY_RANGE)
            one = {
                q: _clip(error * quality * _log_uniform(rng, *LOCAL_FACTOR_RANGE),
                         ONE_QUBIT_ERROR_BOUNDS)
                for q, error in base.one_qubit_error.items()
            }
            two = {
                key: _clip(error * quality * _log_uniform(rng, *LOCAL_FACTOR_RANGE),
                           TWO_QUBIT_ERROR_BOUNDS)
                for key, error in base.two_qubit_error.items()
            }
            readout = {
                q: _clip(error * quality * _log_uniform(rng, *LOCAL_FACTOR_RANGE),
                         READOUT_ERROR_BOUNDS)
                for q, error in base.readout_error.items()
            }
            t1 = {q: base.t1[q] * _log_uniform(rng, *COHERENCE_RANGE) for q in base.t1}
            t2 = {q: min(base.t2[q] * _log_uniform(rng, *COHERENCE_RANGE), 2.0 * t1[q])
                  for q in base.t2}
            devices.append(DeviceSpec(
                name=f"syn_{base.family.removeprefix('fake_')}_{index:02d}",
                family=base.family,
                kind="synthetic",
                num_qubits=base.num_qubits,
                coupling_map=base.coupling_map,
                basis_gates=base.basis_gates,
                duration_1q=base.duration_1q,
                duration_2q=dict(base.duration_2q),
                one_qubit_error=one,
                two_qubit_error=two,
                t1=t1,
                t2=t2,
                readout_error=readout,
                perturb_seed=seed,
                noise_model=noise_model,
            ))
    return devices


def build_noise_model(spec: DeviceSpec):
    """Noise model for a synthetic device.

    Two flavours, both keeping the contract "the gate error we report is the gate
    error we simulate":

    * ``depolarizing`` - gate infidelity is pure depolarizing noise.
    * ``relaxation`` - gate infidelity is split into depolarizing noise, thermal
      relaxation over the gate duration, and an always-on ZZ interaction between the
      two qubits of a cx. This is the flavour that behaves like real hardware; the
      reported gate error stays identical to a depolarizing device with the same
      numbers, so the two can be compared feature for feature.

    Real devices are simulated from their own calibration with
    ``AerSimulator.from_backend`` and must not come through here.
    """
    if spec.kind != "synthetic":
        raise ValueError(f"{spec.name} is a real device; simulate it from its backend")
    from qiskit_aer.noise import (NoiseModel, ReadoutError, depolarizing_error, pauli_error,
                                  thermal_relaxation_error)

    if spec.noise_model not in NOISE_MODELS:
        raise ValueError(f"Unknown noise model: {spec.noise_model}")
    relaxation = spec.noise_model == "relaxation"

    model = NoiseModel(basis_gates=list(spec.basis_gates))
    for qubit in range(spec.num_qubits):
        total = float(spec.one_qubit_error[qubit])
        if not relaxation:
            model.add_quantum_error(depolarizing_error(total, 1),
                                    list(ONE_QUBIT_GATES), [qubit])
            continue
        thermal = relaxation_rate(spec.duration_1q, spec.t1[qubit])
        channel = depolarizing_error(depolarizing_for(total, thermal), 1).compose(
            thermal_relaxation_error(spec.t1[qubit], spec.t2[qubit], spec.duration_1q))
        model.add_quantum_error(channel, list(ONE_QUBIT_GATES), [qubit])
    for key, probability in spec.two_qubit_error.items():
        left, right = parse_pair(key)
        if not relaxation:
            model.add_quantum_error(depolarizing_error(float(probability), 2), ["cx"],
                                    [left, right])
            continue
        duration = spec.duration_2q[key]
        thermal = 1.0 - ((1.0 - relaxation_rate(duration, spec.t1[left]))
                         * (1.0 - relaxation_rate(duration, spec.t1[right])))
        crosstalk = CROSSTALK_ZZ_FRACTION * float(probability)
        combined = 1.0 - (1.0 - thermal) * (1.0 - crosstalk)
        channel = depolarizing_error(depolarizing_for(float(probability), combined), 2)
        channel = channel.compose(
            thermal_relaxation_error(spec.t1[left], spec.t2[left], duration).tensor(
                thermal_relaxation_error(spec.t1[right], spec.t2[right], duration)))
        channel = channel.compose(pauli_error([("ZZ", crosstalk), ("II", 1.0 - crosstalk)]))
        model.add_quantum_error(channel, ["cx"], [left, right])
    for qubit in range(spec.num_qubits):
        probability = float(spec.readout_error[qubit])
        model.add_readout_error(
            ReadoutError([[1 - probability, probability], [probability, 1 - probability]]),
            [qubit])
    return model


def relaxation_rate(duration: float, t1: float) -> float:
    """Fraction of the excitation lost over ``duration``: 1 - exp(-duration / T1)."""
    if duration < 0 or t1 <= 0:
        raise ValueError("duration must be nonnegative and t1 positive")
    return 1.0 - math.exp(-duration / t1)


def depolarizing_for(total_error: float, other_error: float) -> float:
    """Depolarizing probability that completes ``other_error`` up to ``total_error``.

    Solves ``total = 1 - (1 - p)(1 - other)`` for ``p``. Keeping the composed channel
    equal to the reported gate error is what lets a relaxation device and a
    depolarizing device share the same calibration but not the same physics.
    """
    if not 0 <= total_error < 1 or not 0 <= other_error < 1:
        raise ValueError("errors must live in [0, 1)")
    remaining = (1.0 - total_error) / (1.0 - other_error)
    return min(max(1.0 - remaining, 0.0), 1.0 - 1e-12)


def gate_error(spec: DeviceSpec, gate: str, qubits: Sequence[int]) -> float:
    """Gate error as reported to the models; equals the simulated probability."""
    if gate in VIRTUAL_GATES:
        return 0.0
    if gate in ONE_QUBIT_GATES and len(qubits) == 1:
        return float(spec.one_qubit_error[int(qubits[0])])
    if gate == "cx" and len(qubits) == 2:
        return float(spec.two_qubit_error[pair_key(*qubits)])
    raise ValueError(f"No calibration for gate {gate} on qubits {list(qubits)}")


def calibration_frames(devices: Iterable[DeviceSpec]) -> dict[str, pd.DataFrame]:
    """Build the three calibration tables in the schema of ``data/calibration``."""
    backend_rows, qubit_rows, gate_rows = [], [], []
    for spec in devices:
        backend_rows.append({
            "backend_name": spec.name,
            "num_qubits": spec.num_qubits,
            "coupling_map": json.dumps([list(edge) for edge in spec.coupling_map]),
            "basis_gates": json.dumps(list(spec.basis_gates)),
        })
        for qubit in range(spec.num_qubits):
            qubit_rows.append({
                "backend_name": spec.name,
                "qubit": qubit,
                "t1_seconds": spec.t1[qubit],
                "t2_seconds": spec.t2[qubit],
                "readout_error": spec.readout_error[qubit],
            })
            for gate in ONE_QUBIT_GATES:
                gate_rows.append({
                    "backend_name": spec.name,
                    "gate_name": gate,
                    "qubits": json.dumps([qubit]),
                    "gate_error": gate_error(spec, gate, [qubit]),
                    "gate_duration_seconds": spec.duration_1q,
                })
            for gate in VIRTUAL_GATES:
                gate_rows.append({
                    "backend_name": spec.name,
                    "gate_name": gate,
                    "qubits": json.dumps([qubit]),
                    "gate_error": 0.0,
                    "gate_duration_seconds": spec.duration_1q,
                })
        for key in spec.two_qubit_error:
            edge = parse_pair(key)
            gate_rows.append({
                "backend_name": spec.name,
                "gate_name": "cx",
                "qubits": json.dumps(list(edge)),
                "gate_error": gate_error(spec, "cx", edge),
                "gate_duration_seconds": spec.duration_2q[key],
            })
    return {
        "backend_summary": pd.DataFrame(backend_rows),
        "qubit_calibration": pd.DataFrame(qubit_rows),
        "gate_calibration": pd.DataFrame(gate_rows),
    }


def write_calibration(devices: Iterable[DeviceSpec], directory: str | Path) -> dict[str, Path]:
    frames = calibration_frames(list(devices))
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, frame in frames.items():
        path = target / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path
    return paths


def save_devices(devices: Iterable[DeviceSpec], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([spec.to_dict() for spec in devices], indent=2), encoding="utf-8")
    return output


def load_devices(path: str | Path) -> list[DeviceSpec]:
    return [DeviceSpec.from_dict(item) for item in json.loads(Path(path).read_text(encoding="utf-8"))]
