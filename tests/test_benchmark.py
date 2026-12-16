import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.benchmark.circuits import (DEFAULT_RANDOM_SEEDS, CircuitSpec, catalog_frame,
                                    circuit_catalog, load_catalog, save_catalog)
from src.benchmark.dataset import compatible_pairs, split_manifest, summarise
from src.benchmark.devices import (DeviceSpec, calibration_frames, gate_error, load_devices,
                                   load_real_devices, depolarizing_for, relaxation_rate,
                                   save_devices, synthetic_devices)
from src.benchmark.devices import build_noise_model


def fake_real_device(name="fake_test", num_qubits=5):
    edges = tuple((q, q + 1) for q in range(num_qubits - 1)) + \
            tuple((q + 1, q) for q in range(num_qubits - 1))
    return DeviceSpec(
        name=name, family=name, kind="real", num_qubits=num_qubits, coupling_map=edges,
        basis_gates=("cx", "measure", "rz", "sx", "x"),
        duration_1q=3.5e-8,
        duration_2q={f"{a}-{b}": 3.0e-7 for a, b in edges},
        one_qubit_error={q: 2.0e-4 for q in range(num_qubits)},
        two_qubit_error={f"{a}-{b}": 1.0e-2 for a, b in edges},
        t1={q: 1.5e-4 for q in range(num_qubits)},
        t2={q: 1.0e-4 for q in range(num_qubits)},
        readout_error={q: 2.0e-2 for q in range(num_qubits)},
    )


class TestCircuitCatalog(unittest.TestCase):
    def test_catalog_is_deterministic_and_complete(self):
        first = circuit_catalog()
        second = circuit_catalog()
        self.assertEqual([c.circuit_id for c in first], [c.circuit_id for c in second])
        ids = [c.circuit_id for c in first]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("GHZ_3", ids)
        self.assertIn("QFT_5", ids)
        self.assertIn("RANDOM_3_42", ids)
        # 3 GHZ + 3 QFT + 3 sizes x 12 seeds of random circuits
        self.assertEqual(len(ids), 42)
        self.assertEqual(len(set(DEFAULT_RANDOM_SEEDS)), len(DEFAULT_RANDOM_SEEDS))

    def test_catalog_rejects_bad_sizes(self):
        with self.assertRaises(ValueError):
            circuit_catalog(ghz_sizes=[1])
        with self.assertRaises(ValueError):
            circuit_catalog(random_depth=0)

    def test_catalog_round_trip(self):
        specs = circuit_catalog(ghz_sizes=[3], qft_sizes=[], random_sizes=[],
                                random_seeds=[])
        with tempfile.TemporaryDirectory() as directory:
            path = save_catalog(specs, Path(directory) / "catalog.json")
            self.assertEqual([s.circuit_id for s in load_catalog(path)], ["GHZ_3"])
        frame = catalog_frame(specs)
        self.assertEqual(list(frame.columns),
                         ["circuit_id", "circuit_type", "num_qubits", "random_seed", "random_depth"])


class TestSyntheticDevices(unittest.TestCase):
    def setUp(self):
        self.real = [fake_real_device()]

    def test_perturbation_is_reproducible(self):
        first = synthetic_devices(self.real, per_family=3, seed=7)
        second = synthetic_devices(self.real, per_family=3, seed=7)
        self.assertEqual([d.to_dict() for d in first], [d.to_dict() for d in second])
        other = synthetic_devices(self.real, per_family=3, seed=8)
        self.assertNotEqual([d.to_dict() for d in first], [d.to_dict() for d in other])

    def test_synthetic_devices_stay_physical(self):
        for device in synthetic_devices(self.real, per_family=6, seed=3):
            self.assertEqual(device.kind, "synthetic")
            self.assertEqual(device.family, self.real[0].family)
            for error in device.one_qubit_error.values():
                self.assertGreaterEqual(error, 1e-5)
                self.assertLessEqual(error, 5e-3)
            for error in device.two_qubit_error.values():
                self.assertGreaterEqual(error, 5e-4)
                self.assertLessEqual(error, 5e-2)
            for error in device.readout_error.values():
                self.assertGreaterEqual(error, 1e-4)
                self.assertLessEqual(error, 5e-2)
            for qubit, t1 in device.t1.items():
                self.assertGreater(t1, 0)
                self.assertLessEqual(device.t2[qubit], 2 * t1)

    def test_devices_actually_differ_from_their_base(self):
        devices = synthetic_devices(self.real, per_family=8, seed=11)
        errors = [round(d.one_qubit_error[0], 9) for d in devices]
        self.assertGreater(len(set(errors)), 1)
        self.assertGreater(len(set(round(d.two_qubit_error["0-1"], 9) for d in devices)), 1)

    def test_gate_error_matches_reported_calibration(self):
        device = synthetic_devices(self.real, per_family=1, seed=5)[0]
        self.assertEqual(gate_error(device, "sx", [0]), device.one_qubit_error[0])
        self.assertEqual(gate_error(device, "id", [0]), 0.0)
        self.assertEqual(gate_error(device, "rz", [0]), 0.0)
        self.assertEqual(gate_error(device, "cx", [0, 1]), device.two_qubit_error["0-1"])
        with self.assertRaises(ValueError):
            gate_error(device, "cx", [0])

    def test_calibration_frames_match_repository_schema(self):
        device = synthetic_devices(self.real, per_family=1, seed=5)[0]
        frames = calibration_frames([device])
        self.assertEqual(list(frames["backend_summary"].columns),
                         ["backend_name", "num_qubits", "coupling_map", "basis_gates"])
        self.assertEqual(list(frames["qubit_calibration"].columns),
                         ["backend_name", "qubit", "t1_seconds", "t2_seconds", "readout_error"])
        self.assertEqual(list(frames["gate_calibration"].columns),
                         ["backend_name", "gate_name", "qubits", "gate_error",
                          "gate_duration_seconds"])
        gates = frames["gate_calibration"]
        # 5 qubits x (sx, x, id, rz) + 8 directed cx edges
        self.assertEqual(len(gates), 5 * 4 + 8)
        self.assertTrue(gates.gate_error.between(0, 1).all())
        self.assertEqual(json.loads(frames["backend_summary"].iloc[0].coupling_map),
                         [list(edge) for edge in device.coupling_map])

    def test_device_round_trip(self):
        devices = synthetic_devices(self.real, per_family=2, seed=4)
        with tempfile.TemporaryDirectory() as directory:
            path = save_devices(devices, Path(directory) / "devices.json")
            loaded = load_devices(path)
        self.assertEqual([d.to_dict() for d in loaded], [d.to_dict() for d in devices])

    def test_noise_model_selection(self):
        relaxed = synthetic_devices(self.real, per_family=2, seed=4, noise_model="relaxation")
        self.assertTrue(all(device.noise_model == "relaxation" for device in relaxed))
        plain = synthetic_devices(self.real, per_family=2, seed=4)
        self.assertTrue(all(device.noise_model == "depolarizing" for device in plain))
        # The perturbation is the same, so both flavours share one calibration.
        self.assertEqual([d.one_qubit_error for d in relaxed], [d.one_qubit_error for d in plain])
        with self.assertRaises(ValueError):
            synthetic_devices(self.real, per_family=1, noise_model="density-matrix")


class TestNoiseModelArithmetic(unittest.TestCase):
    def test_relaxation_rate(self):
        self.assertEqual(relaxation_rate(0.0, 1e-4), 0.0)
        short = relaxation_rate(3.5e-8, 1e-4)
        long = relaxation_rate(3.5e-7, 1e-4)
        self.assertLess(short, long)
        self.assertTrue(0 <= short < 1)
        with self.assertRaises(ValueError):
            relaxation_rate(-1.0, 1e-4)
        with self.assertRaises(ValueError):
            relaxation_rate(1e-8, 0.0)

    def test_depolarizing_completes_the_budget(self):
        for total, other in ((2e-4, 1e-4), (1e-2, 3e-3), (5e-3, 0.0)):
            probability = depolarizing_for(total, other)
            composed = 1 - (1 - probability) * (1 - other)
            self.assertAlmostEqual(composed, total, places=12)
        self.assertAlmostEqual(depolarizing_for(1e-4, 0.5), 0.0, places=12)
        with self.assertRaises(ValueError):
            depolarizing_for(1.5, 0.1)
        with self.assertRaises(ValueError):
            depolarizing_for(0.1, -0.1)


class TestNoiseModelConstruction(unittest.TestCase):
    def setUp(self):
        self.real = [fake_real_device()]

    def test_both_flavours_build_and_cover_the_same_instructions(self):
        try:
            build_noise_model(synthetic_devices(self.real, per_family=1, seed=0)[0])
        except ModuleNotFoundError:
            self.skipTest("qiskit-aer is not installed")
        plain = build_noise_model(synthetic_devices(self.real, per_family=1, seed=0)[0])
        relaxed = build_noise_model(
            synthetic_devices(self.real, per_family=1, seed=0, noise_model="relaxation")[0])
        self.assertEqual(sorted(plain.noise_instructions), sorted(relaxed.noise_instructions))
        # Same reported calibration, different physics: the relaxation channel must
        # carry more than a single depolarizing term per gate.
        self.assertNotEqual(plain.to_dict()["errors"], relaxed.to_dict()["errors"])

    def test_real_devices_and_unknown_flavours_are_rejected(self):
        device = synthetic_devices(self.real, per_family=1, seed=0)[0]
        broken = DeviceSpec(**{**device.__dict__, "noise_model": "density-matrix"})
        try:
            build_noise_model(device)
        except ModuleNotFoundError:
            self.skipTest("qiskit-aer is not installed")
        with self.assertRaises(ValueError):
            build_noise_model(broken)
        with self.assertRaises(ValueError):
            build_noise_model(self.real[0])


class TestPairsAndSplits(unittest.TestCase):
    def test_compatibility_filters_by_qubit_count(self):
        circuits = circuit_catalog(ghz_sizes=[3, 5], qft_sizes=[], random_sizes=[],
                                   random_seeds=[])
        small = fake_real_device(num_qubits=5)
        pairs = compatible_pairs(circuits, [small])
        self.assertEqual(len(pairs), 2)

    def test_splits_do_not_leak(self):
        circuits = circuit_catalog(ghz_sizes=[3, 4], qft_sizes=[3], random_sizes=[3],
                                   random_seeds=[42, 100])
        real = [fake_real_device()]
        devices = real + synthetic_devices(real, per_family=2, seed=1)
        manifest = split_manifest(circuits, devices, folds=3, seed=0)
        assigned = list(manifest["circuit_folds"].values())
        self.assertEqual(len(manifest["circuit_folds"]), len(circuits))
        self.assertEqual(sorted(set(assigned)), [0, 1, 2])
        self.assertEqual(len(manifest["test_devices"]), 1)
        self.assertIn("fake_test", manifest["test_devices"])
        self.assertTrue(all(role == "train_device" for role in
                            manifest["device_roles"].values() if role != "test_device"))
        # same inputs, same split
        self.assertEqual(manifest["circuit_folds"],
                         split_manifest(circuits, devices, folds=3, seed=0)["circuit_folds"])

    def test_summary_standard_error(self):
        runs = pd.DataFrame([
            {"circuit_id": "C1", "backend_name": "d1", "num_qubits": 3, "device_family": "f",
             "device_kind": "synthetic", "seed": 1, "distribution_fidelity": 0.90, "tvd": 0.1},
            {"circuit_id": "C1", "backend_name": "d1", "num_qubits": 3, "device_family": "f",
             "device_kind": "synthetic", "seed": 2, "distribution_fidelity": 0.94, "tvd": 0.06},
        ])
        summary = summarise(runs)
        self.assertAlmostEqual(summary.iloc[0].mean_fidelity, 0.92)
        self.assertEqual(summary.iloc[0].runs, 2)
        self.assertAlmostEqual(summary.iloc[0].se_fidelity,
                               summary.iloc[0].std_fidelity / 2 ** 0.5)
        with self.assertRaises(ValueError):
            summarise(pd.DataFrame())


class TestRealDevices(unittest.TestCase):
    def test_real_devices_match_calibration_csv(self):
        try:
            devices = load_real_devices(("fake_manila",))
        except ModuleNotFoundError:
            self.skipTest("qiskit-ibm-runtime is not installed")
        device = devices[0]
        self.assertEqual(device.kind, "real")
        self.assertEqual(device.num_qubits, 5)
        frame = pd.read_csv("data/calibration/gate_calibration.csv")
        expected = frame[(frame.backend_name == "fake_manila") & (frame.gate_name == "sx")
                         & (frame.qubits == "[0]")].iloc[0]
        self.assertAlmostEqual(device.one_qubit_error[0], expected.gate_error, places=12)


if __name__ == "__main__":
    unittest.main()
