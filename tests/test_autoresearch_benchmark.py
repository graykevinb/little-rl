import json
import math
from pathlib import Path
import tempfile
import unittest

from autoresearch.benchmark import (
    PRODUCTION, SMOKE, load_config, metric_evidence, parse_gpu_samples, runtime_capture_gate, window_statistics,
)


class BenchmarkContractTests(unittest.TestCase):
    def load(self, values, device=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(values))
            return load_config(path, device)

    def test_workload_changes_cannot_be_used_for_performance_claims(self):
        for field, value in [("episode_length", 128), ("grid_width", 4), ("batch_size", 4),
                             ("simulator_precision", "mixed-fp16"), ("mixed_precision_training", True),
                             ("device", "CPU"), ("seed", 43), ("gamma", 0.95)]:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    self.load({**PRODUCTION, field: value})

    def test_cpu_override_requires_explicit_smoke_workload(self):
        with self.assertRaises(ValueError):
            self.load(PRODUCTION, "CPU")
        with self.assertRaises(ValueError):
            self.load({"device": "CPU"})
        smoke = self.load({**SMOKE, "warmup_batches": 2, "measured_batches": 1}, "CPU")
        self.assertTrue(smoke["smoke"])
        self.assertEqual(smoke["workload"]["episode_length"], 3)
        with self.assertRaises(ValueError):
            self.load({**SMOKE, "episode_length": 2}, "CPU")

    def test_measurement_bounds_reject_underwarmup_and_unbounded_adaptation(self):
        for values in [{"warmup_batches": 1}, {"measured_batches": 2},
                       {"max_measured_batches": 13}, {"max_measured_batches": 0},
                       {"max_measured_batches": True}]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    self.load({**PRODUCTION, **values})

    def test_adaptation_distinguishes_short_and_unstable_windows(self):
        short = window_statistics([0.1, 0.1, 0.1])
        self.assertEqual(short["adaptation_reasons"], ["window_too_short"])
        variable = window_statistics([1.0, 2.0, 3.0])
        self.assertEqual(variable["adaptation_reasons"], ["unstable_batch_times"])
        stable = window_statistics([1.0, 1.02, 0.98])
        self.assertTrue(stable["stable"])
        self.assertAlmostEqual(stable["median_seconds"], 1.0)
        for values in [[], [0.0], [-1.0], [math.inf], [math.nan]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                window_statistics(values)

    def test_nonfinite_or_invalid_metrics_fail_guard(self):
        healthy = [1.2, -0.3, 0.4, -2.0, 3.0, 1 / 64]
        valid = metric_evidence([healthy], 64, 3)
        self.assertTrue(valid["finite"] and valid["range_valid"])
        for field, value in [(0, math.nan), (1, math.inf), (4, -0.1), (4, 3.1),
                             (5, 0.0), (5, 1.1)]:
            row = healthy.copy()
            row[field] = value
            with self.subTest(field=field, value=value):
                result = metric_evidence([row], 64, 3)
                self.assertFalse(result["finite"] and result["range_valid"])
        self.assertFalse(metric_evidence([healthy[:-1]], 64, 3)["finite"])

    def test_full_capture_requires_two_consecutive_replay_only_batches(self):
        replay = {"captured_executions": 1, "linear_executions": {"outside_replay": 0},
                  "jit_functions": [{"first_calls": 0, "captures": 0, "replays": 1}],
                  "tensor_realize_calls": {"inside_replay": 2}}
        self.assertTrue(runtime_capture_gate([replay, replay]))
        self.assertFalse(runtime_capture_gate([replay]))
        for incomplete in [
            {**replay, "captured_executions": 0},
            {**replay, "linear_executions": {"outside_replay": 1}},
            {**replay, "jit_functions": [{"first_calls": 0, "captures": 1}]},
            {**replay, "jit_functions": [{"first_calls": 1, "captures": 0}]},
            {**replay, "tensor_realize_calls": {"outside_jit": 1}},
            {"status": "unavailable"},
        ]:
            with self.subTest(incomplete=incomplete):
                self.assertFalse(runtime_capture_gate([replay, incomplete]))
                self.assertFalse(runtime_capture_gate([incomplete, replay]))
        # An early capture is okay only after two later replay-only batches.
        capture = {**replay, "jit_functions": [{"first_calls": 0, "captures": 1}]}
        self.assertTrue(runtime_capture_gate([capture, replay, replay]))

    def test_gpu_parser_requires_actual_residency_field_and_valid_percent(self):
        text = ("GPU Power: 500 mW\nGPU active residency: 37.50%\n"
                "CPU active residency: 90%\nGPU active residency: 0.00%\n"
                "GPU active residency: 101%\nGPU idle residency: 62.50%\n")
        self.assertEqual(parse_gpu_samples(text), [37.5, 0.0])
        self.assertEqual(parse_gpu_samples("sudo: a password is required\nGPU Power: 500 mW"), [])

    def test_gpu_sampler_never_allows_interactive_sudo(self):
        with self.assertRaises(ValueError):
            self.load({**PRODUCTION, "gpu_sampler": ["sudo", "/usr/bin/powermetrics"]})


if __name__ == "__main__":
    unittest.main()
