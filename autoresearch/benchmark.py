"""Fixed-workload training measurement, not a speedup or promotion decision.

Run in a fresh subprocess. JIT settings are installed before importing tinygrad.
CPU mode requires an explicit tiny smoke config and can never support promotion.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from unittest.mock import patch

# CLI execution installs settings before tinygrad imports. Importing statistics
# helpers from the test suite must not mutate the process-wide JIT environment.
if __name__ == "__main__":
    os.environ["JIT"] = "2"
    os.environ["JITBEAM"] = "2"

PRODUCTION = {
    "seed": 42, "grid_width": 8, "grid_height": 8, "batch_size": 8,
    "episode_length": 256, "simulator_precision": "fp32",
    "mixed_precision_training": False, "learning_rate": 3e-4,
    "gamma": 0.99, "device": "METAL",
}
SMOKE = {**PRODUCTION, "grid_width": 2, "grid_height": 2,
         "batch_size": 1, "episode_length": 3, "device": "CPU"}
METRIC_NAMES = ["loss", "policy_loss", "value_loss", "return", "collisions", "coverage"]
MIN_WINDOW_SECONDS = 1.0
MAX_COEFFICIENT_OF_VARIATION = 0.10


def load_config(path: str | Path, device: str | None = None) -> dict:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("benchmark config must be a JSON object")
    if device not in (None, "CPU"):
        raise ValueError("only --device CPU is supported, for explicit smoke workloads")
    smoke = device == "CPU" or raw.get("device") == "CPU"
    expected = SMOKE if smoke else PRODUCTION
    workload = {name: raw.get(name, default) for name, default in expected.items()}
    if device:
        workload["device"] = device
    if smoke:
        for name in ("grid_width", "grid_height", "batch_size", "episode_length"):
            if name not in raw:
                raise ValueError(f"CPU smoke requires explicit {name}")
    for name, required in expected.items():
        value = workload[name]
        if value != required or type(value) is not type(required):
            raise ValueError(f"fixed {'smoke' if smoke else 'production'} workload requires {name}={required!r}")
    counts = {"warmup_batches": 2, "measured_batches": 1,
              "max_measured_batches": 1 if smoke else 12}
    for name, default in counts.items():
        value = raw.get(name, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        counts[name] = value
    if counts["warmup_batches"] != 2 or counts["measured_batches"] != 1:
        raise ValueError("warmup must be 2 and initial measured batch count must be 1")
    if not counts["measured_batches"] <= counts["max_measured_batches"] <= 12:
        raise ValueError("max_measured_batches must be between the measurement minimum and 12")
    sampler = raw.get("gpu_sampler", False)
    if sampler is not False and (not isinstance(sampler, list) or not sampler
                                or not all(isinstance(arg, str) and arg for arg in sampler)):
        raise ValueError("gpu_sampler must be false or an externally approved command argument list")
    if sampler and Path(sampler[0]).name == "sudo" and "-n" not in sampler:
        raise ValueError("gpu_sampler sudo requires -n; interactive privilege prompts are forbidden")
    return {"workload": workload, "smoke": smoke, **counts, "gpu_sampler": sampler}


def window_statistics(seconds: list[float]) -> dict:
    if not seconds or any(not math.isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("batch durations must be finite and positive")
    mean = statistics.mean(seconds)
    cv = statistics.stdev(seconds) / mean if len(seconds) > 1 else 0.0
    reasons = []
    if sum(seconds) < MIN_WINDOW_SECONDS:
        reasons.append("window_too_short")
    if cv > MAX_COEFFICIENT_OF_VARIATION:
        reasons.append("unstable_batch_times")
    return {"batch_seconds": seconds.copy(), "median_seconds": statistics.median(seconds),
            "mean_seconds": mean, "total_seconds": sum(seconds),
            "coefficient_of_variation": cv, "stable": not reasons,
            "adaptation_reasons": reasons}


def metric_evidence(rows: list[list[float]], cells: int, episode_length: int) -> dict:
    valid_shape = bool(rows) and all(len(row) == len(METRIC_NAMES) for row in rows)
    finite = valid_shape and all(math.isfinite(value) for row in rows for value in row)
    # HeadlessTrainer reports mean collision COUNT per complete episode, not a
    # per-transition rate. More than one collision is a valid training result.
    valid_range = finite and all(0 <= row[4] <= episode_length and 1 / cells <= row[5] <= 1 for row in rows)
    return {"names": METRIC_NAMES, "batches": rows, "finite": finite,
            "range_valid": valid_range,
            "guard": f"finite six-scalar metrics; collisions [0,{episode_length}] per episode; coverage [1/cells,1]"}


def model_evidence(model) -> tuple[str, dict, dict]:
    from tinygrad.nn.state import get_state_dict

    parameters = [{"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                  for name, tensor in sorted(get_state_dict(model).items())]
    # Parameter shapes alone cannot detect stride, padding, activations, or altered
    # recurrent computations. Record scalar layer configuration and method source
    # hashes as audit evidence, not as an automatic semantic-equivalence verdict.
    layers = {}
    for name, layer in vars(model).items():
        if name.startswith("_") or not hasattr(layer, "__dict__"):
            continue
        fields = {}
        for key, value in vars(layer).items():
            if isinstance(value, (str, bool, int, float)) or (
                isinstance(value, (tuple, list)) and all(isinstance(x, (str, bool, int, float)) for x in value)
            ):
                fields[key] = value
        layers[name] = {"type": f"{type(layer).__module__}.{type(layer).__qualname__}", "config": fields}
    structure = {"class": f"{type(model).__module__}.{type(model).__qualname__}",
                 "compute_dtype": str(getattr(model, "compute_dtype", "unknown")),
                 "observation_shape": [1, 64, 64], "layers": layers}
    signed = {"parameters": parameters, "structure": structure}
    signature = hashlib.sha256(json.dumps(signed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    sources = {}
    for name, method in inspect.getmembers(type(model), inspect.isfunction):
        try:
            source = inspect.getsource(method)
        except (OSError, TypeError):
            sources[name] = {"status": "unavailable"}
        else:
            sources[name] = {"sha256": hashlib.sha256(source.encode()).hexdigest(), "source": source}
    return signature, signed, {"method_evidence": sources,
                               "semantic_equivalence": "requires coordinator audit; signature is not a proof"}


class CaptureObserver:
    """Observe real TinyJit capture/replay and eager realization call sites.

    Version-specific hooks fail closed. Counts describe host scheduling, not GPU
    utilization or a proof that arbitrary candidate operations are all captured.
    """

    def __init__(self):
        self.patches = []
        self.records = {}
        self.locations = {}
        self.mode = "outside_jit"
        self.replay_depth = 0
        self.row = None
        self.available = False
        self.reason = None

    def __enter__(self):
        from tinygrad import Tensor
        from tinygrad.engine import jit, realize
        import tinygrad.tensor as tensor_module

        if not all(hasattr(jit, name) for name in ("_TinyJit", "CapturedJit")):
            self.reason = "tinygrad capture API unavailable"
            return self
        original_call = jit._TinyJit.__call__
        original_captured = jit.CapturedJit.__call__
        original_realize = Tensor.realize
        original_linear = realize.run_linear

        def jit_call(instance, *args, **kwargs):
            before = instance.cnt
            mode = "first_call" if before == 0 else "capture" if before == 1 else "replay"
            previous = self.mode
            self.mode = mode
            function = getattr(instance, "fxn", None)
            name = getattr(function, "__qualname__", "serialized_jit")
            key = (id(instance), name)
            record = self.records.setdefault(key, {"function": name, "calls": 0, "first_calls": 0,
                                                    "captures": 0, "replays": 0, "captured_linear_calls": 0})
            try:
                result = original_call(instance, *args, **kwargs)
                record["calls"] += 1
                record[{"first_call": "first_calls", "capture": "captures", "replay": "replays"}[mode]] += 1
                captured = getattr(instance, "captured", None)
                if captured is not None:
                    record["captured_linear_calls"] = len(captured._linear.src)
                return result
            finally:
                self.mode = previous

        def captured_call(instance, *args, **kwargs):
            self.replay_depth += 1
            if self.row is not None:
                self.row["captured_executions"] += 1
            try:
                return original_captured(instance, *args, **kwargs)
            finally:
                self.replay_depth -= 1

        def tensor_realize(instance, *args, **kwargs):
            if self.row is not None:
                scope = "inside_replay" if self.replay_depth else self.mode
                self.row["tensor_realize_calls"][scope] = self.row["tensor_realize_calls"].get(scope, 0) + 1
                if not self.replay_depth:
                    frame = sys._getframe(1)
                    location = (frame.f_code.co_filename, frame.f_code.co_name, frame.f_lineno, scope)
                    self.locations[location] = self.locations.get(location, 0) + 1
            return original_realize(instance, *args, **kwargs)

        def run_linear(*args, **kwargs):
            if self.row is not None:
                key = "inside_replay" if self.replay_depth else "outside_replay"
                self.row["linear_executions"][key] += 1
            return original_linear(*args, **kwargs)

        replacements = [(jit._TinyJit, "__call__", jit_call), (jit.CapturedJit, "__call__", captured_call),
                        (Tensor, "realize", tensor_realize), (realize, "run_linear", run_linear),
                        (tensor_module, "run_linear", run_linear), (jit, "run_linear", run_linear)]
        for owner, name, function in replacements:
            wrapper = patch.object(owner, name, function)
            wrapper.start()
            self.patches.append(wrapper)
        self.available = True
        return self

    def begin_batch(self):
        self.records = {}
        self.locations = {}
        self.row = {"captured_executions": 0, "tensor_realize_calls": {},
                    "linear_executions": {"inside_replay": 0, "outside_replay": 0}}

    def end_batch(self) -> dict:
        if not self.available:
            self.row = None
            return {"status": "unavailable", "reason": self.reason}
        row = {**self.row, "jit_functions": list(self.records.values()),
               "realization_sites_outside_replay": [
                   {"file": file, "function": function, "line": line, "scope": scope, "calls": count}
                   for (file, function, line, scope), count in sorted(self.locations.items())]}
        self.row = None
        return row

    def __exit__(self, *exc):
        for wrapper in reversed(self.patches):
            wrapper.stop()


def parse_gpu_samples(text: str) -> list[float]:
    samples = []
    for value in re.findall(r"GPU\s+(?:HW\s+)?active\s+residency\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%", text, re.IGNORECASE):
        percent = float(value)
        if math.isfinite(percent) and 0 <= percent <= 100:
            samples.append(percent)
    return samples


class GpuSampler:
    def __init__(self, command, output: Path, smoke: bool):
        self.command = command
        self.path = output.with_suffix(".gpu.txt")
        self.process = None
        self.stream = None
        self.artifact_created = False
        self.reason = "disabled for CPU smoke" if smoke else "no telemetry collector supplied"
        self.enabled = bool(command) and not smoke

    def start(self):
        if not self.enabled:
            return
        try:
            self.stream = self.path.open("w")
            self.artifact_created = True
            # Stay in the benchmark worker's group so queue cancellation also
            # reaches the sampler; never leave a detached telemetry process.
            self.process = subprocess.Popen(self.command, stdout=self.stream, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL)
        except OSError as exc:
            self.reason = f"telemetry collector could not start: {exc}"
            if self.stream is not None:
                self.stream.close()
            self.stream = None

    def finish(self) -> dict:
        if self.process is not None:
            if self.process.poll() is None:
                # sudo forwards TERM to its sampler child when used.
                try:
                    self.process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        self.process.kill()
                    except ProcessLookupError:
                        pass
                    self.process.wait()
            self.stream.close()
            self.stream = None
            raw = self.path.read_text(errors="replace")
            samples = parse_gpu_samples(raw)
            if samples:
                return {"status": "measured", "source": "powermetrics GPU active residency",
                        "metric": "active_residency_percent_not_occupancy", "samples": samples,
                        "mean_active_percent": statistics.mean(samples), "raw_artifact": str(self.path),
                        "command": self.command, "returncode": self.process.returncode}
            self.reason = f"collector produced no GPU active residency samples (exit {self.process.returncode})"
        return {"status": "unavailable", "reason": self.reason, "samples": [],
                "mean_active_percent": None, "raw_artifact": str(self.path) if self.artifact_created else None}


@contextmanager
def training_lock():
    """Use the queue's inherited open-file lock or acquire the shared CLI lock."""
    path = Path.home() / ".omp" / "locks" / "rl-robot-training.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    inherited = os.environ.get("RL_ROBOT_GPU_LOCK_FD")
    if inherited is not None:
        try:
            descriptor = int(inherited)
            actual, expected = os.fstat(descriptor), path.stat()
        except (ValueError, OSError) as exc:
            raise RuntimeError("invalid inherited training lock descriptor") from exc
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            raise RuntimeError("inherited training lock descriptor does not match the global lock")
        # Same open-file description: this is harmless for a queue-held flock.
        # If a caller passed an unlocked fd, acquire it here rather than bypassing.
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
        return
    with path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def benchmark(config: dict, output: str | Path) -> dict:
    with training_lock():
        return _benchmark(config, output)


def runtime_capture_gate(batches: list[dict]) -> bool:
    """Fail closed unless two consecutive complete diagnostics are replay-only."""
    if len(batches) < 2:
        return False
    for row in batches[-2:]:
        if row.get("status") == "unavailable" or row.get("captured_executions", 0) <= 0:
            return False
        executions = row.get("linear_executions")
        functions = row.get("jit_functions")
        realizations = row.get("tensor_realize_calls")
        if executions is None or functions is None or realizations is None:
            return False
        if executions.get("outside_replay") != 0:
            return False
        if any(function.get("first_calls", 1) or function.get("captures", 1) for function in functions):
            return False
        if any(count for scope, count in realizations.items() if scope != "inside_replay"):
            return False
    return True


def _benchmark(config: dict, output: str | Path) -> dict:
    # Never import the training workload before fixed JIT environment is active.
    from tinygrad import Device
    from tinygrad.helpers import JIT, getenv
    from train.main import HeadlessTrainer, TrainingConfig

    if JIT.value != 2 or getenv("JITBEAM", 0) != 2:
        raise RuntimeError("benchmark requires a fresh process with JIT=2 JITBEAM=2 before tinygrad import")
    training_config = TrainingConfig(**config["workload"])
    trainer = HeadlessTrainer(training_config)
    signature, structure, implementation = model_evidence(trainer.model)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sampler = GpuSampler(config["gpu_sampler"], output, config["smoke"])
    seconds, rows, warmup_capture, diagnostic_capture = [], [], [], []
    warmup_rows, diagnostic_rows, adaptations = [], [], []

    def batch(observer=None):
        if observer is not None:
            observer.begin_batch()
        Device[trainer.device].synchronize()
        started = time.perf_counter()
        values = trainer.train_batch()
        Device[trainer.device].synchronize()
        elapsed = time.perf_counter() - started
        evidence = observer.end_batch() if observer is not None else None
        # Metrics readback is deliberately outside timing and diagnostic scope.
        return elapsed, [float(value) for value in values.tolist()], evidence

    with CaptureObserver() as observer:
        for _ in range(config["warmup_batches"]):
            _, values, evidence = batch(observer)
            warmup_capture.append(evidence)
            warmup_rows.append(values)
    # No observer is installed while timing. Its overhead scales with eager
    # scheduling and would systematically bias capture-versus-eager comparisons.
    sampler.start()
    try:
        while len(seconds) < config["max_measured_batches"]:
            elapsed, values, _ = batch()
            seconds.append(elapsed)
            rows.append(values)
            if len(seconds) < config["measured_batches"]:
                continue
            stats = window_statistics(seconds)
            if config["smoke"] or stats["stable"]:
                break
            adaptations.append({"after_batches": len(seconds), "reasons": stats["adaptation_reasons"]})
    finally:
        gpu = sampler.finish()
    # Observe two consecutive full batches independently of timing/telemetry.
    with CaptureObserver() as observer:
        for _ in range(2):
            _, values, evidence = batch(observer)
            diagnostic_capture.append(evidence)
            diagnostic_rows.append(values)
        capture_available = observer.available
        capture_reason = observer.reason
    cells = training_config.grid_width * training_config.grid_height
    metrics = metric_evidence(rows, cells, training_config.episode_length)
    warmup_metrics = metric_evidence(warmup_rows, cells, training_config.episode_length)
    diagnostic_metrics = metric_evidence(diagnostic_rows, cells, training_config.episode_length)
    finite_valid = all(evidence["finite"] and evidence["range_valid"]
                       for evidence in (metrics, warmup_metrics, diagnostic_metrics))
    replay_observed = any(row.get("captured_executions", 0) for row in diagnostic_capture)
    full_capture_candidate = capture_available and runtime_capture_gate(diagnostic_capture)
    unresolved = []
    if not capture_available:
        unresolved.append("runtime instrumentation unavailable")
    if not full_capture_candidate:
        unresolved.append("two consecutive replay-only complete training batches not observed; inspect diagnostic call sites")
    stats = window_statistics(seconds)
    result = {
        "schema_version": 1, "status": "ok" if finite_valid else "invalid_metrics",
        "smoke": config["smoke"], "promotion_eligible": not config["smoke"] and finite_valid and stats["stable"],
        "workload": {**asdict(training_config), "observation_shape": [1, 64, 64]},
        "jit": {"JIT": 2, "JITBEAM": 2}, "model_signature": signature, "model_structure": structure,
        "model_implementation": implementation,
        "timings": {**stats, "warmup_batches": config["warmup_batches"], "measured_batches": len(seconds),
                    "max_measured_batches": config["max_measured_batches"], "adaptations": adaptations,
                    "minimum_window_seconds": MIN_WINDOW_SECONDS,
                    "maximum_coefficient_of_variation": MAX_COEFFICIENT_OF_VARIATION,
                    "includes": "complete train_batch plus device completion; no capture instrumentation",
                    "excludes": "trainer initialization, warmup, metric host readback, two post-measurement diagnostic batches"},
        "metrics": metrics, "warmup_metrics": warmup_metrics, "diagnostic_metrics": diagnostic_metrics,
        "capture_evidence": {"status": "runtime_candidate" if full_capture_candidate else "partial" if replay_observed else "unverified",
                             "runtime_full_capture_candidate": full_capture_candidate,
                             "full_batch_capture_verified": full_capture_candidate,
                             "instrumentation_available": capture_available, "instrumentation_reason": capture_reason,
                             "warmup_batches": warmup_capture, "diagnostic_batches": diagnostic_capture,
                             "diagnostics_timed": False, "unresolved": unresolved,
                             "inspection_requirements": [
                                 "audit maze generation and geometry/BVH preparation for CPU work, if still present",
                                 "verify arbitrary candidate execution does not bypass diagnostic hooks",
                                 "runtime replay-only evidence does not prove source-level bottleneck coverage"],
                             "approval": "runtime gate only; independent coordinator source and bottleneck-coverage audit required"},
        "gpu_utilization": gpu,
    }
    # Keep failed metrics readable in strict JSON rather than emitting NaN tokens.
    def safe_json(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, list):
            return [safe_json(item) for item in value]
        if isinstance(value, dict):
            return {key: safe_json(item) for key, item in value.items()}
        return value
    result = safe_json(result)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=["CPU"], help="explicit tiny CPU smoke, never promotion eligible")
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.device)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    result = benchmark(config, args.output)
    print(json.dumps({"output": str(args.output), "status": result["status"], "smoke": result["smoke"]}))
    if result["status"] != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
