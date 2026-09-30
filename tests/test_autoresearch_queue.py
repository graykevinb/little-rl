import copy
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import signal
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from autoresearch import queue as queue_module
from autoresearch.queue import ChildFailure, Queue, QueueError, QueueStopped, gpu_lock, paired_comparison


# An isolated CPU fixture implements the benchmark file contract. Real Git
# worktrees, unittest discovery, child processes, locks and SQLite are exercised;
# no tinygrad import or GPU operation is needed in these queue regressions.
BENCHMARK_FIXTURE = '''import argparse, hashlib, json, os
from pathlib import Path
import fixture_data as data
parser = argparse.ArgumentParser()
parser.add_argument("--config")
parser.add_argument("--output")
args = parser.parse_args()
config = json.loads(Path(args.config).read_text())
assert os.environ["JIT"] == "2" and os.environ["JITBEAM"] == "2"
with (Path(args.output).parent / "order.log").open("a") as handle:
    handle.write(data.ROLE + "\\n")
workload = {name: config[name] for name in (
    "seed", "grid_width", "grid_height", "batch_size", "episode_length",
    "simulator_precision", "mixed_precision_training", "learning_rate", "gamma", "device")}
workload["observation_shape"] = [1,64,64]
structure = {"parameters": [{"name": "weights", "shape": [data.ARCHITECTURE], "dtype": "float"}]}
signature = hashlib.sha256(json.dumps(structure, sort_keys=True).encode()).hexdigest()
seconds = data.SECONDS
metrics = {"names": ["loss", "coverage"], "batches": [[1.0, .5]], "finite": True, "range_valid": True}
result = {"status": "ok", "smoke": False, "promotion_eligible": data.STABLE,
    "workload": workload, "model_signature": signature, "model_structure": structure,
    "jit": {"JIT": 2, "JITBEAM": 2}, "metrics": metrics,
    "timings": {"batch_seconds": [seconds], "median_seconds": seconds, "stable": data.STABLE},
    "capture_evidence": {"full_batch_capture_verified": data.CAPTURE},
    "gpu_utilization": {"status": "measured", "samples": [data.GPU]*3, "mean_active_percent": data.GPU}}
Path(args.output).write_text(json.dumps(result))
'''


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="queue-tests-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / "repository"
        self.root.mkdir()
        self.state = self.directory / "state"
        trusted = self.directory / "trusted"
        (trusted / "autoresearch").mkdir(parents=True)
        (trusted / "autoresearch" / "__init__.py").write_text("")
        (trusted / "autoresearch" / "benchmark.py").write_text(BENCHMARK_FIXTURE)
        self.addCleanup(patch.stopall)
        patch.object(queue_module, "TRUSTED_ROOT", trusted).start()
        patch.object(queue_module, "GLOBAL_LOCK_PATH", self.directory / "machine.lock").start()
        self.git("init", "-b", "autoresearch/baseline")
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_contract.py").write_text(
            "import os, unittest\nfrom fixture_data import VALUE\n"
            "class Contract(unittest.TestCase):\n"
            " def test_positive_value(self):\n"
            "  self.assertGreater(VALUE, 0)\n"
            "  self.assertEqual(os.environ['JIT'], '2')\n"
            "  self.assertEqual(os.environ['JITBEAM'], '2')\n")
        self.write_data(role="baseline", seconds=10.0, gpu=40.0, capture=False)
        self.baseline = self.commit("baseline")
        self.git("switch", "-c", "autoresearch/candidate")
        self.write_data(role="candidate", seconds=9.0, gpu=60.0, capture=True)
        # A candidate-controlled benchmark must never be executed by the queue.
        (self.root / "autoresearch").mkdir()
        (self.root / "autoresearch" / "__init__.py").write_text("raise RuntimeError('untrusted harness loaded')\n")
        (self.root / "autoresearch" / "benchmark.py").write_text("raise RuntimeError('untrusted benchmark loaded')\n")
        self.candidate = self.commit("candidate")
        self.queue = Queue(self.root, self.state, {"gpu_sampler": False})

    def git(self, *args):
        process = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        return process.stdout.strip()

    def commit(self, message):
        self.git("add", ".")
        self.git("-c", "user.name=Queue test", "-c", "user.email=queue-test@invalid", "commit", "-m", message)
        return self.git("rev-parse", "HEAD")

    def write_data(self, *, role="candidate", seconds=9.0, gpu=60.0, capture=True, stable=True, architecture=4, value=2):
        (self.root / "fixture_data.py").write_text(
            f"ROLE={role!r}\nSECONDS={seconds!r}\nGPU={gpu!r}\nCAPTURE={capture!r}\n"
            f"STABLE={stable!r}\nARCHITECTURE={architecture!r}\nVALUE={value!r}\n")

    def submit(self):
        return self.queue.submit("refs/heads/autoresearch/candidate", self.baseline, "same workload, faster implementation")

    def test_pinned_revisions_survive_branch_movement_and_trusted_harness_runs(self):
        experiment = self.submit()
        self.write_data(value=-1)
        moved = self.commit("later broken branch movement")
        result = self.queue.run_one()
        self.assertEqual(result["candidate_revision"], self.candidate)
        self.assertNotEqual(result["candidate_revision"], moved)
        self.assertEqual(self.git("rev-parse", "HEAD"), moved)
        self.assertEqual(result["verdict"], "improvement")
        self.assertGreater(result["stats"]["lower"], 1.03)
        self.assertTrue(result["capture_evidence"]["full_batch_capture_verified"])
        self.assertFalse(result["capture_evidence"]["baseline_full_batch_capture_verified"])
        self.assertTrue(result["promotion_eligible"])
        self.assertEqual(result["gpu_utilization"]["lower_difference"], 20.0)
        order = (self.state / "experiments" / f"{experiment:06d}" / "order.log").read_text().splitlines()
        self.assertEqual(order, ["baseline", "candidate", "candidate", "baseline", "baseline", "candidate",
                                 "candidate", "baseline", "baseline", "candidate"])
        reopened = Queue(self.root, self.state, {})
        self.assertEqual(reopened.result(experiment)["verdict"], "improvement")
        self.assertEqual(json.loads(Path(result["result_path"]).read_text())["stats"], result["stats"])
        self.assertTrue(Path(result["report_path"]).is_file())
        self.assertFalse(any((self.state / "worktrees").iterdir()))

    def test_regression_failure_prevents_all_timing_children_and_retains_log(self):
        self.write_data(value=-1)
        self.commit("broken consumer behavior")
        experiment = self.submit()
        result = self.queue.run_one()
        self.assertEqual(result["verdict"], "failed")
        self.assertEqual(result["child_failure"]["returncode"], 1)
        directory = self.state / "experiments" / f"{experiment:06d}"
        self.assertIn("FAIL", (directory / "logs" / "regression.log").read_text())
        self.assertFalse((directory / "order.log").exists())
        self.assertEqual(self.queue.result(experiment)["status"], "failed")

    def test_existing_test_weakening_is_refused_before_regression(self):
        (self.root / "tests" / "test_contract.py").write_text("import unittest\n")
        self.commit("weakened baseline tests")
        experiment = self.submit()
        result = self.queue.run_one()
        self.assertEqual(result["verdict"], "failed")
        self.assertEqual(result["tests"]["forbidden_changes"], ["M\ttests/test_contract.py"])
        directory = self.state / "experiments" / f"{experiment:06d}"
        self.assertFalse((directory / "logs" / "regression.log").exists())
        self.assertTrue((directory / "logs" / "test-tree-diff.log").is_file())

    def test_new_regression_is_discovered_without_changing_baseline_tests(self):
        (self.root / "tests" / "test_added.py").write_text(
            "import unittest\nfrom fixture_data import VALUE\n"
            "class Added(unittest.TestCase):\n"
            " def test_supported_value(self): self.assertEqual(VALUE, 1)\n")
        self.commit("new behavioral regression")
        self.submit()
        result = self.queue.run_one()
        self.assertEqual(result["verdict"], "failed")
        self.assertEqual(result["tests"]["forbidden_changes"], [])
        self.assertEqual(result["tests"]["added_tests"], ["tests/test_added.py"])
        self.assertTrue(result["tests"]["coordinator_review_required"])
        self.assertEqual(result["child_failure"]["returncode"], 1)

    def test_architecture_change_rejected_after_evidence_is_saved(self):
        self.write_data(architecture=8)
        self.commit("forbidden architecture change")
        self.submit()
        result = self.queue.run_one()
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("architecture", result["error"])
        self.assertEqual([item["role"] for item in result["timings"]], ["baseline", "candidate"])
        self.assertFalse(result["plateau_eligible"])

    def test_unstable_timing_is_inconclusive_not_a_plateau(self):
        self.write_data(stable=False)
        self.commit("unstable timing fixture")
        self.submit()
        result = self.queue.run_one()
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertFalse(result["plateau_eligible"])
        self.assertFalse(result["promotion_eligible"])

    def test_recovery_retains_partial_observations_and_does_not_retry_abandoned_job(self):
        first = self.submit()
        second = self.submit()
        with gpu_lock():
            row = self.queue._claim()
            partial = self.queue._base_result(row)
            partial["timings"] = [{"phase": "partial evidence"}]
            self.queue._save_result(partial)
        recovered = Queue(self.root, self.state, {})
        result = recovered.run_one()
        self.assertEqual(result["id"], second)
        abandoned = recovered.result(first)
        self.assertEqual(abandoned["verdict"], "interrupted")
        self.assertEqual(abandoned["timings"], [{"phase": "partial evidence"}])
        self.assertFalse(abandoned["plateau_eligible"])
        self.assertEqual([row["status"] for row in recovered.status()], ["failed", "completed"])

    def test_machine_lock_serializes_workers_across_distinct_queue_databases(self):
        trace = []
        class ChildQueue(Queue):
            def _execute(child_queue, row, result):
                trace.append(("start", str(child_queue.state)))
                child_queue._run_process([sys.executable, "-I", "-c", "import time; time.sleep(.1)"], self.root,
                                         child_queue._directory(row["id"]) / "logs" / "child.log", 5, row["id"])
                trace.append(("end", str(child_queue.state)))
                result.update(status="completed", verdict="negligible", result_status="negligible")
        first = ChildQueue(self.root, self.state, {})
        second = ChildQueue(self.root, self.directory / "other-state", {})
        first.submit(self.candidate, self.baseline, "first machine queue")
        second.submit(self.candidate, self.baseline, "second machine queue")
        failures = []
        def run(queue):
            try:
                queue.run_one()
            except BaseException as error:
                failures.append(error)
        workers = [threading.Thread(target=run, args=(queue,)) for queue in (first, second)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(10)
            self.assertFalse(worker.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual([event for event, state in trace], ["start", "end", "start", "end"])
        self.assertEqual(trace[0][1], trace[1][1])
        self.assertEqual(trace[2][1], trace[3][1])
        self.assertNotEqual(trace[0][1], trace[2][1])

    def test_stop_cancels_active_group_and_queued_job_refuses_later_submission(self):
        ready = threading.Event()
        marker = self.directory / "active-child"
        class BlockingQueue(Queue):
            def _execute(child_queue, row, result):
                ready.set()
                entry = "import time; from pathlib import Path; Path(" + repr(str(marker)) + ").write_text('ready'); time.sleep(30)"
                child_queue._run_process([sys.executable, "-I", "-c", entry], self.root,
                                         child_queue._directory(row["id"]) / "logs" / "child.log", 60, row["id"])
        active = BlockingQueue(self.root, self.state, {})
        first = active.submit(self.candidate, self.baseline, "active")
        second = active.submit(self.candidate, self.baseline, "queued")
        results = []
        worker = threading.Thread(target=lambda: results.append(active.run_one()))
        worker.start()
        try:
            self.assertTrue(ready.wait(5))
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue(marker.exists())
            self.queue.stop("coordinator stop")
            worker.join(5)
            self.assertFalse(worker.is_alive())
        finally:
            self.queue.stop("test cleanup")
            worker.join(5)
        self.assertEqual(results[0]["id"], first)
        self.assertEqual(results[0]["status"], "cancelled")
        self.assertEqual(self.queue.result(second)["status"], "cancelled")
        self.assertIsNone(self.queue.status()[0]["child_pid"])
        with self.assertRaises(QueueStopped):
            self.submit()
        self.assertIsNone(active.run_one())

    def test_timeout_kills_descendant_process_group_and_waits_before_unlock(self):
        experiment = self.submit()
        heartbeat = self.directory / "heartbeat"
        descendant = "import time; from pathlib import Path; p=Path(" + repr(str(heartbeat)) + ");\nwhile True: p.write_text(str(time.time_ns())); time.sleep(.01)"
        leader = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-I','-c'," + repr(descendant) + "]); time.sleep(30)"
        with gpu_lock() as fd:
            self.queue._lock_fd = fd
            self.queue._claim()
            with self.assertRaises(ChildFailure) as raised:
                self.queue._run_process([sys.executable, "-I", "-c", leader], self.root,
                                        self.directory / "timeout.log", .5, experiment)
            self.assertTrue(raised.exception.timed_out)
            self.assertTrue(heartbeat.exists())
            time.sleep(.1)
            stopped_value = heartbeat.read_text()
            time.sleep(.15)
            self.assertEqual(heartbeat.read_text(), stopped_value)
            self.assertIsNone(self.queue.status()[0]["child_pid"])
            with queue_module.GLOBAL_LOCK_PATH.open("a+b") as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.queue._lock_fd = None

    def test_fixed_workload_rejected_before_submission(self):
        for change in ({"grid_width": 4}, {"device": "CPU"}, {"mixed_precision_training": True}, {"seed": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Queue(self.root, self.state, change)

    def test_nonfinite_metrics_and_workload_mismatch_are_rejected(self):
        self.submit()
        result = self.queue.run_one()
        reference = result["timings"][0]["output"]
        output = copy.deepcopy(reference)
        output["metrics"]["batches"][0][0] = math.nan
        with self.assertRaisesRegex(QueueError, "non-finite"):
            self.queue._check_output(output, reference, self.queue.config)
        output = copy.deepcopy(reference)
        output["workload"]["episode_length"] = 128
        with self.assertRaisesRegex(QueueError, "workload"):
            self.queue._check_output(output, reference, self.queue.config)


    def add_detached_regression(self, heartbeat):
        child = ("import os,time; from pathlib import Path; "
                 "os.fstat(int(os.environ['RL_ROBOT_GPU_LOCK_FD'])); p=Path(" + repr(str(heartbeat)) +
                 ");\nwhile True: p.write_text(str(time.time_ns())); time.sleep(.01)")
        (self.root / "tests" / "test_detached.py").write_text(
            "import asyncio,sys,unittest\n"
            "class Detached(unittest.TestCase):\n"
            " def test_training_child(self):\n"
            "  async def launch():\n"
            "   await asyncio.create_subprocess_exec(sys.executable,'-I','-c'," + repr(child) +
            ",start_new_session=True)\n"
            "   await asyncio.sleep(30)\n"
            "  asyncio.run(launch())\n")
        self.commit("new detached CPU subprocess regression")

    def assert_heartbeat_stopped(self, heartbeat):
        self.assertTrue(heartbeat.exists())
        time.sleep(.1)
        stopped = heartbeat.read_text()
        time.sleep(.15)
        self.assertEqual(heartbeat.read_text(), stopped)
        with queue_module.GLOBAL_LOCK_PATH.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_timeout_reaps_asyncio_child_in_its_own_session_before_releasing_lock(self):
        heartbeat = self.directory / "detached-heartbeat"
        self.add_detached_regression(heartbeat)
        queue = Queue(self.root, self.state, {"timeout_seconds": .5})
        queue.submit("autoresearch/candidate", self.baseline, "detached child timeout")
        result = queue.run_one()
        self.assertEqual(result["verdict"], "failed")
        self.assertTrue(result["child_failure"]["timed_out"])
        self.assert_heartbeat_stopped(heartbeat)

    def test_hard_worker_exit_reaps_detached_training_before_recovery(self):
        heartbeat = self.directory / "orphan-heartbeat"
        self.add_detached_regression(heartbeat)
        experiment = self.submit()
        entry = ("import runpy; from pathlib import Path; namespace=runpy.run_path(" +
                 repr(str(Path(queue_module.__file__).resolve())) + "); "
                 "Queue=namespace['Queue']; Queue.__init__.__globals__['GLOBAL_LOCK_PATH']=Path(" +
                 repr(str(queue_module.GLOBAL_LOCK_PATH)) + "); Queue(" + repr(str(self.root)) + "," +
                 repr(str(self.state)) + ",{'timeout_seconds':60}).run_one()")
        worker = subprocess.Popen([sys.executable, "-I", "-c", entry], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic() + 10
            registry = self.state / "experiments" / f"{experiment:06d}" / "logs" / "regression.children.jsonl"
            while time.monotonic() < deadline:
                if heartbeat.exists() and registry.exists() and len(registry.read_text().splitlines()) >= 2:
                    break
                if worker.poll() is not None:
                    self.fail(worker.stderr.read().decode())
                time.sleep(.02)
            else:
                self.fail("Detached child did not become ready")
            os.kill(worker.pid, signal.SIGKILL)
            worker.wait()
            # Keep a broken recovery implementation from hanging the full suite.
            recovery = subprocess.run([sys.executable, "-I", "-c", entry],
                                      capture_output=True, text=True, timeout=10)
            self.assertEqual(recovery.returncode, 0, recovery.stderr)
            self.assertEqual(self.queue.result(experiment)["verdict"], "interrupted")
            self.assert_heartbeat_stopped(heartbeat)
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
            worker.stderr.close()
            self.queue._reap_orphans()

    def test_process_birth_identity_survives_exec(self):
        process = subprocess.Popen(
            ["/bin/sh", "-c", "printf 'ready\\n'; read signal; exec /bin/cat"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
        try:
            self.assertEqual(process.stdout.readline(), "ready\n")
            before = queue_module._process_snapshot(process.pid)
            process.stdin.write("exec\nmarker\n")
            process.stdin.flush()
            # cat's response proves exec completed, not merely that time passed.
            self.assertEqual(process.stdout.readline(), "marker\n")
            after = queue_module._process_snapshot(process.pid)
            self.assertEqual(before["identity"], after["identity"])
            self.assertTrue(after["running"])
        finally:
            process.terminate()
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()


class PairedComparisonTests(unittest.TestCase):
    def test_any_significant_gain_counts_and_uncertainty_is_not_a_plateau(self):
        self.assertEqual(paired_comparison([2.] * 5, [1.] * 5)["verdict"], "improvement")
        negative = paired_comparison([1.] * 5, [2.] * 5)
        self.assertEqual(negative["verdict"], "negative")
        self.assertTrue(negative["plateau_eligible"])
        negligible = paired_comparison([1.] * 5, [1.001, .999, 1.001, .999, 1.])
        self.assertEqual(negligible["verdict"], "negligible")
        small_gain = paired_comparison([1.01] * 5, [1.] * 5)
        self.assertEqual(small_gain["verdict"], "improvement")
        self.assertFalse(small_gain["plateau_eligible"])
        self.assertEqual(paired_comparison([1.] * 5, [1.001] * 5)["verdict"], "negative")
        uncertain = paired_comparison([1.] * 5, [.5, 2., .5, 2., 1.])
        self.assertEqual(uncertain["verdict"], "inconclusive")
        self.assertFalse(uncertain["plateau_eligible"])

    def test_pairing_cancels_machine_drift_not_pooled_batch_variation(self):
        comparison = paired_comparison([1., 2., 4., 8., 16.], [.8, 1.6, 3.2, 6.4, 12.8])
        self.assertEqual(comparison["verdict"], "improvement")
        self.assertAlmostEqual(comparison["relative_speedup"], .25)
        self.assertAlmostEqual(comparison["speedup_ci"][0], .25)
        self.assertAlmostEqual(comparison["speedup_ci"][1], .25)

    def test_invalid_observations_cannot_enter_statistical_decision(self):
        for baseline, candidate in [([1.], [1.]), ([1., 2.], [1.]), ([1., math.inf], [1., 1.]),
                                    ([1., 1.], [1., 0.]), ([1., 1.], [1., math.nan])]:
            with self.subTest(baseline=baseline, candidate=candidate), self.assertRaises(ValueError):
                paired_comparison(baseline, candidate)


if __name__ == "__main__":
    unittest.main()
