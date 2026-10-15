import contextlib
import fcntl
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from train.experiments import ROOT, classify_result, prepare, run, save
from train.main import LoggedMetrics, _run_cli


class TrainingExperimentSafetyTests(unittest.TestCase):
    def test_transition_budget_rounds_up_without_an_extra_batch_at_the_boundary(self):
        for target, actual in ((2047, 2048), (2048, 2048), (2049, 4096)):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temporary:
                plan = prepare(Path(temporary), target, 42)
                self.assertEqual(plan["actual_transitions_per_run"], actual)

    def test_preparing_again_preserves_existing_manifest_and_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            prepare(state, 2048, 42)
            original = (state / "manifest.json").read_bytes()
            artifact = state / "existing-artifact"
            artifact.write_bytes(b"preserve this run")
            with self.assertRaises(ValueError):
                prepare(state, 4096, 99)
            self.assertEqual((state / "manifest.json").read_bytes(), original)
            self.assertEqual(artifact.read_bytes(), b"preserve this run")

    def test_active_owner_prevents_a_second_runner_from_mutating_the_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            prepare(state, 2048, 42)
            original = (state / "manifest.json").read_bytes()
            with (state / "runner.lock").open("a") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(ValueError):
                    run(state)
            self.assertEqual((state / "manifest.json").read_bytes(), original)

    def test_finished_plan_cannot_restart_and_overwrite_its_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            plan = prepare(state, 2048, 42)
            plan["status"] = "completed"
            save(state, plan)
            with self.assertRaises(ValueError):
                run(state)
            self.assertEqual(json.loads((state / "manifest.json").read_text())["status"], "completed")

    def test_cli_refuses_to_overwrite_an_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "final.safetensors"
            checkpoint.write_bytes(b"existing model weights")
            result = subprocess.run(
                [sys.executable, "-m", "train.main", "--device", "CPU", "--batches", "1",
                 "--checkpoint-dir", temporary, "--no-interpret"],
                check=False, cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(checkpoint.read_bytes(), b"existing model weights")


def completion_result(batches=3, actual=None, health="finite", outcome="completed", error=None):
    actual = batches if actual is None else actual
    return {
        "schema_version": 1, "outcome": outcome, "budget_completed": actual == batches,
        "requested_batches": batches, "requested_transitions": batches * 3,
        "actual_batches": actual, "actual_transitions": actual * 3,
        "numerical_health": health, "error": error,
        "logged_metrics": {"samples": actual, "nonfinite_samples": int(health == "nonfinite"),
                           "first_finite_batch": 1 if actual else None,
                           "last_finite_batch": actual or None,
                           "first_nonfinite_batch": actual if health == "nonfinite" else None,
                           "last_nonfinite_batch": actual if health == "nonfinite" else None},
    }


@contextlib.contextmanager
def training_children(outcomes, interrupt_operator=False):
    """Real fixture processes exercise scheduling without starting training."""
    popen = subprocess.Popen
    script = """
import json, os, signal, sys
from pathlib import Path
signal.signal(signal.SIGINT, lambda *_: None)
directory, result_path, result, returncode, interrupt = sys.argv[1:]
directory = Path(directory)
directory.mkdir()
Path(result_path).write_text(result)
(directory / "final.safetensors").write_bytes(b"fixture artifact")
if interrupt == "yes":
    os.kill(os.getppid(), signal.SIGINT)
print("fixture process completed", flush=True)
raise SystemExit(int(returncode))
"""

    def launch(command, **kwargs):
        if command[:3] != [sys.executable, "-m", "train.main"]:
            return popen(command, **kwargs)
        name = command[command.index("--run-name") + 1]
        outcome = outcomes[name]
        if isinstance(outcome, Exception):
            raise outcome
        result, returncode = outcome
        checkpoint_dir = command[command.index("--checkpoint-dir") + 1]
        result_path = command[command.index("--result-file") + 1]
        return popen([sys.executable, "-c", script, checkpoint_dir, result_path, json.dumps(result), str(returncode),
                      "yes" if interrupt_operator else "no"], **kwargs)

    with patch("train.experiments.subprocess.Popen", side_effect=launch):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield


class TrainingCompletionTests(unittest.TestCase):
    def test_cli_result_survives_nonfinite_sampling_failure_and_interruption(self):
        for scenario in ("nonfinite", "training_failure", "interrupt", "save_failure"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                class FixtureTrainer:
                    device = "CPU"

                    def __init__(self, config):
                        self.batches_trained = 0

                    def train_batch(self):
                        if scenario == "training_failure" and self.batches_trained == 1:
                            raise RuntimeError("optimizer execution failed")
                        self.batches_trained += 1
                        if scenario == "interrupt":
                            os.kill(os.getpid(), signal.SIGINT)
                        values = [float("nan") if self.batches_trained >= 2 else 1.0, 2, 3, 4, 5, 6]
                        return type("Sample", (), {"tolist": lambda _: values})()

                    def save(self, path):
                        if scenario == "save_failure":
                            raise OSError("final weights could not be saved")
                        Path(path).write_bytes(b"fixture weights")

                directory = Path(temporary) / "checkpoints"
                result_file = Path(temporary) / "results" / "completion.json"
                argv = ["train.main", "--device", "CPU", "--batch-size", "1", "--episode-length", "3",
                        "--batches", "3", "--log-every", "2", "--save-every", "10", "--no-interpret",
                        "--checkpoint-dir", str(directory), "--result-file", str(result_file)]
                with patch("train.main.HeadlessTrainer", FixtureTrainer), patch.object(sys, "argv", argv):
                    with contextlib.redirect_stdout(io.StringIO()):
                        if scenario == "training_failure":
                            with self.assertRaisesRegex(RuntimeError, "optimizer execution failed"):
                                _run_cli()
                        elif scenario == "save_failure":
                            with self.assertRaisesRegex(OSError, "final weights could not be saved"):
                                _run_cli()
                        else:
                            _run_cli()
                result = json.loads(result_file.read_text())
                actual = 1 if scenario in ("training_failure", "interrupt") else 3
                self.assertEqual(result["actual_batches"], actual)
                self.assertEqual(result["actual_transitions"], actual * 3)
                self.assertEqual(result["budget_completed"], actual == 3)
                expected = "interrupted" if scenario == "interrupt" else "completed" if scenario == "nonfinite" else "failed"
                self.assertEqual(result["outcome"], expected)
                if scenario in ("nonfinite", "save_failure"):
                    self.assertEqual(result["numerical_health"], "nonfinite")
                    self.assertEqual(result["logged_metrics"]["nonfinite_samples"], 2)
                    self.assertEqual(result["logged_metrics"]["first_nonfinite_batch"], 2)
                    self.assertEqual(result["logged_metrics"]["last_nonfinite_batch"], 3)
                if scenario == "training_failure":
                    self.assertEqual(result["error"], "optimizer execution failed")
                    self.assertEqual(result["numerical_health"], "unobserved")

    def test_sampling_reports_all_metric_nonfinites_without_claiming_the_first_bad_update(self):
        metrics = LoggedMetrics()
        metrics.record(10, [1, 2, 3, 4, 5, 6])
        metrics.record(20, [1, float("inf"), 3, 4, 5, 6])
        metrics.record(30, [float("nan"), 2, 3, 4, 5, 6])
        metrics.record(40, [1, 2, 3, 4, 5, 6])
        self.assertEqual((metrics.samples, metrics.nonfinite_samples), (4, 2))
        self.assertEqual((metrics.first_finite_batch, metrics.last_finite_batch), (10, 40))
        self.assertEqual((metrics.first_nonfinite_batch, metrics.last_nonfinite_batch), (20, 30))
        self.assertEqual(metrics.health, "nonfinite")
        self.assertEqual(LoggedMetrics().health, "unobserved")

    def test_full_actual_budget_with_nonfinite_metrics_is_completed_not_incomplete(self):
        result = completion_result(14649, health="nonfinite")
        result["requested_transitions"] = result["actual_transitions"] = 30_001_152
        verdict = classify_result(result, 14649, 30_001_152)
        self.assertEqual(verdict["status"], "completed")
        self.assertEqual(verdict["completion"], "completed-but-nonfinite")
        self.assertEqual(verdict["actual_transitions"], 30_001_152)
        self.assertNotIn("error", verdict)

    def test_incomplete_result_reports_actual_work_even_if_outcome_claims_completion(self):
        verdict = classify_result(completion_result(actual=2), 3, 9)
        self.assertEqual(verdict["status"], "failed")
        self.assertFalse(verdict["budget_completed"])
        self.assertEqual(verdict["actual_transitions"], 6)
        self.assertIn("2/3 batches, 6/9 transitions", verdict["error"])

    def test_inconsistent_actual_counts_cannot_claim_completion(self):
        result = completion_result()
        result["actual_transitions"] = 6
        with self.assertRaises(ValueError):
            classify_result(result, 3, 9)

    def test_nonfinite_completion_does_not_skip_the_independent_trial_or_require_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            prepare(state, 9, 42, smoke=True)
            outcomes = {"lr-0.0001": (completion_result(health="nonfinite"), 0),
                        "lr-1e-05": (completion_result(), 0)}
            with training_children(outcomes):
                self.assertEqual(run(state), 0)
            plan = json.loads((state / "manifest.json").read_text())
            self.assertEqual(plan["status"], "completed")
            self.assertEqual([trial["status"] for trial in plan["runs"]], ["completed", "completed"])
            self.assertEqual(plan["runs"][0]["completion"], "completed-but-nonfinite")
            self.assertEqual(plan["runs"][0]["actual_transitions"], 9)

    def test_runtime_failure_preserves_reason_and_runs_the_independent_trial(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            prepare(state, 9, 42, smoke=True)
            outcomes = {"lr-0.0001": (completion_result(actual=2, outcome="failed", error="device execution failed"), 7),
                        "lr-1e-05": (completion_result(), 0)}
            with training_children(outcomes):
                self.assertEqual(run(state), 1)
            plan = json.loads((state / "manifest.json").read_text())
            self.assertEqual(plan["status"], "failed")
            self.assertEqual([trial["status"] for trial in plan["runs"]], ["failed", "completed"])
            self.assertIn("device execution failed", plan["runs"][0]["error"])
            self.assertEqual(plan["runs"][0]["actual_batches"], 2)

    def test_child_launch_exception_does_not_skip_the_independent_trial(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            prepare(state, 9, 42, smoke=True)
            outcomes = {"lr-0.0001": OSError("unable to launch child"), "lr-1e-05": (completion_result(), 0)}
            with training_children(outcomes):
                self.assertEqual(run(state), 1)
            plan = json.loads((state / "manifest.json").read_text())
            self.assertEqual([trial["status"] for trial in plan["runs"]], ["failed", "completed"])
            self.assertIn("unable to launch child", plan["runs"][0]["error"])

    def test_operator_interrupt_never_starts_the_next_trial(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            prepare(state, 9, 42, smoke=True)
            with training_children({"lr-0.0001": (completion_result(), 0)}, interrupt_operator=True):
                self.assertEqual(run(state), 130)
            plan = json.loads((state / "manifest.json").read_text())
            self.assertEqual(plan["status"], "interrupted")
            self.assertEqual([trial["status"] for trial in plan["runs"]], ["interrupted", "pending"])
            self.assertFalse((state / "lr-1e-05").exists())

    def test_child_interruption_also_stops_the_schedule(self):
        for result, returncode in ((completion_result(actual=2, outcome="interrupted"), 0),
                                   ({"schema_version": 999}, 130)):
            with self.subTest(returncode=returncode), tempfile.TemporaryDirectory() as temporary:
                state = Path(temporary)
                prepare(state, 9, 42, smoke=True)
                with training_children({"lr-0.0001": (result, returncode)}):
                    self.assertEqual(run(state), 130)
                plan = json.loads((state / "manifest.json").read_text())
                self.assertEqual(plan["runs"][1]["status"], "pending")
                self.assertFalse((state / "lr-1e-05").exists())

    def test_pending_only_preserves_legacy_verdict_and_artifacts(self):
        for old_status in ("failed", "interrupted"):
            with self.subTest(status=old_status), tempfile.TemporaryDirectory() as temporary:
                state = Path(temporary)
                plan = prepare(state, 9, 42, smoke=True)
                plan["status"] = old_status
                plan["runs"][0].update(status=old_status, error="original verdict", started="original start",
                                       recorded_transitions=7, returncode=0)
                original_trial = dict(plan["runs"][0])
                directory = state / original_trial["name"]
                directory.mkdir()
                artifact = directory / "original.log"
                artifact.write_bytes(b"original run evidence")
                save(state, plan)
                with training_children({"lr-1e-05": (completion_result(), 0)}):
                    self.assertEqual(run(state, pending_only=True), 0)
                updated = json.loads((state / "manifest.json").read_text())
                self.assertEqual(updated["runs"][0], original_trial)
                self.assertEqual(artifact.read_bytes(), b"original run evidence")
                self.assertEqual(updated["runs"][1]["status"], "completed")
                self.assertEqual(updated["status"], "completed_with_failures")
                self.assertEqual(updated["historical_failures"],
                                 [{"name": original_trial["name"], "status": old_status, "error": "original verdict"}])

    def test_pending_only_refuses_to_replace_artifacts_even_with_pending_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            plan = prepare(state, 9, 42, smoke=True)
            plan["status"] = "failed"
            save(state, plan)
            original = (state / "manifest.json").read_bytes()
            directory = state / plan["runs"][0]["name"]
            directory.mkdir()
            artifact = directory / "training-result.json"
            artifact.write_bytes(b"existing result")
            with self.assertRaises(ValueError):
                run(state, pending_only=True)
            self.assertEqual((state / "manifest.json").read_bytes(), original)
            self.assertEqual(artifact.read_bytes(), b"existing result")

    def test_default_run_does_not_restart_a_failed_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary)
            plan = prepare(state, 9, 42, smoke=True)
            plan["status"] = "failed"
            save(state, plan)
            original = (state / "manifest.json").read_bytes()
            with self.assertRaises(ValueError):
                run(state)
            self.assertEqual((state / "manifest.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
