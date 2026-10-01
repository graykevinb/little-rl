import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from autoresearch.benchmark import parse_gpu_samples
from autoresearch.controller import ROOT


class HardwareResidencyTests(unittest.TestCase):
    def test_hardware_residency_extracts_overall_percent_not_frequency_breakdown(self):
        text = ("GPU HW active residency:  81.98% (444 MHz: .12% 808 MHz: 82%)\n"
                "GPU HW active residency: 100.00% (808 MHz: 100%)\n"
                "GPU idle residency: 18.02%\nGPU SW requested state: (P3: 100%)\n"
                "GPU active residency: 0%\nGPU HW active residency: 101%\n")
        self.assertEqual(parse_gpu_samples(text), [81.98, 100.0, 0.0])


class ControllerInterruptTests(unittest.TestCase):
    def test_sigint_reaps_role_and_preserves_resumable_state_without_traceback(self):
        with tempfile.TemporaryDirectory(prefix="controller-signal-") as temporary:
            directory = Path(temporary)
            state_directory = directory / "state"
            executable = directory / "omp"
            pid_path = directory / "model.pid"
            executable.write_text(
                f"#!{sys.executable}\n"
                "import os,pathlib,sys,time\n"
                "sys.stdin.read()\n"
                "pathlib.Path(os.environ['SIGNAL_TEST_PID']).write_text(str(os.getpid()))\n"
                "time.sleep(60)\n"
            )
            executable.chmod(0o700)
            command = [sys.executable, "-m", "autoresearch.controller", "--state", str(state_directory)]
            subprocess.run(command + ["prepare"], cwd=ROOT, check=True, capture_output=True, timeout=15)
            original = json.loads((state_directory / "controller.json").read_text())
            process = None
            try:
                process = subprocess.Popen(command + ["run"], cwd=ROOT,
                    env=dict(os.environ, PATH=str(directory) + os.pathsep + os.environ["PATH"], SIGNAL_TEST_PID=str(pid_path)),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
                deadline = time.monotonic() + 10
                while not pid_path.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                if not pid_path.exists():
                    self.fail("Controlled role did not reach its waiting phase")
                child_pid = int(pid_path.read_text())
                process.send_signal(signal.SIGINT)
                output, _ = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 130, output)
                self.assertNotIn("Traceback", output)
                saved = json.loads((state_directory / "controller.json").read_text())
                self.assertEqual(saved["status"], "blocked")
                self.assertEqual(saved["accepted_revision"], original["accepted_revision"])
                self.assertEqual(saved["round"], 0)
                self.assertFalse((state_directory / "STOP").exists())
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if process is not None and process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    process.communicate(timeout=15)
                subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", original["accepted_workspace"]],
                               check=True, capture_output=True)
                subprocess.run(["git", "-C", str(ROOT), "branch", "-D", original["integration_branch"]],
                               check=True, capture_output=True)
