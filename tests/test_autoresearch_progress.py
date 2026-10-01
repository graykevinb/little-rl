from contextlib import redirect_stderr
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from autoresearch.progress import Progress


class ProgressTests(unittest.TestCase):
    def test_new_owner_recovers_killed_roles_before_starting_new_work(self):
        code = (
            "import sys,time; from autoresearch.progress import Progress; "
            "progress=Progress(sys.argv[1]); "
            "with_context=progress.operation('old owner'); with_context.__enter__(); time.sleep(60)"
        )
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            process = subprocess.Popen([sys.executable, "-c", code, directory],
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                process.stdout.readline()
            finally:
                process.kill()
                process.communicate(timeout=5)
            progress = Progress(directory)
            self.assertEqual(progress.snapshot(True)[0]["status"], "running")
            progress.recover()
            with progress.operation("new owner"):
                states = {item["label"]: item["status"] for item in progress.snapshot(True)}
                self.assertEqual(states, {"old owner": "interrupted", "new owner": "running"})

    def test_lost_owner_does_not_report_stale_operation_as_running(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            progress = Progress(directory)
            with progress.operation("coordinator audit"):
                self.assertEqual(progress.snapshot(True)[0]["status"], "running")
                self.assertTrue(progress.snapshot(False)[0]["status"].startswith("interrupted"))
                self.assertEqual(progress.snapshot(True)[0]["status"], "running")
            self.assertEqual(progress.snapshot(False)[0]["status"], "completed")

    def test_interruption_preserves_log_and_failure_instead_of_success(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            progress = Progress(directory)
            log = Path(directory) / "role.log"
            with self.assertRaises(KeyboardInterrupt):
                with progress.operation("audit", log=log):
                    log.write_text("Working...\n")
                    raise KeyboardInterrupt()
            item = progress.snapshot(False)[0]
            self.assertEqual(item["status"], "interrupted")
            self.assertEqual(item["error"], "KeyboardInterrupt")
            self.assertEqual(item["log_bytes"], 11)
            self.assertEqual(Path(item["log"]), log)

    def test_parallel_researchers_remain_independently_visible(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            progress = Progress(directory)
            ready = threading.Barrier(3)
            release = threading.Event()

            def researcher(label):
                with progress.operation(label):
                    ready.wait(timeout=5)
                    release.wait(timeout=5)

            workers = [threading.Thread(target=researcher, args=(f"researcher-{index}",)) for index in (1, 2)]
            for worker in workers:
                worker.start()
            try:
                ready.wait(timeout=5)
                active = progress.snapshot(True)
                self.assertEqual({item["label"] for item in active}, {"researcher-1", "researcher-2"})
                self.assertTrue(all(item["status"] == "running" for item in active))
            finally:
                release.set()
                for worker in workers:
                    worker.join(timeout=5)
            self.assertTrue(all(item["status"] == "completed" for item in progress.snapshot(False)))
