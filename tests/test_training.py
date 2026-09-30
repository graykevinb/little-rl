import asyncio
import json
import math
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tinygrad import Device, Tensor, dtypes
from tinygrad.nn.state import get_parameters, load_state_dict, safe_load

from train.main import HeadlessTrainer, TrainingConfig
from train.learner import ActorCritic
from sim.dynamics import MazeDynamics
from train.rollout import collect_rollout, grayscale


class HeadlessTrainingTests(unittest.TestCase):
    def test_grayscale_luminance_and_layout(self):
        rgb = Tensor([[[[255, 0, 0], [0, 255, 0]],
                       [[0, 0, 255], [255, 255, 255]]]], dtype=dtypes.uint8, device="CPU")
        actual = grayscale(rgb).tolist()
        expected = [[[[0.299, 0.587], [0.114, 1.0]]]]
        for row, reference in zip(actual[0][0], expected[0][0]):
            for value, target in zip(row, reference):
                self.assertAlmostEqual(value, target, places=6)

    def test_headless_batches_update_policy_without_host_readback(self):
        device = "METAL" if Device.DEFAULT.split(":")[0] == "METAL" else "CPU"
        trainer = HeadlessTrainer(TrainingConfig(seed=42, grid_width=3, grid_height=3,
                                                batch_size=2, episode_length=4, device=device))
        parameters = get_parameters(trainer.model)
        before = [p.data().tobytes() for p in parameters]
        seeds = []
        for _ in range(2):
            with patch.object(Tensor, "data", side_effect=AssertionError("training readback")), \
                 patch.object(Tensor, "numpy", side_effect=AssertionError("training readback")), \
                 patch.object(Tensor, "tolist", side_effect=AssertionError("training readback")), \
                 patch.object(Tensor, "item", side_effect=AssertionError("training scalar readback")):
                metrics = trainer.train_batch()
            values = metrics.tolist()
            self.assertTrue(all(math.isfinite(value) for value in values))
            self.assertTrue(1 / 9 <= values[5] <= 1)
            seeds.append(tuple(maze.seed for maze in trainer.environments.current.mazes))
        self.assertNotEqual(seeds[0], seeds[1])
        self.assertTrue(any(p.data().tobytes() != old for p, old in zip(parameters, before)))

    def test_captured_episode_matches_action_by_action_dynamics(self):
        device = "METAL" if Device.DEFAULT.split(":")[0] == "METAL" else "CPU"
        trainer = HeadlessTrainer(TrainingConfig(seed=9, grid_width=3, grid_height=3,
                                                batch_size=2, episode_length=6, device=device,
                                                simulator_precision="mixed-fp16",
                                                mixed_precision_training=True))
        batch = trainer.environments.next_batch(2)
        dynamics = MazeDynamics(batch.mazes, device)
        parameters = get_parameters(trainer.model)
        before = [p.data().tobytes() for p in parameters]
        rollout = collect_rollout(batch, dynamics, trainer.learner, 6)
        self.assertEqual([p.data().tobytes() for p in parameters], before)
        reference = MazeDynamics(batch.mazes, device)
        expected_rewards, expected_collisions = [], [0, 0]
        for step, actions in enumerate(rollout.actions.tolist()):
            expected_image = grayscale(batch.render(reference.cameras())).tolist()
            self.assertEqual(rollout.observations[step].tolist(), expected_image)
            reward, collided = reference.step(Tensor(actions, device=device, dtype=dtypes.int32).realize())
            expected_rewards.append(reward.tolist())
            expected_collisions = [count + int(hit) for count, hit in
                                   zip(expected_collisions, collided.tolist())]
        self.assertEqual(rollout.rewards.tolist(), expected_rewards)
        self.assertEqual(rollout.collisions.tolist(), expected_collisions)
        self.assertEqual(dynamics.visited.tolist(), reference.visited.tolist())
        self.assertEqual(dynamics.x.tolist(), reference.x.tolist())
        self.assertEqual(dynamics.z.tolist(), reference.z.tolist())
        self.assertEqual(dynamics.heading.tolist(), reference.heading.tolist())

    def test_recurrent_state_survives_jit_replay_and_resets_for_new_episode(self):
        device = "METAL" if Device.DEFAULT.split(":")[0] == "METAL" else "CPU"
        trainer = HeadlessTrainer(TrainingConfig(seed=42, grid_width=2, grid_height=2,
                                                batch_size=2, episode_length=6, device=device))
        model = trainer.model
        model.memory.weight.assign(Tensor.zeros_like(model.memory.weight)).realize()
        # Constant gates produce hidden[0] ≈ .182, .258, .292, ... across steps.
        model.memory.bias.assign(Tensor.cat(
            Tensor.zeros(512, device=device), Tensor.ones(256, device=device),
            Tensor.zeros(256, device=device))).realize()
        policy_weights = [[0.0] * 256 for _ in range(4)]
        policy_weights[1][0] = 1000.0
        model.policy.weight.assign(Tensor(policy_weights, device=device)).realize()
        model.policy.bias.assign(Tensor([230.0, 0.0, -1000.0, -1000.0], device=device)).realize()
        for _ in range(2):
            batch = trainer.environments.next_batch(2)
            rollout = collect_rollout(batch, MazeDynamics(batch.mazes, device), trainer.learner, 6)
            self.assertEqual(rollout.actions.tolist(), [[0, 0]] + [[1, 1]] * 5)


class CheckpointCliTests(unittest.IsolatedAsyncioTestCase):
    async def launch(self, directory, *arguments):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        device = "METAL" if Device.DEFAULT.split(":")[0] == "METAL" else "CPU"
        # Keep the real logger's files isolated from the user's runs.
        entry = ("from pathlib import Path; import interpret.client as client; "
                 "client.RUNS_DIR = Path('interpret/runs'); "
                 "from train.main import main; main()")
        return await asyncio.create_subprocess_exec(
            sys.executable, "-u", "-c", entry, "--maze", "2", "2", "--batch-size", "1",
            "--episode-length", "2", "--device", device, *arguments, cwd=directory, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True)

    async def finish(self, process):
        try:
            output, _ = await asyncio.wait_for(process.communicate(), 120)
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        self.assertEqual(process.returncode, 0, output.decode())
        return output.decode()

    async def test_periodic_saves_are_independent_of_logging_and_final_is_unconditional(self):
        for flags, batches, saved_batches in [
                ([], 11, [10]),
                (["--save-every", "2"], 3, [2]),
                (["--save-every", "1"], 2, [1, 2])]:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                process = await self.launch(directory, "--no-interpret", "--batches", str(batches),
                                            "--log-every", str(batches), *flags)
                await self.finish(process)
                run_dirs = list((Path(directory) / "checkpoints").iterdir())
                self.assertEqual(len(run_dirs), 1)
                run_dir = run_dirs[0]
                self.assertEqual({path.name for path in run_dir.iterdir()},
                                 {"final.safetensors"} |
                                 {f"batch-{batch:06d}.safetensors" for batch in saved_batches})
                if saved_batches[-1] != batches:
                    earlier = safe_load(str(run_dir / f"batch-{saved_batches[-1]:06d}.safetensors"))
                    final = safe_load(str(run_dir / "final.safetensors"))
                    self.assertNotEqual(earlier["policy.bias"].tolist(), final["policy.bias"].tolist())

    @unittest.skipUnless(os.name == "posix", "Process-group Ctrl-C requires POSIX")
    async def test_ctrl_c_saves_the_completed_batch_and_closes_logging(self):
        with tempfile.TemporaryDirectory() as directory:
            process = await self.launch(directory, "--batches", "100", "--save-every", "1",
                                        "--log-every", "100", "--interpret-url", "http://127.0.0.1:1")
            try:
                while True:
                    line = await asyncio.wait_for(process.stdout.readline(), 120)
                    if not line:
                        self.fail("CLI exited before the first checkpoint")
                    if b"batch-000001.safetensors" in line:
                        # Send terminal-style SIGINT to the process and compiler workers.
                        os.killpg(process.pid, signal.SIGINT)
                        os.killpg(process.pid, signal.SIGINT)
                        break
                await self.finish(process)
            finally:
                if process.returncode is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()
            run_dir = next((Path(directory) / "checkpoints").iterdir())
            latest = max(run_dir.glob("batch-*.safetensors"))
            completed = int(latest.stem.split("-")[1])
            self.assertLess(completed, 100)
            meta_path = next((Path(directory) / "interpret/runs").glob("*.json"))
            self.assertEqual(json.loads(meta_path.read_text())["status"], "finished")
            models = [ActorCritic("CPU"), ActorCritic("CPU")]
            for model, path in zip(models, (latest, run_dir / "final.safetensors")):
                load_state_dict(model, safe_load(str(path)), verbose=False)
            observations = Tensor.ones(1, 1, 64, 64, device="CPU")
            previous_actions = Tensor([-1], device="CPU", dtype=dtypes.int32)
            previous_rewards = Tensor.zeros(1, device="CPU")
            states = [model.initial_state(1) for model in models]
            for _ in range(2):
                outputs = [model(observations, state, previous_actions, previous_rewards)
                           for model, state in zip(models, states)]
                self.assertEqual(outputs[0][0].tolist(), outputs[1][0].tolist())
                self.assertEqual(outputs[0][1].tolist(), outputs[1][1].tolist())
                states = [output[2] for output in outputs]


if __name__ == "__main__":
    unittest.main()
