import math
import unittest
from unittest.mock import patch

from tinygrad import Device, Tensor, dtypes
from tinygrad.nn.state import get_parameters

from train.main import HeadlessTrainer, TrainingConfig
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


if __name__ == "__main__":
    unittest.main()
