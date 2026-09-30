import math
import unittest
from unittest.mock import patch

from tinygrad import Device, Tensor, dtypes
from tinygrad.nn.state import get_parameters

from train.main import HeadlessTrainer, TrainingConfig
from train.rollout import grayscale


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
                                                batch_size=2, horizon=4, device=device))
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


if __name__ == "__main__":
    unittest.main()
