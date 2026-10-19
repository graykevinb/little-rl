import unittest

from tinygrad import Device

from sim.environments import MazeEnvironments
from sim.renderer import RayTracer


class MazeEnvironmentTests(unittest.TestCase):
    def test_replacement_after_capture_uses_new_geometry_and_camera(self):
        devices = ["CPU"] + (["METAL"] if Device.DEFAULT.split(":")[0] == "METAL" else [])
        for device in devices:
            with self.subTest(device=device):
                stream = MazeEnvironments(seed=42, grid_width=4, grid_height=3,
                                          width=7, height=5, device=device)
                first = stream.next_batch(2)
                old_pixels = None
                for _ in range(4):
                    old_pixels = first.render().data().tobytes()
                second = stream.next_batch(2)
                self.assertNotEqual(first.mazes[0].horizontal_walls, second.mazes[0].horizontal_walls)
                references = []
                for maze in second.mazes:
                    single = RayTracer(7, 5, scenes=(maze.scene,), device=device)
                    references.append(single.render(single.camera((maze.spawn_eye,), (maze.spawn_target,))).data().tobytes())
                for _ in range(4):
                    image = second.render()
                    self.assertEqual(image.shape, (2, 5, 7, 3))
                    pixels = image.data().tobytes()
                    for index, expected in enumerate(references):
                        actual = pixels[index * 105:(index + 1) * 105]
                        self.assertLessEqual(max(abs(a - b) for a, b in zip(actual, expected)), 1)
                self.assertEqual(first.render().data().tobytes(), old_pixels)


if __name__ == "__main__":
    unittest.main()
