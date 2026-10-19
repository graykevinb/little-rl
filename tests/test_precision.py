import unittest

from tinygrad import Device

from sim.renderer import RayTracer
from sim.scene import Triangle, TriangleMesh


def backends():
    return [("CPU", "tensor")] + ([("METAL", "bvh")] if Device.DEFAULT.split(":")[0] == "METAL" else [])


def large_checker():
    # Coordinates exceed FP16's finite range. This checker cell is red in FP32;
    # converting its position to half would overflow and choose the wrong cell.
    return TriangleMesh((Triangle((99995.0, 0.0, 0.0), (99997.0, 0.0, 0.0),
                                  (99996.0, 2.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0),))


class PrecisionTests(unittest.TestCase):
    def test_mixed_precision_keeps_large_world_hits_and_checker_coordinates(self):
        for device, intersection in backends():
            with self.subTest(device=device):
                pixels = []
                for precision in ("fp32", "mixed-fp16"):
                    r = RayTracer(1, 1, scenes=(large_checker(),), device=device,
                                  intersection=intersection, precision=precision)
                    camera = r.camera(((99996.0, 1.0, 3.0),), ((99996.0, 1.0, 0.0),))
                    for _ in range(4):
                        image = r.render(camera)
                    pixels.append(image.data().tobytes())
                self.assertEqual(pixels[0], bytes((96, 0, 0)))
                self.assertEqual(pixels[1][1:], bytes((0, 0)))
                self.assertLessEqual(abs(pixels[1][0]-pixels[0][0]), 1)

    def test_zero_interpolated_normal_produces_finite_ambient_color(self):
        triangle = Triangle((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0),
                            (1.0, 0.0, 0.0), normals=((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)))
        for device, intersection in backends():
            with self.subTest(device=device):
                r = RayTracer(1, 1, scenes=(TriangleMesh((triangle,)),), device=device,
                              intersection=intersection, precision="mixed-fp16")
                camera = r.camera(((0.0, 0.0, 3.0),), ((0.0, 0.0, 0.0),))
                for _ in range(4):
                    self.assertEqual(r.render(camera).data().tobytes(), bytes((51, 0, 0)))

    def test_mixed_batch_preserves_scene_isolation_and_camera_changes(self):
        blue = TriangleMesh((Triangle((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 1.0)),))
        scenes = (large_checker(), TriangleMesh(()), blue)
        eyes = ((99996.0, 1.0, 3.0), (0.0, 1.0, 3.0), (0.0, 1.0, 3.0))
        targets = ((99996.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0))
        for device, intersection in backends():
            with self.subTest(device=device):
                r = RayTracer(1, 1, scenes=scenes, device=device,
                                     intersection=intersection, precision="mixed-fp16")
                camera = r.camera(eyes, targets)
                expected = []
                for scene, eye, target in zip(scenes, eyes, targets):
                    single = RayTracer(1, 1, scenes=(scene,), device=device,
                                       intersection=intersection, precision="mixed-fp16")
                    expected.extend(single.render(single.camera((eye,), (target,))).data().tobytes())
                for _ in range(4):
                    self.assertEqual(r.render(camera).data().tobytes(), bytes(expected))
                changed = r.camera(eyes, (*targets[:2], (0.0, 1.0, 4.0)))
                camera.assign(changed).realize()
                actual = r.render(camera).data().tobytes()
                self.assertEqual(actual[:6], bytes(expected[:6]))
                self.assertEqual(actual[6:], bytes((74, 102, 150)))


if __name__ == "__main__":
    unittest.main()
