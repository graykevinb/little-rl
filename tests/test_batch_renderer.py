import unittest

from tinygrad import Device

from sim.renderer import BatchedRayTracer, RayTracer
from sim.scene import Triangle, TriangleMesh


def plane(z, color, left=-20.0, right=20.0, checker=None):
    a, b, c, d = (left, -20.0, z), (right, -20.0, z), (right, 20.0, z), (left, 20.0, z)
    return (Triangle(a, b, c, color, checker, 0.73), Triangle(a, c, d, color, checker, 0.73))


def backends():
    return [("CPU", "tensor")] + ([("METAL", "bvh")] if Device.DEFAULT.split(":")[0] == "METAL" else [])


class BatchedRayTracerTests(unittest.TestCase):
    def test_overlapping_ragged_scenes_match_independent_renderers(self):
        # A nearer object in one scene must not occlude any other scene.
        # Different counts and material/checker tables exercise packed ID offsets.
        scenes = (TriangleMesh(plane(1.0, (1.0, 0.0, 0.0))),
                  TriangleMesh(plane(-0.31, (0.0, 0.0, 1.0)) + plane(0.83, (0.0, 1.0, 0.0), right=0.0)),
                  TriangleMesh(()),
                  TriangleMesh(plane(0.27, (0.8, 0.6, 0.1), checker=(0.1, 0.2, 0.7))))
        eyes = ((-0.37, 1.23, 3.11), (0.24, 0.83, 4.2), (0.0, 1.0, 3.0), (0.11, 1.41, 3.7))
        targets = tuple((x, y, z-1) for x, y, z in eyes)
        for device, intersection in backends():
            with self.subTest(device=device):
                batch = BatchedRayTracer(9, 7, scenes=scenes, device=device, intersection=intersection)
                cameras = batch.camera(eyes, targets)
                expected = []
                for scene, eye, target in zip(scenes, eyes, targets):
                    single = RayTracer(9, 7, scene=scene, device=device, intersection=intersection)
                    expected.append(single.render(single.camera(eye, target)).data().tobytes())
                for _ in range(4):
                    frame = batch.render(cameras)
                    self.assertEqual(frame.shape, (4, 7, 9, 3))
                    actual = frame.data().tobytes()
                    for index, reference in enumerate(expected):
                        member = actual[index*189:(index+1)*189]
                        self.assertLessEqual(max(abs(a-b) for a, b in zip(member, reference)), 1)

    def test_camera_row_update_is_isolated_after_capture(self):
        scenes = (TriangleMesh(plane(0.0, (1.0, 0.0, 0.0))), TriangleMesh(()),
                  TriangleMesh(plane(0.0, (0.0, 0.0, 1.0))))
        eyes = ((0.0, 1.0, 3.0),) * 3
        toward = ((0.0, 1.0, 0.0),) * 3
        changed = (*toward[:2], (0.0, 1.0, 4.0))
        for device, intersection in backends():
            with self.subTest(device=device):
                batch = BatchedRayTracer(1, 1, scenes=scenes, device=device, intersection=intersection)
                camera = batch.camera(eyes, toward)
                replacement = batch.camera(eyes, changed)
                for _ in range(4):
                    batch.render(camera)
                self.assertEqual(batch.render(camera).data().tobytes(), bytes((96, 0, 0, 74, 102, 150, 0, 0, 96)))
                camera.assign(replacement).realize()
                self.assertEqual(batch.render(camera).data().tobytes(), bytes((96, 0, 0, 74, 102, 150, 74, 102, 150)))
                # Rebind a separate batch buffer too; row ordering and materials must survive both paths.
                restored = batch.camera(eyes, toward)
                self.assertEqual(batch.render(restored).data().tobytes(), bytes((96, 0, 0, 74, 102, 150, 0, 0, 96)))

    def test_all_empty_scenes_use_their_own_camera(self):
        eyes = ((0.0, 1.0, 3.0),) * 3
        targets = ((0.0, 1.0, 0.0), (0.0, 2.0, 3.0), (0.0, 0.0, 3.0))
        ups = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
        for device, intersection in backends():
            with self.subTest(device=device):
                batch = BatchedRayTracer(1, 1, scenes=(TriangleMesh(()),)*3, device=device, intersection=intersection)
                camera = batch.camera(eyes, targets, ups)
                for _ in range(4):
                    self.assertEqual(batch.render(camera).data().tobytes(), bytes((74, 102, 150, 102, 140, 204, 46, 64, 97)))

    def test_batch_one_matches_scalar_and_rejects_missing_camera_rows(self):
        scene = TriangleMesh(plane(0.0, (0.0, 1.0, 0.0)))
        batch = BatchedRayTracer(3, 2, scenes=(scene,), device="CPU")
        single = RayTracer(3, 2, scene=scene, device="CPU")
        camera = batch.camera()
        self.assertEqual(batch.render(camera).data().tobytes(), single.render(single.camera()).data().tobytes())
        with self.assertRaises(ValueError):
            batch.render(single.camera())
        with self.assertRaises(ValueError):
            batch.camera(eyes=())
        with self.assertRaises(ValueError):
            BatchedRayTracer(scenes=(), device="CPU")


if __name__ == "__main__":
    unittest.main()
