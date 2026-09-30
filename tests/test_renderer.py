import unittest

from sim.renderer import RayTracer, Sphere


class RayTracerTests(unittest.TestCase):
    def test_nearest_hit_is_independent_of_scene_order(self):
        near = Sphere((0.0, 1.0, 0.0), 1.0, (1.0, 0.0, 0.0))
        far = Sphere((0.0, 1.0, -3.0), 1.0, (0.0, 1.0, 0.0))
        for scene in ((near, far), (far, near)):
            with self.subTest(scene=scene):
                renderer = RayTracer(1, 1, spheres=scene)
                camera = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 0.0))
                self.assertEqual(renderer.render(camera).data().tobytes(), bytes((96, 0, 0)))

    def test_inside_sphere_uses_positive_exit_root(self):
        renderer = RayTracer(1, 1, spheres=(Sphere((0.0, 1.0, 0.0), 1.0, (1.0, 0.0, 0.0)),))
        camera = renderer.camera((0.0, 1.0, 0.0), (0.0, 1.0, -1.0))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((51, 0, 0)))

    def test_camera_changes_after_jit_capture(self):
        renderer = RayTracer(1, 1, spheres=(Sphere((0.0, 1.0, 0.0), 1.0, (1.0, 0.0, 0.0)),))
        toward = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 0.0))
        away = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 4.0))
        for _ in range(3):
            renderer.render(toward)
        # Horizontal miss: sky, not a spurious plane hit; dynamic JIT camera input.
        self.assertEqual(renderer.render(away).data().tobytes(), bytes((74, 102, 150)))
        self.assertEqual(renderer.render(toward).data().tobytes(), bytes((96, 0, 0)))


if __name__ == "__main__":
    unittest.main()
