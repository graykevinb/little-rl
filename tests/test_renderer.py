import unittest

from sim.renderer import RayTracer
from sim.scene import Triangle, TriangleMesh, lower_scene


class RayTracerTests(unittest.TestCase):
    @staticmethod
    def triangle(z, color):
        return Triangle((-1.0, 0.0, z), (1.0, 0.0, z), (0.0, 2.0, z), color)

    def test_nearest_hit_across_bvh_leaves(self):
        near = self.triangle(1.0, (1.0, 0.0, 0.0))
        far = tuple(self.triangle(-float(z), (0.0, 1.0, 0.0)) for z in range(1, 10))
        for triangles in ((near, *far), (*reversed(far), near)):
            with self.subTest(triangles=triangles):
                renderer = RayTracer(1, 1, scene=TriangleMesh(triangles))
                camera = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 0.0))
                self.assertEqual(renderer.render(camera).data().tobytes(), bytes((96, 0, 0)))

    def test_inside_closed_mesh_hits_back_face(self):
        scene = lower_scene({
            "materials": {"red": {"color": [1.0, 0.0, 0.0]}},
            "nodes": [{"type": "box", "center": [0.0, 1.0, 0.0],
                       "size": [2.0, 2.0, 2.0], "material": "red"}],
        })
        renderer = RayTracer(1, 1, scene=scene)
        camera = renderer.camera((0.0, 1.0, 0.0), (0.0, 1.0, -1.0))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((51, 0, 0)))

    def test_shared_quad_edge_does_not_leave_a_crack(self):
        scene = lower_scene({
            "materials": {"red": {"color": [1.0, 0.0, 0.0]}},
            "nodes": [{"type": "quad", "vertices": [[-1, 0, 0], [1, 0, 0], [1, 2, 0], [-1, 2, 0]],
                       "material": "red"}],
        })
        renderer = RayTracer(1, 1, scene=scene)
        camera = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 0.0))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((96, 0, 0)))

    def test_parallel_ray_misses(self):
        renderer = RayTracer(1, 1, scene=TriangleMesh((self.triangle(0.0, (1.0, 0.0, 0.0)),)))
        camera = renderer.camera((0.0, 1.0, 3.0), (1.0, 1.0, 3.0))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((74, 102, 150)))

    def test_empty_scene_is_sky(self):
        renderer = RayTracer(1, 1, scene=TriangleMesh(()))
        camera = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 0.0))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((74, 102, 150)))

    def test_camera_changes_after_jit_capture(self):
        renderer = RayTracer(1, 1, scene=TriangleMesh((self.triangle(1.0, (1.0, 0.0, 0.0)),)))
        toward = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 0.0))
        away = renderer.camera((0.0, 1.0, 3.0), (0.0, 1.0, 4.0))
        for _ in range(3):
            renderer.render(toward)
        self.assertEqual(renderer.render(away).data().tobytes(), bytes((74, 102, 150)))
        self.assertEqual(renderer.render(toward).data().tobytes(), bytes((96, 0, 0)))


if __name__ == "__main__":
    unittest.main()
