import math
import unittest

from tinygrad import Device

from sim.renderer import RayTracer
from sim.scene import Triangle, TriangleMesh, lower_scene


class RayTracerTests(unittest.TestCase):
    @staticmethod
    def triangle(z, color):
        return Triangle((-1.0, 0.0, z), (1.0, 0.0, z), (0.0, 2.0, z), color)

    def test_nearest_hit_is_independent_of_scene_order(self):
        near = self.triangle(1.0, (1.0, 0.0, 0.0))
        far = tuple(self.triangle(-float(z), (0.0, 1.0, 0.0)) for z in range(1, 10))
        for triangles in ((near, *far), (*reversed(far), near)):
            with self.subTest(triangles=triangles):
                renderer = RayTracer(1, 1, scenes=(TriangleMesh(triangles),))
                camera = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 0.0),))
                self.assertEqual(renderer.render(camera).data().tobytes(), bytes((96, 0, 0)))

    def test_inside_closed_mesh_hits_back_face(self):
        scene = lower_scene({
            "materials": {"red": {"color": [1.0, 0.0, 0.0]}},
            "nodes": [{"type": "box", "center": [0.0, 1.0, 0.0],
                       "size": [2.0, 2.0, 2.0], "material": "red"}],
        })
        renderer = RayTracer(1, 1, scenes=(scene,))
        camera = renderer.camera(((0.0, 1.0, 0.0),), ((0.0, 1.0, -1.0),))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((51, 0, 0)))

    def test_shared_quad_edge_does_not_leave_a_crack(self):
        scene = lower_scene({
            "materials": {"red": {"color": [1.0, 0.0, 0.0]}},
            "nodes": [{"type": "quad", "vertices": [[-1, 0, 0], [1, 0, 0], [1, 2, 0], [-1, 2, 0]],
                       "material": "red"}],
        })
        renderer = RayTracer(1, 1, scenes=(scene,))
        camera = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 0.0),))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((96, 0, 0)))

    def test_parallel_ray_misses(self):
        renderer = RayTracer(1, 1, scenes=(TriangleMesh((self.triangle(0.0, (1.0, 0.0, 0.0)),)),))
        camera = renderer.camera(((0.0, 1.0, 3.0),), ((1.0, 1.0, 3.0),))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((74, 102, 150)))

    def test_empty_scene_is_sky(self):
        renderer = RayTracer(1, 1, scenes=(TriangleMesh(()),))
        camera = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 0.0),))
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((74, 102, 150)))

    def test_camera_changes_after_jit_capture(self):
        renderer = RayTracer(1, 1, scenes=(TriangleMesh((self.triangle(1.0, (1.0, 0.0, 0.0)),)),))
        toward = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 0.0),))
        away = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 4.0),))
        for _ in range(3):
            renderer.render(toward)
        self.assertEqual(renderer.render(away).data().tobytes(), bytes((74, 102, 150)))
        self.assertEqual(renderer.render(toward).data().tobytes(), bytes((96, 0, 0)))

    @unittest.skipUnless(Device.DEFAULT.split(":")[0] == "METAL", "Requires Metal")
    def test_queued_replay_rebinds_camera_and_preserves_saved_frames(self):
        renderer = RayTracer(1, 1, scenes=(TriangleMesh((self.triangle(1.0, (1.0, 0.0, 0.0)),)),))
        toward = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 0.0),))
        away = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 4.0),))
        for _ in range(4):
            renderer.render(toward)
        # Cross the queue capacity without readback, then change bindings while
        # queued work may still use the old ICB. Save each view before reuse.
        for _ in range(1050):
            renderer.render(toward)
        red = renderer.render(toward).clone().realize()
        for _ in range(32):
            renderer.render(away)
        sky = renderer.render(away).clone().realize()
        for _ in range(32):
            renderer.render(toward)
        renderer.synchronize()
        self.assertEqual(red.data().tobytes(), bytes((96, 0, 0)))
        self.assertEqual(sky.data().tobytes(), bytes((74, 102, 150)))
        self.assertEqual(renderer.render(toward).data().tobytes(), bytes((96, 0, 0)))

    @unittest.skipUnless(Device.DEFAULT.split(":")[0] in ("METAL", "CUDA"), "Requires Metal or CUDA")
    def test_queued_replay_reads_updated_camera_buffer(self):
        renderer = RayTracer(1, 1, scenes=(TriangleMesh((self.triangle(1.0, (1.0, 0.0, 0.0)),)),))
        toward = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 0.0),))
        away = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 4.0),))
        camera = toward.clone().realize()
        for _ in range(32):
            renderer.render(camera)
        camera.assign(away).realize()
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((74, 102, 150)))
        camera.assign(toward).realize()
        self.assertEqual(renderer.render(camera).data().tobytes(), bytes((96, 0, 0)))

    def test_rectangular_image_preserves_pixel_order_across_ray_tiles(self):
        width, height = 35, 31
        offscreen = Triangle((100.0, 100.0, 0.0), (101.0, 100.0, 0.0), (100.0, 101.0, 0.0), (1.0, 0.0, 0.0))
        renderer = RayTracer(width, height, scenes=(TriangleMesh((offscreen,)),), fov_degrees=60.0)
        camera = renderer.camera(((0.0, 1.0, 3.0),), ((0.0, 1.0, 0.0),))
        actual = renderer.render(camera).data().tobytes()
        expected = bytearray()
        scale = math.tan(math.radians(60.0) / 2)
        for row in range(height):
            y = scale - (row + 0.5) * 2*scale/height
            for column in range(width):
                x = (column + 0.5) * 2*scale/height - scale*width/height
                sky = 0.5 + 0.5*y/math.sqrt(x*x + y*y + 1)
                expected.extend(int(c*255 + 0.5) for c in (0.18 + 0.22*sky, 0.25 + 0.30*sky, 0.38 + 0.42*sky))
        self.assertEqual(len(actual), len(expected))
        self.assertLessEqual(max(abs(a-b) for a, b in zip(actual, expected)), 1)

    @unittest.skipUnless(Device.DEFAULT.split(":")[0] in ("METAL", "CUDA"), "Requires Metal or CUDA")
    def test_bvh_and_tensor_frames_match_after_jit_capture(self):
        scene = lower_scene({
            "materials": {"red": {"color": [0.9, 0.2, 0.1]},
                          "ground": {"color": [0.6, 0.6, 0.6], "checker_color": [0.3, 0.3, 0.3]}},
            "nodes": [{"type": "sphere", "center": [-0.7, 1, 0], "radius": 0.8, "segments": 8, "rings": 4, "material": "red"},
                      {"type": "box", "center": [1, 0.7, -0.5], "size": [1, 1.4, 1], "material": "red"},
                      {"type": "quad", "vertices": [[-10, 0, -10], [-10, 0, 10], [10, 0, 10], [10, 0, -10]],
                       "material": "ground"}],
        })
        # Independent ragged trees include an empty middle scene and a smaller
        # final scene; flattened/global triangle IDs must shade the right world.
        scenes = (scene, TriangleMesh(()), TriangleMesh((self.triangle(0.5, (0.2, 0.8, 0.3)),)))
        views = (((3.2, 2.2, 4), (0, 0.6, 0)), ((-2, 1.5, 3), (0, 0.6, 0)),
                 ((0, 1, 3), (0, 1, 4)), ((0, 1, 3), (0, 1, 0)))
        for precision in ("fp32", "mixed-fp16"):
            with self.subTest(precision=precision):
                renderers = [RayTracer(35, 31, scenes=scenes, intersection=mode, precision=precision)
                             for mode in ("bvh", "tensor")]
                retained = []
                cameras = [None, None]
                for view_index, (eye, target) in enumerate(views):
                    frames = []
                    for index, renderer in enumerate(renderers):
                        next_camera = renderer.camera((eye,)*len(scenes), (target,)*len(scenes))
                        if view_index < 2:
                            cameras[index] = next_camera
                        else:
                            cameras[index].assign(next_camera).realize()
                        camera = cameras[index]
                        first = renderer.render(camera).data().tobytes()
                        for _ in range(3):
                            replay = renderer.render(camera).data().tobytes()
                            self.assertLessEqual(max(abs(a-b) for a, b in zip(first, replay)), 1)
                        saved = renderer.render(camera).clone().realize()
                        retained.append((saved, saved.data().tobytes()))
                        frames.append(replay)
                    self.assertLessEqual(max(abs(a-b) for a, b in zip(*frames)), 1)
                    for saved, expected in retained:
                        self.assertEqual(saved.data().tobytes(), expected)


if __name__ == "__main__":
    unittest.main()
