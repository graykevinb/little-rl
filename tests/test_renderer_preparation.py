"""Consumer-visible preparation replay, precision and retained-world checks.

Controller execution only, under the shared training lock with JIT=2/JITBEAM=2.
The oracle bypasses constructors and prepares original eager device tensors;
it never calls the candidate geometry/ray preparation functions.
"""

import math
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tinygrad import Context, Device, Tensor, TinyJit, dtypes

from sim.bvh import MetalBVH
from sim.renderer import BatchedRayTracer
from sim.scene import Triangle, TriangleMesh
from train.rollout import grayscale


def backends():
    return [("CPU", "tensor")] + ([("METAL", "tensor"), ("METAL", "bvh")]
                                   if Device.DEFAULT.split(":")[0] == "METAL" else [])


def forbid_readback():
    stack = ExitStack()
    for name in ("item", "data", "numpy", "tolist"):
        stack.enter_context(patch.object(Tensor, name, side_effect=AssertionError("Preparation host readback")))
    return stack


def eager_renderer(scenes, width, height, fov, device, precision, intersection):
    """Independent original eager preparation, unchanged tracing/shading backend."""
    renderer = BatchedRayTracer.__new__(BatchedRayTracer)
    renderer.scenes = tuple(scenes)
    renderer.batch_size = len(scenes)
    offsets = [0]
    for scene in scenes:
        offsets.append(offsets[-1] + len(scene.triangles))
    renderer._triangle_offsets = tuple(offsets)
    renderer.scene = TriangleMesh(tuple(triangle for scene in scenes for triangle in scene.triangles))
    renderer.width, renderer.height = width, height
    renderer.device = Device.canonicalize(device)
    renderer.precision, renderer.intersection = precision, intersection
    renderer._shading_dtype = dtypes.float16 if precision == "mixed-fp16" else dtypes.float32
    if renderer.scene.triangles:
        triangles = renderer.scene.triangles
        vertices = Tensor([(triangle.v0, triangle.v1, triangle.v2) for triangle in triangles],
                          device=device, dtype=dtypes.float32).realize()
        renderer.v0 = vertices[:, 0].contiguous().realize()
        renderer.e1 = (vertices[:, 1] - renderer.v0).contiguous().realize()
        renderer.e2 = (vertices[:, 2] - renderer.v0).contiguous().realize()
        a, b = renderer.e1, renderer.e2
        face_normals = Tensor.stack(a[..., 1]*b[..., 2] - a[..., 2]*b[..., 1],
                                    a[..., 2]*b[..., 0] - a[..., 0]*b[..., 2],
                                    a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0], dim=-1)
        area = face_normals.square().sum(axis=-1).sqrt()
        renderer.det_epsilon = (area * 1e-8).realize()
        flat_normals = face_normals / area.unsqueeze(-1)
        smooth = Tensor([triangle.normals is not None for triangle in triangles], device=device, dtype=dtypes.bool)
        normals = Tensor([triangle.normals or ((0.0, 0.0, 0.0),) * 3 for triangle in triangles],
                         device=device, dtype=dtypes.float32)
        renderer.normals = smooth.reshape(-1, 1, 1).where(normals, flat_normals.unsqueeze(1)).cast(
            renderer._shading_dtype).contiguous().realize()
        renderer.colors = Tensor([triangle.color for triangle in triangles], device=device,
                                 dtype=renderer._shading_dtype).realize()
        renderer.checker_colors = Tensor([triangle.checker_color or triangle.color for triangle in triangles],
                                         device=device, dtype=renderer._shading_dtype).realize()
        renderer.checker_scale = Tensor([triangle.checker_scale for triangle in triangles],
                                        device=device, dtype=dtypes.float32).realize()
    renderer.bvh = MetalBVH(scenes, device) if intersection == "bvh" else None
    scale = math.tan(math.radians(fov) / 2)
    x = ((Tensor.arange(width, dtype=dtypes.float32).to(device) + 0.5)
         * (2 * scale / height) - scale * width / height).reshape(1, width).expand(height, width)
    y = (scale - (Tensor.arange(height, dtype=dtypes.float32).to(device) + 0.5)
         * (2 * scale / height)).reshape(height, 1).expand(height, width)
    inverse_length = (x*x + y*y + 1).rsqrt()
    renderer.rays = Tensor.stack(x * inverse_length, y * inverse_length, inverse_length, dim=-1).cast(
        dtypes.float32).clone(device).realize()
    renderer._render = TinyJit(renderer._trace)
    return renderer


def changed_scenes(counts, generation):
    scenes = []
    for scene_index, count in enumerate(counts):
        triangles = []
        for index in range(count):
            # Tilted, nondegenerate surfaces exercise edges/area/flat normals;
            # alternating supplied normals change the smooth-mask input too.
            shift = 0.12 * generation + 0.18 * scene_index
            z = 0.27 * generation - 0.6 * index
            vertices = ((-1.6 + shift, -1.2, z),
                        (1.4 + shift, -1.0 + 0.06 * generation, z + 0.19),
                        (-0.2 + shift, 1.5, z - 0.13 - 0.03 * generation))
            normals = (((0.0, 0.6, 0.8), (0.3, 0.4, 0.85), (-0.2, 0.8, 0.7))
                       if (index + generation) % 2 else None)
            color = (0.2 + 0.11 * generation, 0.3 + 0.07 * scene_index, 0.8 - 0.1 * generation)
            checker = ((0.8 - 0.08 * generation, 0.2 + 0.04 * generation, 0.15 + 0.1 * index)
                       if (generation + scene_index) % 2 else None)
            triangles.append(Triangle(*vertices, color, checker, 0.37 + 0.11 * generation + 0.09 * index, normals))
        scenes.append(TriangleMesh(tuple(triangles)))
    return tuple(scenes)


def cameras(renderer):
    eyes = tuple((0.11 * index - 0.15, 0.17 * index, 3.7 + 0.13 * index)
                 for index in range(renderer.batch_size))
    toward = tuple((x + 0.07, y - 0.08, 0.0) for x, y, _ in eyes)
    away = tuple((x, y + 0.15, z + 1.0) for x, y, z in eyes)
    return renderer.camera(eyes, toward), renderer.camera(eyes, away)


class RendererPreparationTests(unittest.TestCase):
    def assert_frames(self, actual, expected, label):
        self.assertEqual(actual.shape, expected.shape, label)
        self.assertEqual(actual.dtype, dtypes.uint8, label)
        self.assertEqual(actual.device, expected.device, label)
        values, references = actual.flatten().tolist(), expected.flatten().tolist()
        for index, (value, reference) in enumerate(zip(values, references, strict=True)):
            # Existing renderer backend/analytic comparisons allow one RGB8
            # quantization unit; keep that bound, including mixed shading.
            self.assertLessEqual(abs(value - reference), 1, f"{label} RGB element {index}")
        actual_gray, expected_gray = grayscale(actual), grayscale(expected)
        self.assertEqual(actual_gray.shape, expected_gray.shape, label)
        self.assertEqual(actual_gray.dtype, dtypes.float32, label)
        for index, (value, reference) in enumerate(zip(actual_gray.flatten().tolist(),
                                                       expected_gray.flatten().tolist(), strict=True)):
            self.assertTrue(math.isfinite(value), f"{label} grayscale {index}")
            self.assertTrue(math.isfinite(reference), f"{label} grayscale reference {index}")
            self.assertLessEqual(abs(value - reference), 1 / 255 + 1e-6, f"{label} grayscale {index}")

    def check_interleaved(self, device, intersection, precision, workloads, empty=False):
        retained = []
        # One warm/capture followed by two changing-world replays per key.
        # Oracle construction does not advance either preparation cache.
        for generation in range(4):
            for key_index, (width, height, counts) in enumerate(workloads):
                label = f"{device}/{intersection}/{precision} generation {generation} workload {(width, height, counts)}"
                with self.subTest(label=label):
                    scenes = (tuple(TriangleMesh(()) for _ in counts) if empty else changed_scenes(counts, generation))
                    fov = 45.0 + 11.0 * generation + 3.0 * key_index
                    with forbid_readback():
                        renderer = BatchedRayTracer(width, height, scenes=scenes, fov_degrees=fov,
                                                    device=device, intersection=intersection, precision=precision)
                        oracle = eager_renderer(scenes, width, height, fov, device, precision, intersection)
                        toward, away = cameras(renderer)
                        expected_toward, expected_away = cameras(oracle)
                    for view, expected_view in ((toward, expected_toward), (toward, expected_toward),
                                                (away, expected_away), (toward, expected_toward)):
                        with forbid_readback():
                            actual = renderer.render(view).clone().realize()
                            expected = oracle.render(expected_view).clone().realize()
                        self.assert_frames(actual, expected, label)
                    with forbid_readback():
                        saved_gray = grayscale(actual).clone().realize()
                    retained.append((renderer, oracle, toward, expected_toward, actual, saved_gray,
                                     actual.data().tobytes(), saved_gray.data().tobytes()))
                    # Later preparation must not change any earlier renderer's
                    # geometry/normals/rays. Re-render those real instances and
                    # preserve independently saved consumer RGB/grayscale data.
                    for retained_index, (old, old_oracle, old_camera, oracle_camera,
                                         saved, saved_gray, rgb_bytes, gray_bytes) in enumerate(retained):
                        with forbid_readback():
                            replay = old.render(old_camera).clone().realize()
                            reference = old_oracle.render(oracle_camera).clone().realize()
                        self.assert_frames(replay, reference, f"{label} retained renderer {retained_index}")
                        self.assertEqual(saved.data().tobytes(), rgb_bytes, f"{label} saved RGB {retained_index}")
                        self.assertEqual(saved_gray.data().tobytes(), gray_bytes, f"{label} saved grayscale {retained_index}")

    def test_changed_ragged_worlds_precision_fov_and_retained_renderers_match_eager_preparation(self):
        for device, intersection in backends():
            for precision in ("fp32", "mixed-fp16"):
                with Context(DEV=device, TRAINING=0, TRACEMETA=0, JIT=2):
                    self.check_interleaved(device, intersection, precision,
                                           ((5, 3, (2, 0, 1)), (8, 5, (0, 3, 2, 0))))

    def test_all_empty_batches_and_single_pixel_rays_match_eager_preparation_after_replays(self):
        for device, intersection in backends():
            for precision in ("fp32", "mixed-fp16"):
                with Context(DEV=device, TRAINING=0, TRACEMETA=0, JIT=2):
                    self.check_interleaved(device, intersection, precision,
                                           ((1, 1, (0, 0)), (6, 2, (0, 0, 0))), empty=True)


if __name__ == "__main__":
    unittest.main()
