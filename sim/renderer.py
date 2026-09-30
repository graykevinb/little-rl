"""Single-primary-ray triangle renderer with a static BVH and GPU-resident output."""

import math

from tinygrad import Device, Tensor, TinyJit, dtypes

from sim.bvh import TRIANGLE_STRIDE, build_bvh
from sim.scene import DEMO_SCENE_PATH, TriangleMesh, Vec3, load_scene
from sim.triangle_kernel import trace_program


def _unit(v: Vec3) -> Vec3:
    length = math.sqrt(sum(x * x for x in v))
    if not math.isfinite(length) or length < 1e-8:
        raise ValueError("Camera direction/up must be finite and nonzero, and not parallel")
    return tuple(x / length for x in v)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


class RayTracer:
    """JIT-replayed, two-sided triangle intersections through a stackless BVH.

    Scene/resolution/FOV are fixed at construction; camera is a dynamic GPU input.
    render() returns a realized (height, width, 3) uint8 device tensor. JIT replay
    reuses its output storage: consume or clone it before the next render. One
    instance is not reentrant. Host transfer is explicit via tensor.data().
    """

    def __init__(self, width: int = 128, height: int = 128,
                 scene: TriangleMesh | None = None,
                 fov_degrees: float = 60.0, device: str | None = None):
        if width <= 0 or height <= 0 or not 0 < fov_degrees < 180:
            raise ValueError("Positive dimensions and 0 < FOV < 180 are required")
        self.width, self.height = width, height
        self.device = Device.canonicalize(device)
        self.scene = scene if scene is not None else load_scene(DEMO_SCENE_PATH)
        bvh = build_bvh(self.scene)
        # Nonempty storage for the empty-scene case; node_count=0 skips traversal.
        self.triangles = Tensor(bvh.triangles or ((0.0,) * TRIANGLE_STRIDE,), device=self.device, dtype=dtypes.float32).realize()
        self.bounds = Tensor(bvh.bounds or ((0.0,) * 6,), device=self.device, dtype=dtypes.float32).realize()
        self.nodes = Tensor(bvh.nodes or ((0, 0, 0),), device=self.device, dtype=dtypes.int32).realize()
        self._program = trace_program(self.device, width * height, len(bvh.nodes))

        # Pixel-center pinhole rays. Normalize once, not on every frame.
        scale = math.tan(math.radians(fov_degrees) / 2)
        x = ((Tensor.arange(width, dtype=dtypes.float32).to(self.device) + 0.5)
             * (2 * scale / height) - scale * width / height).reshape(1, width).expand(height, width)
        y = (scale - (Tensor.arange(height, dtype=dtypes.float32).to(self.device) + 0.5)
             * (2 * scale / height)).reshape(height, 1).expand(height, width)
        inv_length = (x*x + y*y + 1).rsqrt()
        # Raw kernels require real float32 storage, even for constant pinhole rays.
        self.rays = Tensor.stack(x * inv_length, y * inv_length, inv_length, dim=-1).cast(dtypes.float32).clone(self.device).realize()
        self._render = TinyJit(self._trace)

    def camera(self, eye: Vec3 = (3.2, 2.2, 4.0), target: Vec3 = (0.0, 0.6, 0.0),
               up: Vec3 = (0.0, 1.0, 0.0)) -> Tensor:
        """Create a realized float32 (4, 3) camera: eye, right, up, forward."""
        if not all(math.isfinite(x) for x in eye):
            raise ValueError("Camera position must be finite")
        forward = _unit(tuple(b - a for a, b in zip(eye, target)))
        right = _unit(_cross(forward, up))
        camera_up = _cross(right, forward)
        return Tensor([eye, right, camera_up, forward], device=self.device, dtype=dtypes.float32).realize()

    def render(self, camera: Tensor) -> Tensor:
        """Render an orthonormal camera produced by camera(), without a CPU copy."""
        if camera.shape != (4, 3) or camera.dtype != dtypes.float32 or camera.device != self.device:
            raise ValueError(f"Camera must be float32 (4, 3) on {self.device}")
        return self._render(camera)

    def synchronize(self) -> None:
        Device[self.device].synchronize()

    def _trace(self, camera: Tensor) -> Tensor:
        output = Tensor.empty(self.height, self.width, 3, device=self.device, dtype=dtypes.uint8)
        return output.custom_kernel(camera, self.rays, self.triangles, self.bounds, self.nodes,
                                    fxn=self._program)[0].realize()
