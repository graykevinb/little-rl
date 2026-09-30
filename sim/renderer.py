"""Single-primary-ray renderer for small static scenes; no shadows or secondary rays."""

import math
from dataclasses import dataclass

from tinygrad import Device, Tensor, TinyJit, dtypes

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Sphere:
    center: Vec3
    radius: float
    color: Vec3  # Linear RGB, each component in [0, 1].


DEMO_SCENE = (
    Sphere((-1.1, 0.65, 0.0), 0.65, (0.9, 0.22, 0.12)),
    Sphere((0.6, 0.85, -0.5), 0.85, (0.12, 0.45, 0.9)),
    Sphere((1.5, 0.4, 1.0), 0.4, (0.25, 0.85, 0.3)),
)


def _unit(v: Vec3) -> Vec3:
    length = math.sqrt(sum(x * x for x in v))
    if not math.isfinite(length) or length < 1e-8:
        raise ValueError("Camera direction/up must be finite and nonzero, and not parallel")
    return tuple(x / length for x in v)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


class RayTracer:
    """JIT-compiled analytic spheres plus a checkerboard plane at y=0.

    Scene/resolution/FOV are fixed at construction; camera is a dynamic GPU input.
    render() returns a realized (height, width, 3) uint8 device tensor. JIT replay
    reuses its output storage: consume or clone it before the next render. One
    instance is not reentrant. Host transfer is explicit via tensor.data().
    """

    def __init__(self, width: int = 128, height: int = 128,
                 spheres: tuple[Sphere, ...] = DEMO_SCENE,
                 fov_degrees: float = 60.0, device: str | None = None):
        if width <= 0 or height <= 0 or not 0 < fov_degrees < 180:
            raise ValueError("Positive dimensions and 0 < FOV < 180 are required")
        self.width, self.height = width, height
        self.device = Device.canonicalize(device)
        self.spheres = tuple(spheres)
        for sphere in self.spheres:
            if not math.isfinite(sphere.radius) or sphere.radius <= 0:
                raise ValueError("Sphere radius must be finite and positive")
            if not all(math.isfinite(x) for x in sphere.center):
                raise ValueError("Sphere centers must be finite")
            if not all(0 <= x <= 1 for x in sphere.color):
                raise ValueError("Sphere RGB components must be in [0, 1]")

        # Pixel-center pinhole rays. Normalize once, not on every frame.
        scale = math.tan(math.radians(fov_degrees) / 2)
        x = ((Tensor.arange(width, dtype=dtypes.float32).to(self.device) + 0.5)
             * (2 * scale / height) - scale * width / height).reshape(1, width).expand(height, width)
        y = (scale - (Tensor.arange(height, dtype=dtypes.float32).to(self.device) + 0.5)
             * (2 * scale / height)).reshape(height, 1).expand(height, width)
        inv_length = (x*x + y*y + 1).rsqrt()
        self.rays = Tensor.stack(x * inv_length, y * inv_length, inv_length).contiguous().realize()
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
        rx, ry, rz = self.rays[0], self.rays[1], self.rays[2]
        dx = rx*camera[1, 0] + ry*camera[2, 0] + rz*camera[3, 0]
        dy = rx*camera[1, 1] + ry*camera[2, 1] + rz*camera[3, 1]
        dz = rx*camera[1, 2] + ry*camera[2, 2] + rz*camera[3, 2]
        ox, oy, oz = camera[0, 0], camera[0, 1], camera[0, 2]
        epsilon, far = 1e-4, 1e6
        # Safe denominator also handles horizontal rays and cameras on the plane.
        plane_t = -oy / (dy.abs() > 1e-8).where(dy, 1.0)
        plane_hit = (dy.abs() > 1e-8) & (plane_t > epsilon) & (plane_t < far)
        nearest = plane_hit.where(plane_t, far)
        px, pz = ox + plane_t*dx, oz + plane_t*dz
        checker = ((px.floor() + pz.floor()).cast(dtypes.int32) % 2) == 0
        ground = checker.where(0.65, 0.35)
        # Unit directional light, with ambient fill. No shadow rays.
        lx, ly, lz = -0.4364357805, 0.8728715609, 0.2182178902
        ground = ground * (0.2 + 0.8 * ly)
        sky = (dy * 0.5 + 0.5).clip(0, 1)
        red = plane_hit.where(ground, 0.18 + 0.22*sky)
        green = plane_hit.where(ground, 0.25 + 0.30*sky)
        blue = plane_hit.where(ground, 0.38 + 0.42*sky)

        # Unroll small scenes: no per-ray object arrays or acceleration structure.
        # Large scenes need a BVH rather than increasing this linear scan.
        for sphere in self.spheres:
            cx, cy, cz = sphere.center
            sx, sy, sz = ox-cx, oy-cy, oz-cz
            b = sx*dx + sy*dy + sz*dz
            c = sx*sx + sy*sy + sz*sz - sphere.radius*sphere.radius
            discriminant = b*b - c  # Unit rays: quadratic coefficient a = 1.
            root = discriminant.maximum(0).sqrt()
            near_t, far_t = -b-root, -b+root
            t = (near_t > epsilon).where(near_t, far_t)
            hit = (discriminant >= 0) & (t > epsilon) & (t < nearest)
            diffuse = ((sx+t*dx)*lx + (sy+t*dy)*ly + (sz+t*dz)*lz) / sphere.radius
            shade = 0.2 + 0.8*diffuse.clip(0, 1)
            red = hit.where(shade*sphere.color[0], red)
            green = hit.where(shade*sphere.color[1], green)
            blue = hit.where(shade*sphere.color[2], blue)
            nearest = hit.where(t, nearest)

        return (Tensor.stack(red, green, blue, dim=-1).clip(0, 1) * 255 + 0.5).cast(dtypes.uint8).contiguous().realize()
