"""Tensor ray generation and shading, with selectable BVH or Tensor intersections."""

import math
from collections.abc import Sequence

from tinygrad import Context, Device, Tensor, TinyJit, dtypes

from sim.bvh import MetalBVH
from sim.scene import TriangleMesh, Vec3, demo_scene


def _unit(v: Vec3) -> Vec3:
    length = math.sqrt(sum(x * x for x in v))
    if not math.isfinite(length) or length < 1e-8:
        raise ValueError("Camera direction/up must be finite and nonzero, and not parallel")
    return tuple(x / length for x in v)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _cross_tensor(a: Tensor, b: Tensor) -> Tensor:
    return Tensor.stack(a[..., 1]*b[..., 2] - a[..., 2]*b[..., 1],
                        a[..., 2]*b[..., 0] - a[..., 0]*b[..., 2],
                        a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0], dim=-1)


def _camera_rows(eye: Vec3, target: Vec3, up: Vec3) -> tuple[Vec3, ...]:
    if not all(math.isfinite(x) for x in eye):
        raise ValueError("Camera position must be finite")
    forward = _unit(tuple(b - a for a, b in zip(eye, target)))
    right = _unit(_cross(forward, up))
    return eye, right, _cross(right, forward), forward


def _intersection_mode(device: str, mode: str) -> str:
    if mode not in ("auto", "tensor", "bvh"):
        raise ValueError("intersection must be auto, tensor, or bvh")
    metal = device.split(":")[0] == "METAL"
    mode = ("bvh" if metal else "tensor") if mode == "auto" else mode
    if mode == "bvh" and not metal:
        raise ValueError("BVH intersections require METAL; use tensor on other backends")
    return mode


_geometry_preparations = {}
_ray_preparations = {}


def _preparation_destination(shape, dtype, device):
    """Own and allocate writable storage before TinyJit input preparation."""
    destination = Tensor.empty(*shape, dtype=dtype, device=device)
    destination.uop.buffer.ensure_allocated()
    return destination


def _execute_preparation(execute, inputs, destinations):
    # Match rollout's concrete-public-buffer convention. Restoring wrappers
    # after capture's alias rewrites does not copy or initialize device data.
    identities = tuple(tensor.uop for tensor in destinations)
    execute(*inputs, *destinations)
    for tensor, identity in zip(destinations, identities, strict=True):
        tensor.uop = identity


def _prepare_geometry(vertices, smooth, vertex_normals, v0, e1, e2, det_epsilon, normals):
    """Original FP32 geometry calculations, with the same realization boundaries."""
    # Destinations already own contiguous storage; no intermediate copies.
    v0.assign(vertices[:, 0]).realize()
    e1.assign(vertices[:, 1] - v0).realize()
    e2.assign(vertices[:, 2] - v0).realize()
    face_normals = _cross_tensor(e1, e2)
    area = face_normals.square().sum(axis=-1).sqrt()
    det_epsilon.assign(area * 1e-8).realize()
    flat_normals = face_normals / area.unsqueeze(-1)
    normals.assign(smooth.reshape(-1, 1, 1).where(
        vertex_normals, flat_normals.unsqueeze(1)).cast(normals.dtype)).realize()


def _prepare_rays(parameters, destination):
    """Original pixel-center FP32 arithmetic; FOV constants are current inputs."""
    height, width = destination.shape[:2]
    factor, offset, scale = parameters[0], parameters[1], parameters[2]
    x = ((Tensor.arange(width, dtype=dtypes.float32).to(destination.device) + 0.5)
         * factor - offset).reshape(1, width).expand(height, width)
    y = (scale - (Tensor.arange(height, dtype=dtypes.float32).to(destination.device) + 0.5)
         * factor).reshape(height, 1).expand(height, width)
    inv_length = (x*x + y*y + 1).rsqrt()
    destination.assign(Tensor.stack(x * inv_length, y * inv_length, inv_length, dim=-1).cast(dtypes.float32)).realize()


class RayTracer:
    """JIT-replayed triangle renderer; only the Metal BVH hit query is custom.

    Scene/resolution/FOV are fixed at construction; camera is a dynamic GPU input.
    render() returns a realized (height, width, 3) uint8 device tensor. JIT replay
    reuses its output storage: consume or clone it before the next render. One
    instance is not reentrant. Host transfer is explicit via tensor.data().

    Geometry-derived buffers and rays use shared structural preparation captures
    with independently owned destinations. Raw geometry/material/FOV staging,
    CPU BVH construction, allocation and camera uploads remain outside capture.
    Shared preparation executions are not reentrant.
    """

    def __init__(self, width: int = 128, height: int = 128,
                 scene: TriangleMesh | None = None,
                 fov_degrees: float = 60.0, device: str | None = None, intersection: str = "auto",
                 precision: str = "fp32"):
        if width <= 0 or height <= 0 or not 0 < fov_degrees < 180:
            raise ValueError("Positive dimensions and 0 < FOV < 180 are required")
        if precision not in ("fp32", "mixed-fp16"):
            raise ValueError("precision must be fp32 or mixed-fp16")
        self.precision = precision
        self._shading_dtype = dtypes.float16 if precision == "mixed-fp16" else dtypes.float32
        self.width, self.height = width, height
        self.device = Device.canonicalize(device)
        self.intersection = _intersection_mode(self.device, intersection)
        self.scene = scene if scene is not None else demo_scene()
        if self.scene.triangles:
            triangles = self.scene.triangles
            vertices = Tensor([(t.v0, t.v1, t.v2) for t in triangles],
                              device=self.device, dtype=dtypes.float32).realize()
            smooth = Tensor([t.normals is not None for t in triangles], device=self.device, dtype=dtypes.bool).realize()
            normals = Tensor([t.normals or ((0.0, 0.0, 0.0),) * 3 for t in triangles],
                             device=self.device, dtype=dtypes.float32).realize()
            count = len(triangles)
            self.v0, self.e1, self.e2 = tuple(
                _preparation_destination((count, 3), dtypes.float32, self.device) for _ in range(3))
            self.det_epsilon = _preparation_destination((count,), dtypes.float32, self.device)
            self.normals = _preparation_destination((count, 3, 3), self._shading_dtype, self.device)
            key = (self.device, count, self._shading_dtype)
            with Context(DEV=self.device, TRAINING=0, TRACEMETA=0):
                if key not in _geometry_preparations:
                    _geometry_preparations[key] = TinyJit(_prepare_geometry)
                _execute_preparation(_geometry_preparations[key], (vertices, smooth, normals),
                                     (self.v0, self.e1, self.e2, self.det_epsilon, self.normals))
            self.colors = Tensor([t.color for t in triangles], device=self.device, dtype=self._shading_dtype).realize()
            self.checker_colors = Tensor([t.checker_color or t.color for t in triangles],
                                         device=self.device, dtype=self._shading_dtype).realize()
            self.checker_scale = Tensor([t.checker_scale for t in triangles], device=self.device, dtype=dtypes.float32).realize()
        self.bvh = MetalBVH(self.scene, self.device) if self.intersection == "bvh" else None

        # Preserve the original host-computed scalar constants before FP32
        # staging; computing these from a rounded device scale changes rounding.
        scale = math.tan(math.radians(fov_degrees) / 2)
        parameters = Tensor([2 * scale / height, scale * width / height, scale],
                            device=self.device, dtype=dtypes.float32).realize()
        self.rays = _preparation_destination((height, width, 3), dtypes.float32, self.device)
        key = (self.device, width, height)
        with Context(DEV=self.device, TRAINING=0, TRACEMETA=0):
            if key not in _ray_preparations:
                _ray_preparations[key] = TinyJit(_prepare_rays)
            _execute_preparation(_ray_preparations[key], (parameters,), (self.rays,))
        self._render = TinyJit(self._trace)

    def camera(self, eye: Vec3 = (3.2, 2.2, 4.0), target: Vec3 = (0.0, 0.6, 0.0),
               up: Vec3 = (0.0, 1.0, 0.0)) -> Tensor:
        """Create a realized float32 (4, 3) camera: eye, right, up, forward."""
        return Tensor(_camera_rows(eye, target, up), device=self.device, dtype=dtypes.float32).realize()

    def render(self, camera: Tensor) -> Tensor:
        """Render an orthonormal camera produced by camera(), without a CPU copy."""
        if camera.shape != (4, 3) or camera.dtype != dtypes.float32 or camera.device != self.device:
            raise ValueError(f"Camera must be float32 (4, 3) on {self.device}")
        return self._render_frame(camera)

    def _render_frame(self, camera: Tensor) -> Tensor:
        image = self._render(camera)
        if self.intersection == "bvh" and self._render.cnt == 2:
            # Install only on this renderer's captured graphs, not the global backend.
            from sim.metal_replay import _enable_queued_replay

            _enable_queued_replay(self._render)
        return image

    def synchronize(self) -> None:
        Device[self.device].synchronize()

    def _trace(self, camera: Tensor) -> Tensor:
        rays = self.rays.reshape(-1, 3)
        if self.bvh is not None:
            direction = (rays.unsqueeze(-1) * camera[1:4].unsqueeze(0)).sum(axis=1)
            hits = self.bvh.intersect(camera[0], direction) if self.scene.triangles else None
            rgb = self._shade(direction, camera[0], hits)
        else:
            # Reference path: bound pairwise intermediates by ray tile size.
            tiles = [self._trace_rays(rays[start:start+1024], camera) for start in range(0, self.width*self.height, 1024)]
            rgb = Tensor.cat(*tiles, dim=0)
        return (rgb.cast(dtypes.float32).reshape(self.height, self.width, 3).clip(0, 1) * 255 + 0.5).cast(dtypes.uint8).contiguous().realize()

    def _trace_rays(self, rays: Tensor, camera: Tensor) -> Tensor:
        direction = (rays.unsqueeze(-1) * camera[1:4].unsqueeze(0)).sum(axis=1)
        hits = self._tensor_hits(direction, camera[0]) if self.scene.triangles else None
        return self._shade(direction, camera[0], hits)

    def _tensor_hits(self, direction: Tensor, origin: Tensor,
                     start: int = 0, stop: int | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:

        # Broadcast (rays, 1, 3) against (1, triangles, 3).
        # Two-sided Möller–Trumbore; parallel rays use a safe denominator.
        v0, e1, e2 = self.v0[start:stop], self.e1[start:stop], self.e2[start:stop]
        epsilon = self.det_epsilon[start:stop]
        p = _cross_tensor(direction.unsqueeze(1), e2.unsqueeze(0))
        determinant = (e1.unsqueeze(0) * p).sum(axis=-1)
        nonparallel = determinant.abs() > epsilon.unsqueeze(0)
        inverse = nonparallel.where(determinant, 1.0).reciprocal()
        s = origin.unsqueeze(0) - v0
        u = (s.unsqueeze(0) * p).sum(axis=-1) * inverse
        q = _cross_tensor(s, e1)
        v = (direction.unsqueeze(1) * q.unsqueeze(0)).sum(axis=-1) * inverse
        distance = (e2 * q).sum(axis=-1).unsqueeze(0) * inverse
        valid = nonparallel & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.000001)
        valid = valid & (distance > 1e-4) & (distance < 1e6)
        distances = valid.where(distance, 1e6)
        nearest = distances.min(axis=1)
        index = distances.argmin(axis=1)
        selection = index.unsqueeze(1)
        hit_u = u.gather(1, selection).squeeze(1)
        hit_v = v.gather(1, selection).squeeze(1)
        return nearest, (nearest < 1e6).where(index + start, -1), hit_u, hit_v

    def _shade(self, direction: Tensor, origin: Tensor, hits: tuple[Tensor, Tensor, Tensor, Tensor] | None) -> Tensor:
        sky = (direction[:, 1] * 0.5 + 0.5).clip(0, 1)
        background = Tensor.stack(0.18 + 0.22*sky, 0.25 + 0.30*sky, 0.38 + 0.42*sky, dim=-1).cast(self._shading_dtype)
        if hits is None:
            return background
        nearest, triangle_id, hit_u, hit_v = hits
        # A miss is -1; only gather an in-range triangle before applying the mask.
        index = triangle_id.maximum(0)

        normals = self.normals[index]
        # Geometric barycentrics stay FP32; only their shading weights are rounded.
        weight0 = (1 - hit_u - hit_v).cast(self._shading_dtype).unsqueeze(1)
        weight1, weight2 = (weight.cast(self._shading_dtype).unsqueeze(1) for weight in (hit_u, hit_v))
        normal = normals[:, 0] * weight0 + normals[:, 1] * weight1 + normals[:, 2] * weight2
        # The small-norm guard cannot be represented in FP16. Accumulate and
        # normalize in FP32, then return to FP16 for lighting in mixed mode.
        normal = normal.cast(dtypes.float32)
        normal = (normal * normal.square().sum(axis=-1, keepdim=True).maximum(1e-20).rsqrt()).cast(self._shading_dtype)
        diffuse = (-0.4364357805*normal[:, 0] + 0.8728715609*normal[:, 1] + 0.2182178902*normal[:, 2]).clip(0, 1)
        position = origin + direction * nearest.unsqueeze(1)
        scale = self.checker_scale[index]
        checker = ((position[:, 0]/scale).floor() + (position[:, 2]/scale).floor()) % 2 != 0
        color = checker.unsqueeze(1).where(self.checker_colors[index], self.colors[index])
        rgb = color * (0.2 + 0.8*diffuse).unsqueeze(1)
        return (triangle_id >= 0).unsqueeze(1).where(rgb, background)


class BatchedRayTracer(RayTracer):
    """One fixed-size batch of independent scenes, not multiple views of one world.

    Shared resolution/FOV; separate scene geometry, materials, and cameras.
    render() returns reusable device-resident RGB8 storage shaped (B, H, W, 3).
    Metal uses one forest intersection dispatch; CPU uses scene-local Tensor tiles.
    """

    def __init__(self, width: int = 128, height: int = 128, *,
                 scenes: Sequence[TriangleMesh], fov_degrees: float = 60.0,
                 device: str | None = None, intersection: str = "auto", precision: str = "fp32"):
        self.scenes = tuple(scenes)
        if not self.scenes or not all(isinstance(scene, TriangleMesh) for scene in self.scenes):
            raise ValueError("scenes must be a nonempty sequence of TriangleMesh values")
        mode = _intersection_mode(Device.canonicalize(device), intersection)
        self.batch_size = len(self.scenes)
        offsets = [0]
        for scene in self.scenes:
            offsets.append(offsets[-1] + len(scene.triangles))
        self._triangle_offsets = tuple(offsets)
        # Share packing/shading conventions, but never build a BVH over the union:
        # the forest below preserves scene-local traversal even at identical coordinates.
        mesh = TriangleMesh(tuple(t for scene in self.scenes for t in scene.triangles))
        super().__init__(width, height, mesh, fov_degrees, device, intersection="tensor", precision=precision)
        self.intersection = mode
        self.bvh = MetalBVH(self.scenes, self.device) if mode == "bvh" else None

    def camera(self, eyes: Sequence[Vec3] | None = None, targets: Sequence[Vec3] | None = None,
               ups: Sequence[Vec3] | None = None) -> Tensor:
        """Upload one eye/right/up/forward frame per scene as float32 (B, 4, 3)."""
        eyes = tuple(eyes) if eyes is not None else ((3.2, 2.2, 4.0),) * self.batch_size
        targets = tuple(targets) if targets is not None else ((0.0, 0.6, 0.0),) * self.batch_size
        ups = tuple(ups) if ups is not None else ((0.0, 1.0, 0.0),) * self.batch_size
        if any(len(values) != self.batch_size for values in (eyes, targets, ups)):
            raise ValueError(f"Expected {self.batch_size} eyes, targets, and up vectors")
        rows = [_camera_rows(eye, target, up) for eye, target, up in zip(eyes, targets, ups)]
        return Tensor(rows, device=self.device, dtype=dtypes.float32).realize()

    def render(self, cameras: Tensor) -> Tensor:
        """Enqueue all independent scene images; no host loop or readback on replay."""
        if cameras.shape != (self.batch_size, 4, 3) or cameras.dtype != dtypes.float32 or cameras.device != self.device:
            raise ValueError(f"Cameras must be float32 ({self.batch_size}, 4, 3) on {self.device}")
        return self._render_frame(cameras)

    def _trace(self, cameras: Tensor) -> Tensor:
        pixels = self.width * self.height
        rays = self.rays.reshape(pixels, 3)
        if self.bvh is not None:
            # (B, pixels, camera-basis-vector, xyz) -> (B, pixels, xyz).
            direction = (rays.reshape(1, pixels, 3, 1) * cameras[:, 1:4].unsqueeze(1)).sum(axis=2)
            hits = self.bvh.intersect_batch(cameras[:, 0], direction) if self.scene.triangles else None
            origins = cameras[:, 0].unsqueeze(1).expand(self.batch_size, pixels, 3).reshape(-1, 3)
            rgb = self._shade(direction.reshape(-1, 3), origins, hits)
        else:
            # This loop builds the reference graph only during warmup/capture.
            # Each tile tests only its scene's triangle slice; no padded candidates.
            tiles = []
            for scene_index, scene in enumerate(self.scenes):
                origin = cameras[scene_index, 0]
                start, stop = self._triangle_offsets[scene_index:scene_index+2]
                for pixel in range(0, pixels, 1024):
                    direction = (rays[pixel:pixel+1024].unsqueeze(-1)
                                 * cameras[scene_index, 1:4].unsqueeze(0)).sum(axis=1)
                    hits = self._tensor_hits(direction, origin, start, stop) if scene.triangles else None
                    tiles.append(self._shade(direction, origin, hits))
            rgb = Tensor.cat(*tiles, dim=0)
        return (rgb.cast(dtypes.float32).reshape(self.batch_size, self.height, self.width, 3).clip(0, 1)
                * 255 + 0.5).cast(dtypes.uint8).contiguous().realize()
