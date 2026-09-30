# rl-robot

Triangle ray tracing expressed entirely with ordinary tinygrad **Tensor operations** and **TinyJit**. Default output is **128×128 RGB8**. Uses tinygrad's selected backend; exercised on Metal and CPU. There are no handwritten Metal/C kernels or custom UOps.

## Run

```sh
uv sync
uv run main.py                         # writes render.png using sim/scenes/demo.toml
uv run main.py --scene sim/scenes/demo.toml --output scene.png
uv run main.py --benchmark             # 1,000 timed frames after 10 warmup frames
uv run main.py --benchmark --frames 10000
uv run main.py --scene my_scene.toml --benchmark
uv run main.py --width 256 --height 128 --device METAL
uv run main.py --device CPU
uv run python -m unittest discover -s tests -v
```

The benchmark excludes descriptor loading, triangulation, scene upload/precomputation, camera setup, ray precomputation, compilation, JIT capture, CPU readback, and PNG encoding. It synchronizes the device before and after the timed loop and reports FPS, amortized milliseconds/frame, and megapixels/second. It repeatedly renders a fixed camera: rendering throughput, not end-to-end observation latency or a varying-camera workload.

## Human-readable scenes

Scene files are TOML, parsed with the standard library. Define named materials, reusable object nodes, and a list of root nodes. Objects can contain groups, primitives, and references to other objects; each reference expands into its own transformed triangles.

```toml
[materials.red]
color = [0.9, 0.2, 0.1]

[materials.floor]
color = [0.65, 0.65, 0.65]
checker_color = [0.35, 0.35, 0.35]
checker_scale = 1.0

[objects.ball]
type = "sphere"
radius = 0.5
segments = 16
rings = 8
material = "red"

[objects.pedestal]
type = "box"
size = [1.0, 0.5, 1.0]
material = "red"

[objects.assembly]
type = "group"
children = [
    { object = "pedestal", translate = [0.0, 0.25, 0.0] },
    { object = "ball", translate = [0.0, 1.0, 0.0] },
]

[[nodes]]
object = "assembly"
translate = [-1.0, 0.0, 0.0]
rotate = [0.0, 30.0, 0.0]

[[nodes]]
object = "assembly"
translate = [1.0, 0.0, 0.0]
scale = [0.75, 0.75, 0.75]

[[nodes]]
type = "quad"
material = "floor"
vertices = [[-10, 0, -10], [-10, 0, 10], [10, 0, 10], [10, 0, -10]]
```

### Descriptor contract

Root fields `materials`, `objects`, and `nodes` are optional; an empty scene renders the sky. Unknown fields, invalid numbers, missing materials, unknown references, cycles (including unused object definitions), singular transforms, and degenerate geometry raise `ValueError` with a descriptor location.

| Node | Geometry fields | Lowering |
| --- | --- | --- |
| `type = "quad"` | `vertices`: four coplanar perimeter vertices, convex or concave | Two triangles; winding follows the perimeter |
| `type = "box"` | Positive `size = [x, y, z]`; optional `center`, default zero | Rectangular prism, 12 outward-facing triangles |
| `type = "sphere"` | Positive `radius`; optional `center`, default zero; `segments >= 3`, default 16; `rings >= 2`, default 8 | UV sphere, `2 * segments * (rings - 1)` triangles, smooth vertex normals |
| `type = "group"` | `children`: array of nodes | Recursively composes children |
| `object = "name"` | Named object reference, no `type` or geometry fields | Expands the referenced node with instance transforms/material |

Every node accepts `translate`, `rotate`, and `scale`, each a three-component vector. Rotation is in **degrees**, applied X, then Y, then Z. Local transforms are `T @ Rz @ Ry @ Rx @ S`; world transforms are `parent @ local`. Scale defaults to ones, translation/rotation to zero. Nonuniform and negative nonzero scales are supported: smooth normals use inverse transpose, and mirrored winding is corrected. All positions/normals are baked into world-space triangles before rendering.

Each primitive needs a `material`, either directly or through a group/reference override. An explicitly material-bearing group/reference overrides **all** descendant materials; the outermost override wins. Otherwise a primitive's own material applies. This allows recoloring reusable objects without modifying their definitions. Nested groups can use inline `children` arrays or TOML `[[nodes.children]]` / `[[objects.NAME.children]]` tables.

Materials require linear `color = [r, g, b]`, each component in `[0, 1]`. Optional `checker_color` and positive `checker_scale` define a checker using world-space `floor(x / scale) + floor(z / scale)` parity; checkers are not object-local textures.

The existing demo is entirely described in `sim/scenes/demo.toml`: a reusable unit sphere instanced three times inside a reusable group, plus a checker quad. It lowers to **674 triangles**. The old infinite ground plane is now a finite 2,000×2,000 quad at `y=0`; sphere silhouettes follow their tessellation.

## Simulation API

```python
from sim.renderer import RayTracer
from sim.scene import load_scene

mesh = load_scene("sim/scenes/demo.toml")
renderer = RayTracer(scene=mesh)
camera = renderer.camera(eye=(3.2, 2.2, 4.0), target=(0.0, 0.6, 0.0))
image = renderer.render(camera)  # realized uint8 Tensor: (128, 128, 3)
# Keep image on the device for subsequent tinygrad operations.
pixels = image.data().tobytes()  # explicit synchronized CPU readback
```

`lower_scene(descriptor)` also accepts the equivalent Python dictionary. `Triangle` and `TriangleMesh` in `sim.scene` allow direct mesh construction; direct callers must supply valid triangle/material data and unit vertex normals when present. The old `Sphere`, `DEMO_SCENE`, and `spheres=` rendering API and all analytic intersection code have been removed.

`camera()` creates a realized float32 `(4, 3)` tensor containing eye/right/up/forward. Camera values are dynamic JIT inputs: new cameras do not require rebuilding the renderer. Scene geometry, resolution, and FOV are fixed at construction. `render()` enqueues device work; use `synchronize()` when timing completion.

**Output lifetime:** TinyJit reuses output storage on replay. Consume each frame before the next render, or use `image.clone().realize()` to keep an independent frame. A renderer instance is not reentrant.

## Rendering / performance

- One normalized primary ray per pixel, two-sided Möller–Trumbore triangle intersections, nearest-hit selection, and a sky gradient. Ray interval is `(1e-4, 1e6)` world units.
- Brute-force ray/triangle intersections are broadcast in tiles of at most 1,024 rays, followed by nearest-distance/index reductions. Pairwise intermediates scale with tile rays × scene triangles, rather than full image pixels × triangles. Total intersection work remains linear in triangle count per pixel; there is no BVH.
- Intersection, nearest-hit selection, barycentric normal interpolation, material lookup, checker evaluation, shading, and RGB8 conversion all use standard Tensor operations. Tinygrad generates the backend kernels and TinyJit replays them. Geometry and pixel rays are precomputed once, with no per-frame host image copies or scene uploads.
- Ambient plus directional diffuse lighting. Spheres interpolate vertex normals; boxes/quads use flat face normals. RGB is linearly quantized, without gamma correction.
- No secondary rays, shadows, reflections, antialiasing, external mesh import, or batching. Camera input and device-resident output remain separate from CLI/image I/O for future batching.
- `tinygrad==0.14.0` is pinned for reproducibility. No backend-specific compiler, raw source, custom PROGRAM, or custom UOp integration is used. The old `sim/bvh.py` and `sim/triangle_kernel.py` modules have been removed.

### Observed benchmark

The development Mac's Metal backend rendered 1,000 warmed-up 128×128 frames of the **674-triangle** demo in **14.387883 s**: **69.5 FPS**, **14.3879 ms/frame**, **1.14 Mpixels/s**. This native Tensor baseline is substantially slower than the previous handwritten BVH kernel. Further optimization is deferred pending profiling; no custom UOps have been introduced. Fixed-camera throughput on this machine, not a portable performance guarantee.

Verification includes geometry/render regressions (including rectangular ray-tile ordering) and an independent brute-force comparison: a composed quad/box/sphere scene's 1,280 pixels matched exactly on both Metal and CPU.
