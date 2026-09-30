# rl-robot

Triangle ray tracing with tinygrad **Tensor operations** and **TinyJit**, accelerated on Metal by a custom **BVH closest-hit query**. Default output is **128×128 RGB8**. Ray generation and shading remain Tensor code; only traversal and triangle intersection use handwritten Metal, wrapped as a custom PROGRAM UOp. No Metal ray tracing API is used. Other backends use the Tensor intersection path.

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
uv run main.py --intersection bvh --benchmark
BEAM=2 JITBEAM=2 uv run main.py --intersection bvh --benchmark
JIT=2 BEAM=2 JITBEAM=2 uv run main.py --intersection tensor --benchmark
uv run python -m unittest discover -s tests -v
```

The benchmark excludes descriptor loading, triangulation, BVH construction, scene upload/precomputation, camera setup, ray precomputation, compilation, JIT capture, CPU readback, and PNG encoding. It synchronizes the device before and after the timed loop and reports FPS, amortized milliseconds/frame, and megapixels/second. It repeatedly renders a fixed camera: rendering throughput, not end-to-end observation latency or a varying-camera workload.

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

`RayTracer(..., intersection="auto")` selects `"bvh"` on Metal and `"tensor"` elsewhere. Select `"tensor"` explicitly to use the brute-force reference implementation. `"bvh"` requires Metal. The CLI exposes the same choice via `--intersection`.

**Output lifetime:** TinyJit reuses output storage on replay. Consume each frame before the next render, or use `image.clone().realize()` to keep an independent frame. A renderer instance is not reentrant.

## Rendering / performance

- One normalized primary ray per pixel, two-sided Möller–Trumbore triangle intersections, nearest-hit selection, and a sky gradient. Ray interval is `(1e-4, 1e6)` world units.
- `sim/bvh.py` builds a static median-split BVH on the CPU: four-triangle leaves, depth-first node layout, and escape indices for stackless traversal. One Metal thread traces one ray, pruning AABBs against the closest distance. Original triangle IDs are retained for Tensor material/normal lookup; exactly equal distances prefer the lowest original ID.
- The closest-hit operation returns float32 distance/u/v and int32 triangle ID (`-1` on miss). It is exposed through `Tensor.custom_kernel()` and a custom PROGRAM UOp; traversal is handwritten Metal, not a portable algorithm expressed in UOps. All resources are ordinary tinygrad buffers. Ray generation, barycentric normal interpolation, material lookup, checker evaluation, shading, and RGB8 conversion remain standard Tensor operations.
- Geometry, BVH buffers, and pixel rays are precomputed once. The ray origin is copied into a dedicated 12-byte GPU buffer before the hit query: leaving it as a camera-buffer view produced stale-origin results during JIT replay in this tinygrad version. No per-frame CPU readback or scene upload is needed.
- The Tensor reference path broadcasts intersections in tiles of at most 1,024 rays, followed by nearest-distance/index reductions. Its work remains linear in scene triangle count per pixel. The BVH path traces the full ray buffer without allocating ray × triangle candidate tensors.
- Ambient plus directional diffuse lighting. Spheres interpolate vertex normals; boxes/quads use flat face normals. RGB is linearly quantized, without gamma correction.
- No secondary rays, shadows, reflections, antialiasing, external mesh import, or batching. Camera input and device-resident output remain separate from CLI/image I/O for future batching.
- `tinygrad==0.14.0` is pinned for reproducibility. The custom PROGRAM integration uses internal, version-sensitive compiler and UOp interfaces. The hit query is not differentiable. BVH geometry is static; changing geometry requires constructing a new renderer.

### Observed benchmark

Measured on the development Mac with the **674-triangle** demo at **128×128**, 1,000 warmed-up frames, excluding readback and encoding:

| BVH execution | Elapsed | FPS | ms/frame |
| --- | ---: | ---: | ---: |
| Default CLI | 0.622407 s | 1,606.7 | 0.6224 |
| `BEAM=2 JITBEAM=2` CLI | 0.613863 s | 1,629.0 | 0.6139 |
| Tuned smoke, with output checked before/after timed replay | 0.695020 s | 1,438.8 | 0.6950 |

The tuned BVH capture used one JIT graph group and preserved the rendered image across 1,000 timed replays. The earlier untuned Tensor baseline was **69.5 FPS / 14.3879 ms/frame**. These are fixed-camera measurements on this machine, not portable performance guarantees.

Verification: **26 regression tests** passed, including closest-hit distance/ID/barycentrics against an independent scalar reference, traversal-order-independent equal-distance ties, parallel rays, back faces, empty scenes, rectangular images, and moving cameras after JIT capture. A tuned full-demo smoke matched brute-force Tensor CPU output exactly for two camera views and stayed byte-identical across repeated frames for three views.

**Numerical boundary caveat:** the third smoke view had 43 CPU/BVH checker-edge pixel differences. Hit IDs matched and distances/barycentrics agreed within float32 rounding; positions lay within float32 rounding of integer checker coordinates. A one-ULP distance difference can change `floor()` and therefore select the other checker color. No checker snapping or extra tolerance was added to rendering.

The previously observed black-output failure in the tuned full-image **Tensor Metal graph** path has not been fixed globally. Use `JIT=2` (no graph batching) when benchmarking that reference path on this machine. The new BVH graph path was separately validated with `BEAM=2 JITBEAM=2`, including moving cameras and image readback.
