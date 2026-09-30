# rl-robot

Tinygrad ray tracing for small simulation scenes. Default output is **128×128 RGB8** on tinygrad's automatically selected backend (Metal on Apple Silicon).

## Run

```sh
uv sync
uv run main.py                         # writes render.png
uv run main.py --output scene.png
uv run main.py --benchmark             # 1,000 timed frames after 10 warmup frames
uv run main.py --benchmark --frames 10000
uv run main.py --width 256 --height 128 --device METAL
uv run python -m unittest discover -s tests -v
```

The benchmark excludes scene/camera setup, ray precomputation, compilation, JIT capture, CPU readback, and PNG encoding. It synchronizes the device before and after the timed loop and reports FPS, amortized milliseconds/frame, and megapixels/second. It repeatedly renders a fixed camera; this is GPU-resident rendering throughput, not end-to-end observation latency or a varying-camera workload.

## Simulation API

```python
from sim.renderer import RayTracer, Sphere

renderer = RayTracer(spheres=(Sphere((0.0, 1.0, 0.0), 1.0, (0.9, 0.2, 0.1)),))
camera = renderer.camera(eye=(3.2, 2.2, 4.0), target=(0.0, 0.6, 0.0))
image = renderer.render(camera)  # realized uint8 Tensor: (128, 128, 3)
# Keep image on the device for subsequent tinygrad operations.
pixels = image.data().tobytes()  # explicit synchronized CPU readback when needed
```

`camera()` creates a float32 `(4, 3)` device tensor containing eye/right/up/forward. Camera values are dynamic JIT inputs: new cameras do not require rebuilding the renderer. Scene geometry, resolution, and FOV are fixed at construction. `render()` enqueues device work; use `synchronize()` when timing completion.

**Output lifetime:** TinyJit reuses output storage on replay. Consume each frame before the next render, or use `image.clone().realize()` to keep an independent frame. A renderer instance is not reentrant.

## Speed / realism tradeoff

- One normalized primary ray per pixel, analytic sphere intersections, nearest-hit selection, and an infinite checkerboard ground plane at `y=0`.
- Ambient plus directional diffuse lighting and a sky gradient. RGB is linearly quantized, without gamma correction.
- No secondary rays, shadows, reflections, textures, antialiasing, or triangle meshes.
- Pixel rays are precomputed; small static scenes are unrolled into the tinygrad graph and replayed with TinyJit. No per-frame host image copies or scene uploads.
- Intersection cost is linear in sphere count. This is intended for small scenes; large scenes need spatial acceleration rather than a longer unrolled scan.
- Batching is not implemented yet. Camera input and device-resident output are kept separate from CLI/image I/O for a later batched renderer.

## Observed benchmark

On the development Mac's Metal backend, the default three-sphere scene plus plane rendered 1,000 warmed-up 128×128 frames in **0.097232 s**: **10,284.7 FPS**, **0.0972 ms/frame**, **168.50 Mpixels/s**. These are fixed-camera measurements from this machine, not portable performance guarantees.
