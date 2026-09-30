"""Render a demo frame, or measure warmed-up GPU-resident rendering throughput."""

import argparse
import struct
import time
import zlib
from pathlib import Path

from sim.renderer import BatchedRayTracer, RayTracer
from sim.scene import DEMO_SCENE_PATH, load_scene


def write_png(path: Path, width: int, height: int, pixels: bytes) -> None:
    """Write RGB8 PNG using only the standard library."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    stride = width * 3
    rows = b"".join(b"\0" + pixels[y*stride:(y+1)*stride] for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Measure throughput without image readback or PNG encoding")
    parser.add_argument("--frames", type=int, default=1000, help="Timed frames, or batches when batch size > 1 (default: 1000)")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup frames/batches; at least 3 for JIT capture (default: 10)")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--device", help="tinygrad backend; defaults to its auto-selected device")
    parser.add_argument("--scene", type=Path, action="append",
                        help="TOML scene descriptor; repeat for independent batch members (default: sim/scenes/demo.toml)")
    parser.add_argument("--batch-size", type=int,
                        help="Positive batch size; inferred from --scene count, otherwise 1. A single scene is repeated.")
    parser.add_argument("--intersection", choices=("auto", "bvh", "tensor"), default="auto",
                        help="Closest-hit implementation: auto uses BVH on Metal, Tensor elsewhere")
    parser.add_argument("--precision", choices=("fp32", "mixed-fp16"), default="fp32",
                        help="Shading precision; mixed-fp16 keeps geometry/intersections FP32 (default: fp32)")
    parser.add_argument("--output", type=Path, default=Path("render.png"),
                        help="PNG path; batches form a horizontal strip in scene order (ignored for benchmarking)")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.frames <= 0 or args.warmup < 3:
        parser.error("dimensions and frames must be positive; warmup must be at least 3")

    scene_paths = args.scene or []
    batch_size = args.batch_size if args.batch_size is not None else max(1, len(scene_paths))
    if batch_size <= 0:
        parser.error("--batch-size must be positive")
    if len(scene_paths) > 1 and len(scene_paths) != batch_size:
        parser.error("multiple --scene flags must match --batch-size")

    if batch_size == 1:
        scene = load_scene(scene_paths[0]) if scene_paths else None
        renderer = RayTracer(args.width, args.height, scene=scene, device=args.device,
                             intersection=args.intersection, precision=args.precision)
    else:
        paths = scene_paths if len(scene_paths) > 1 else [scene_paths[0] if scene_paths else DEMO_SCENE_PATH] * batch_size
        scenes = tuple(load_scene(path) for path in paths)
        renderer = BatchedRayTracer(args.width, args.height, scenes=scenes,
                                   device=args.device, intersection=args.intersection, precision=args.precision)
    camera = renderer.camera()
    if args.benchmark:
        for _ in range(args.warmup):
            renderer.render(camera)
        renderer.synchronize()
        start = time.perf_counter()
        for _ in range(args.frames):
            renderer.render(camera)
        renderer.synchronize()
        elapsed = time.perf_counter() - start
        rate = args.frames / elapsed
        if batch_size == 1:
            print(f"{renderer.device} | {renderer.intersection} | {renderer.precision} | {args.width}x{args.height} | {len(renderer.scene.triangles)} triangles")
            print(f"{args.frames} frames in {elapsed:.6f} s: {rate:,.1f} FPS, "
                  f"{elapsed * 1000 / args.frames:.4f} ms/frame, "
                  f"{rate * args.width * args.height / 1e6:.2f} Mpixels/s")
        else:
            counts = ", ".join(str(len(scene.triangles)) for scene in renderer.scenes)
            print(f"{renderer.device} | {renderer.intersection} | {renderer.precision} | {args.width}x{args.height} | "
                  f"batch size {batch_size} | triangles per scene: {counts}")
            print(f"{args.frames} batches in {elapsed:.6f} s: {rate:,.1f} batches/sec, "
                  f"{batch_size * rate:,.1f} images/sec, "
                  f"{elapsed * 1000 / args.frames:.4f} ms/batch, "
                  f"{batch_size * rate * args.width * args.height / 1e6:.2f} Mpixels/s")
        print("Warmed-up fixed-camera throughput; synchronized GPU execution, no CPU readback or image encoding.")
    else:
        image = renderer.render(camera)
        if batch_size > 1:
            image = image.transpose(0, 1).reshape(args.height, batch_size * args.width, 3).contiguous().realize()
        pixels = image.data().tobytes()
        output_width = batch_size * args.width
        write_png(args.output, output_width, args.height, pixels)
        print(f"Wrote {args.output} ({output_width}x{args.height}, {renderer.device})")


if __name__ == "__main__":
    main()
