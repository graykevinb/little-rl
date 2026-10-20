"""Render a demo frame or measure GPU rendering throughput; browser replay lives in interpret."""

import argparse
import math
import struct
import time
import zlib
from pathlib import Path

from sim.renderer import RayTracer
from sim.environments import MazeEnvironments
from sim.scene import demo_scene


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
    parser.add_argument("--maze", nargs=2, type=int, metavar=("COLUMNS", "ROWS"),
                        help="Generate closed mazes with 1m cells instead of the Python demo")
    parser.add_argument("--seed", type=int, default=0, help="Maze stream seed (default: 0)")
    parser.add_argument("--wall-height", type=float, default=2.0, help="Maze wall height in metres (default: 2)")
    parser.add_argument("--batch-size", type=int, default=1, help="Positive independent environment batch size")
    parser.add_argument("--intersection", choices=("auto", "bvh", "tensor"), default="auto",
                        help="Closest-hit implementation: auto uses BVH on Metal/CUDA, Tensor elsewhere")
    parser.add_argument("--precision", choices=("fp32", "mixed-fp16"), default="fp32",
                        help="Shading precision; mixed-fp16 keeps geometry/intersections FP32 (default: fp32)")
    parser.add_argument("--output", type=Path, default=Path("render.png"),
                        help="PNG path; batches form a horizontal strip in scene order (ignored for benchmarking)")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.frames <= 0 or args.warmup < 3:
        parser.error("dimensions and frames must be positive; warmup must be at least 3")

    batch_size = args.batch_size
    if batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.maze and (min(args.maze) <= 0 or not math.isfinite(args.wall_height) or args.wall_height <= 0):
        parser.error("maze grid dimensions and finite wall height must be positive")

    if args.maze:
        environments = MazeEnvironments(seed=args.seed, grid_width=args.maze[0], grid_height=args.maze[1],
                                        wall_height=args.wall_height, width=args.width, height=args.height,
                                        device=args.device, intersection=args.intersection, precision=args.precision)
        batch = environments.next_batch(batch_size)
        renderer, camera = batch.renderer, batch.cameras
    else:
        renderer = RayTracer(args.width, args.height, scenes=tuple(demo_scene() for _ in range(batch_size)),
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
