"""Render a demo frame, or measure warmed-up GPU-resident rendering throughput."""

import argparse
import struct
import time
import zlib
from pathlib import Path

from sim.renderer import RayTracer
from sim.scene import load_scene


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
    parser.add_argument("--frames", type=int, default=1000, help="Timed frames (default: 1000)")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup frames; at least 3 for JIT capture (default: 10)")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--device", help="tinygrad backend; defaults to its auto-selected device")
    parser.add_argument("--scene", type=Path, help="TOML scene descriptor (default: sim/scenes/demo.toml)")
    parser.add_argument("--intersection", choices=("auto", "bvh", "tensor"), default="auto",
                        help="Closest-hit implementation: auto uses BVH on Metal, Tensor elsewhere")
    parser.add_argument("--output", type=Path, default=Path("render.png"), help="Demo PNG path (ignored for benchmarking)")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.frames <= 0 or args.warmup < 3:
        parser.error("dimensions and frames must be positive; warmup must be at least 3")

    scene = load_scene(args.scene) if args.scene else None
    renderer = RayTracer(args.width, args.height, scene=scene, device=args.device, intersection=args.intersection)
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
        fps = args.frames / elapsed
        print(f"{renderer.device} | {renderer.intersection} | {args.width}x{args.height} | {len(renderer.scene.triangles)} triangles")
        print(f"{args.frames} frames in {elapsed:.6f} s: {fps:,.1f} FPS, "
              f"{elapsed * 1000 / args.frames:.4f} ms/frame, "
              f"{fps * args.width * args.height / 1e6:.2f} Mpixels/s")
        print("Warmed-up fixed-camera throughput; synchronized GPU execution, no CPU readback or image encoding.")
    else:
        image = renderer.render(camera)
        write_png(args.output, args.width, args.height, image.data().tobytes())
        print(f"Wrote {args.output} ({args.width}x{args.height}, {renderer.device})")


if __name__ == "__main__":
    main()
