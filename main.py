"""Render a demo frame, view live Metal observations, or measure GPU rendering throughput."""

import argparse
import math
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="Measure throughput without image readback or PNG encoding")
    mode.add_argument("--viewer", action="store_true", help="Show live animated observations in a Metal window until closed")
    parser.add_argument("--viewer-fps", type=float, default=30.0,
                        help="Positive finite live-view frame rate (default: 30)")
    parser.add_argument("--viewer-columns", type=int,
                        help="Positive viewer grid column count (default: automatic)")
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
                        help="PNG path; batches form a horizontal strip in scene order (ignored for benchmarking/viewing)")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.frames <= 0 or args.warmup < 3:
        parser.error("dimensions and frames must be positive; warmup must be at least 3")
    if not math.isfinite(args.viewer_fps) or args.viewer_fps <= 0:
        parser.error("--viewer-fps must be positive and finite")
    if args.viewer_columns is not None and args.viewer_columns <= 0:
        parser.error("--viewer-columns must be positive")
    if args.viewer:
        if args.device is not None and args.device.split(":")[0].upper() != "METAL":
            parser.error("--viewer requires a METAL device")
        args.device = args.device or "METAL"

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
    if args.viewer:
        try:
            from sim.viewer import MetalBatchViewer

            with MetalBatchViewer(device=renderer.device, max_fps=args.viewer_fps,
                                  columns=args.viewer_columns) as viewer:
                frame = 0
                interval = 1.0 / args.viewer_fps
                while viewer.poll():
                    started = time.perf_counter()
                    angle = frame * interval * 0.35
                    eyes = []
                    for member in range(batch_size):
                        phase = angle + 2.0 * math.pi * member / batch_size
                        cosine, sine = math.cos(phase), math.sin(phase)
                        eyes.append((3.2 * cosine + 4.0 * sine,
                                     2.2 + 0.2 * math.sin(phase),
                                     4.0 * cosine - 3.2 * sine))
                    target = (0.0, 0.6, 0.0)
                    next_camera = (renderer.camera(eye=eyes[0], target=target) if batch_size == 1
                                   else renderer.camera(eyes=eyes, targets=[target] * batch_size))
                    camera.assign(next_camera).realize()
                    images = renderer.render(camera)
                    viewer.update(images, step=frame)
                    frame += 1
                    remaining = interval - (time.perf_counter() - started)
                    if remaining > 0:
                        time.sleep(remaining)
        except KeyboardInterrupt:
            pass
        finally:
            renderer.synchronize()
    elif args.benchmark:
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
