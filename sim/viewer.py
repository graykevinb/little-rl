"""Main-thread Cocoa viewer sampling tinygrad's RGB8 Metal buffer without copying pixels."""

import ctypes
import functools
import hashlib
import math
import os
import platform
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Self

from tinygrad import Device, Tensor, dtypes
from tinygrad.helpers import PROFILE


@functools.cache
def _native_library() -> ctypes.CDLL:
    source = Path(__file__).with_name("metal_viewer.mm")
    digest = hashlib.sha256(source.read_bytes() + platform.machine().encode() + b"arc-cxx17-O2-v1").hexdigest()[:20]
    cache = Path(tempfile.gettempdir()) / f"rl_robot-metal-viewer-{os.getuid()}"
    cache.mkdir(mode=0o700, exist_ok=True)
    library = cache / f"{digest}.dylib"
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=cache) as build:
            target = Path(build) / "viewer.dylib"
            command = ["xcrun", "clang++", "-dynamiclib", "-std=c++17", "-fobjc-arc", "-O2",
                       "-framework", "Cocoa", "-framework", "Metal", "-framework", "QuartzCore",
                       str(source), "-o", str(target)]
            try:
                subprocess.run(command, check=True, capture_output=True, text=True)
            except FileNotFoundError as error:
                raise RuntimeError("The Metal viewer requires Xcode Command Line Tools (xcode-select --install)") from error
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"Building the Metal viewer failed:\n{error.stderr}") from error
            target.replace(library)
    native = ctypes.CDLL(str(library))
    native.rv_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    native.rv_create.restype = ctypes.c_void_p
    native.rv_poll.argtypes = [ctypes.c_void_p]
    native.rv_poll.restype = ctypes.c_int
    native.rv_present.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    native.rv_present.restype = ctypes.c_void_p
    native.rv_close.argtypes = [ctypes.c_void_p]
    native.rv_close.restype = None
    native.rv_error.argtypes = [ctypes.c_void_p]
    native.rv_error.restype = ctypes.c_char_p
    return native


def _main_thread() -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("MetalBatchViewer must be created, polled, updated, and closed on the main thread")


class MetalBatchViewer:
    """Resizable grid of realized HWC/BHWC RGB8 tensors on one Metal device.

    Call update immediately after rendering, before the next render reuses its
    output. Draws are encoded on that device's existing queue before returning.
    No readback, pixel upload, intermediate texture, or image clone is used.
    Rate-limited/busy/occluded frames are dropped; update still pumps Cocoa events.
    Training should continue when update returns False or the window is closed.
    """

    def __init__(self, device: str = "METAL", width: int = 960, height: int = 640,
                 max_fps: float = 30, columns: int | None = None,
                 title: str = "RL Robot — Batch Viewer"):
        _main_thread()
        if platform.system() != "Darwin":
            raise RuntimeError("MetalBatchViewer requires macOS and Metal")
        if width <= 0 or height <= 0:
            raise ValueError("Viewer window dimensions must be positive")
        if not math.isfinite(max_fps) or max_fps <= 0:
            raise ValueError("max_fps must be finite and positive")
        if columns is not None and columns <= 0:
            raise ValueError("columns must be positive")
        self.device = Device.canonicalize(device)
        if self.device.split(":")[0] != "METAL":
            raise ValueError("MetalBatchViewer requires a METAL device")
        self._device = Device[self.device]
        self._native = _native_library()
        self._handle = self._native.rv_create(self._device.sysdevice.value, self._device.mtl_queue.value,
                                              title.encode(), width, height)
        if not self._handle:
            raise RuntimeError(self._error() or "Could not create the Metal viewer")
        self._period = 1 / max_fps
        self._last_present = -math.inf
        self._columns = columns or 0
        self._title = title

    def _error(self) -> str:
        return (self._native.rv_error(self._handle) or b"").decode("utf-8", errors="replace")

    @property
    def is_open(self) -> bool:
        """Pump pending window events and report whether the window is open."""
        return self.poll()

    def poll(self) -> bool:
        _main_thread()
        if not self._handle:
            return False
        opened = bool(self._native.rv_poll(self._handle))
        if error := self._error():
            raise RuntimeError(error)
        return opened

    def update(self, images: Tensor, step: int | None = None) -> bool:
        """Enqueue one grid draw, or drop this observation without waiting/sleeping.

        Input must already be realized and contiguous, with uint8 HWC/BHWC layout
        on this viewer's device. No hidden realization or contiguity copy occurs.
        """
        if not self.poll():
            return False
        now = time.monotonic()
        if now - self._last_present < self._period:
            return False
        # Reap only the completed prefix: never wait in the observation path,
        # and leave failed buffers for tinygrad's normal error reporting.
        pending = self._device.mtl_buffers_in_flight
        completed = 0
        if not PROFILE:  # synchronize() owns timestamp collection during profiling.
            for command in pending:
                if command.status() != 4:  # MTLCommandBufferStatusCompleted
                    break
                completed += 1
        if completed:
            del pending[:completed]
        if len(pending) >= 1024:
            return False
        if images.device != self.device or images.dtype != dtypes.uint8:
            raise ValueError(f"Viewer input must be uint8 on {self.device}")
        shape = images.shape
        if len(shape) not in (3, 4) or shape[-1] != 3 or any(not isinstance(x, int) or x <= 0 for x in shape):
            raise ValueError("Viewer input must have positive (H, W, 3) or (B, H, W, 3) shape")
        if not images.uop.is_realized:
            raise ValueError("Viewer input must already be realized")
        try:
            buffer = images.uop.buffer
        except RuntimeError as error:
            raise ValueError("Viewer input must be contiguous; explicitly realize a contiguous tensor first") from error
        opaque = buffer.get_buf(self.device)
        batch, height, width = (1, *shape[:2]) if len(shape) == 3 else shape[:3]
        title = f"{self._title} | {batch} agents"
        if step is not None:
            title += f" | step {step}"
        # This native call commits to tinygrad's queue BEFORE the caller can
        # enqueue another render into the same reusable output allocation.
        command = self._native.rv_present(self._handle, opaque.buf.value, opaque.offset,
                                          batch, height, width, self._columns, title.encode())
        if not command:
            if error := self._error():
                raise RuntimeError(error)
            return False
        from tinygrad.runtime.autogen import metal
        # Native transfers one retain. Register with tinygrad so CPU writes,
        # allocation recycling and device.synchronize also wait for this reader.
        self._device.mtl_buffers_in_flight.append(metal.MTLCommandBuffer(command).retained())
        self._last_present = now
        return True

    def close(self) -> None:
        _main_thread()
        if self._handle:
            self._native.rv_close(self._handle)
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
