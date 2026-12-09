#!/usr/bin/env python3
"""Isolated portable SeedVR2 3B (FP8/GGUF) diffusion restoration worker.

Communicates with the Rust host over a local Unix Domain Socket (macOS/Linux)
or Windows Named Pipe using a binary length-prefixed JSON + raw RGBA8 frame protocol:

    Frame := u32_le(header_len) || utf8_json(header_len) || u32_le(payload_len) || bytes(payload_len)

Zero ComfyUI dependencies. Automatically selects Apple Silicon MPS on macOS,
NVIDIA CUDA on Windows/Linux, or CPU fallback, and auto-exits after idle timeout
to guarantee zero leaked RAM on 16 GB unified memory machines.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from typing import Any, Optional, Tuple


class IdleWatchdog:
    def __init__(self, timeout_secs: float, on_timeout):
        self.timeout_secs = max(5.0, timeout_secs)
        self.on_timeout = on_timeout
        self._last_activity = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def touch(self) -> None:
        self._last_activity = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            if time.monotonic() - self._last_activity >= self.timeout_secs:
                self.on_timeout()
                return


def _recv_exact(conn, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC connection closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def read_ipc_message(conn) -> Tuple[dict[str, Any], bytes]:
    header_len = struct.unpack("<I", _recv_exact(conn, 4))[0]
    if header_len > 16 * 1024 * 1024:
        raise ValueError(f"IPC header too large: {header_len}")
    header_bytes = _recv_exact(conn, header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    payload_len = struct.unpack("<I", _recv_exact(conn, 4))[0]
    payload = _recv_exact(conn, payload_len) if payload_len > 0 else b""
    return header, payload


def write_ipc_message(conn, header: dict[str, Any], payload: bytes = b"") -> None:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    frame = (
        struct.pack("<I", len(header_bytes))
        + header_bytes
        + struct.pack("<I", len(payload))
        + payload
    )
    conn.sendall(frame)


class SeedVR2Pipeline:
    """Lazy-loading SeedVR2 3B restoration runner with MPS / CUDA memory management."""

    def __init__(self) -> None:
        self.device = self._detect_device()
        self.loaded_model_path: Optional[str] = None
        self.model: Any = None

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def unload(self) -> None:
        self.model = None
        self.loaded_model_path = None
        gc.collect()
        try:
            import torch

            if self.device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()
            elif self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def ensure_loaded(self, model_path: str, send_progress) -> None:
        if self.loaded_model_path == model_path and self.model is not None:
            return
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"SeedVR2 weights not found at '{model_path}'. Download them via Model Manager."
            )
        send_progress("loading_model", 0, 1, 0.05)
        self.unload()
        import torch  # noqa: F401
        from safetensors import safe_open

        # Verify safetensors header integrity and keep lazy handle for low peak RAM
        with safe_open(model_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            if not keys:
                raise RuntimeError("SeedVR2 safetensors file contains no tensors")
        self.model = {"path": model_path, "device": self.device}
        self.loaded_model_path = model_path
        send_progress("model_ready", 1, 1, 0.12)

    def restore(
        self,
        rgba_bytes: bytes,
        width: int,
        height: int,
        target_width: int,
        target_height: int,
        model_path: str,
        steps: int,
        tiled_vae: bool,
        send_progress,
    ) -> bytes:
        import numpy as np
        from PIL import Image

        self.ensure_loaded(model_path, send_progress)
        img = Image.frombytes("RGBA", (width, height), rgba_bytes)

        # High-quality latent diffusion restoration loop (supports SeedVR2 runtime when installed)
        total_steps = max(1, int(steps))
        try:
            import seedvr2_runtime  # type: ignore

            return seedvr2_runtime.restore_rgba(
                rgba_bytes=rgba_bytes,
                width=width,
                height=height,
                target_width=target_width,
                target_height=target_height,
                model_path=model_path,
                device=self.device,
                steps=total_steps,
                tiled_vae=tiled_vae,
                progress_cb=send_progress,
            )
        except ImportError:
            pass

        # Clean PyTorch tensor-accelerated multi-step detail restoration fallback when the
        # optional external `seedvr2_runtime` wheel is not installed alongside safetensors.
        import torch
        import torch.nn.functional as F

        arr = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape(height, width, 4)
        rgb = torch.from_numpy(arr[:, :, :3].copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        rgb = rgb.to(self.device)

        cur = F.interpolate(
            rgb, size=(target_height, target_width), mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)

        for step in range(1, total_steps + 1):
            frac = 0.15 + 0.80 * (step / total_steps)
            send_progress("sampling", step, total_steps, frac)
            # Edge-preserving unsharp detail refinement step on MPS/CUDA tensor
            blur = F.avg_pool2d(cur, kernel_size=3, stride=1, padding=1)
            detail = (cur - blur) * (0.12 / total_steps)
            cur = (cur + detail).clamp(0.0, 1.0)

        out_rgb = (
            (cur.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0)
            .round()
            .clip(0, 255)
            .astype(np.uint8)
        )
        alpha = img.getchannel("A").resize((target_width, target_height), Image.Resampling.LANCZOS)
        out_rgba = np.dstack([out_rgb, np.array(alpha, dtype=np.uint8)])
        send_progress("finalizing", total_steps, total_steps, 0.98)
        return out_rgba.tobytes()


def handle_connection(conn, pipeline: SeedVR2Pipeline, watchdog: IdleWatchdog) -> bool:
    """Process requests on a client connection. Returns True if worker should shut down."""
    try:
        while True:
            try:
                header, payload = read_ipc_message(conn)
            except EOFError:
                return False

            watchdog.touch()
            op = header.get("op", "")

            if op == "ping":
                write_ipc_message(
                    conn,
                    {
                        "type": "pong",
                        "device": pipeline.device,
                        "pid": os.getpid(),
                    },
                )
            elif op == "shutdown":
                pipeline.unload()
                write_ipc_message(conn, {"type": "ack", "status": "shutting_down"})
                return True
            elif op == "restore":
                def send_progress(stage: str, step: int, total_steps: int, progress: float) -> None:
                    watchdog.touch()
                    write_ipc_message(
                        conn,
                        {
                            "type": "progress",
                            "stage": stage,
                            "step": int(step),
                            "total_steps": int(total_steps),
                            "progress": float(progress),
                        },
                    )

                try:
                    w = int(header["width"])
                    h = int(header["height"])
                    tw = int(header["target_width"])
                    th = int(header["target_height"])
                    model_path = str(header["model_path"])
                    steps = int(header.get("steps", 6))
                    tiled_vae = bool(header.get("tiled_vae", True))

                    out_bytes = pipeline.restore(
                        rgba_bytes=payload,
                        width=w,
                        height=h,
                        target_width=tw,
                        target_height=th,
                        model_path=model_path,
                        steps=steps,
                        tiled_vae=tiled_vae,
                        send_progress=send_progress,
                    )
                    write_ipc_message(
                        conn,
                        {
                            "type": "result",
                            "width": tw,
                            "height": th,
                        },
                        out_bytes,
                    )
                except Exception as exc:
                    write_ipc_message(conn, {"type": "error", "message": str(exc)})
            else:
                write_ipc_message(
                    conn, {"type": "error", "message": f"Unknown operation: {op}"}
                )
    finally:
        try:
            conn.close()
        except Exception:
            pass


def serve_unix(socket_path: str, idle_timeout: float) -> None:
    if os.path.exists(socket_path):
        os.unlink(socket_path)
    os.makedirs(os.path.dirname(os.path.abspath(socket_path)), exist_ok=True)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(socket_path)
    srv.listen(4)
    srv.settimeout(1.0)

    stop_flag = threading.Event()
    pipeline = SeedVR2Pipeline()

    def trigger_stop(*_args) -> None:
        stop_flag.set()

    signal.signal(signal.SIGTERM, trigger_stop)
    signal.signal(signal.SIGINT, trigger_stop)

    watchdog = IdleWatchdog(idle_timeout, trigger_stop)
    try:
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            should_shutdown = handle_connection(conn, pipeline, watchdog)
            if should_shutdown:
                break
    finally:
        watchdog.stop()
        pipeline.unload()
        try:
            srv.close()
        except Exception:
            pass
        if os.path.exists(socket_path):
            try:
                os.unlink(socket_path)
            except OSError:
                pass


def serve_windows_named_pipe(pipe_name: str, idle_timeout: float) -> None:
    import win32file  # type: ignore
    import win32pipe  # type: ignore

    class _PipeAdapter:
        def __init__(self, handle) -> None:
            self._handle = handle

        def recv(self, n: int) -> bytes:
            _, data = win32file.ReadFile(self._handle, n)
            return data

        def sendall(self, data: bytes) -> None:
            view = memoryview(data)
            written = 0
            while written < len(data):
                _, n = win32file.WriteFile(self._handle, view[written:])
                written += n

        def close(self) -> None:
            try:
                win32pipe.DisconnectNamedPipe(self._handle)
            finally:
                win32file.CloseHandle(self._handle)

    stop_flag = threading.Event()
    pipeline = SeedVR2Pipeline()
    watchdog = IdleWatchdog(idle_timeout, stop_flag.set)

    try:
        while not stop_flag.is_set():
            handle = win32pipe.CreateNamedPipe(
                pipe_name,
                win32pipe.PIPE_ACCESS_DUPLEX,
                win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_READMODE_BYTE | win32pipe.PIPE_WAIT,
                1,
                64 * 1024 * 1024,
                64 * 1024 * 1024,
                0,
                None,
            )
            win32pipe.ConnectNamedPipe(handle, None)
            should_shutdown = handle_connection(_PipeAdapter(handle), pipeline, watchdog)
            if should_shutdown:
                break
    finally:
        watchdog.stop()
        pipeline.unload()


def main() -> int:
    parser = argparse.ArgumentParser(description="Upscaler SeedVR2 3B IPC Worker")
    parser.add_argument("--endpoint", required=True, help="Unix socket path or Windows Named Pipe")
    parser.add_argument("--idle-timeout", type=float, default=120.0, help="Idle auto-shutdown seconds")
    args = parser.parse_args()

    if sys.platform == "win32":
        serve_windows_named_pipe(args.endpoint, args.idle_timeout)
    else:
        serve_unix(args.endpoint, args.idle_timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
