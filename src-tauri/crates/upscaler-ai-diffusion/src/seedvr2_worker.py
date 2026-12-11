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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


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
    """Lazy-loading SeedVR2 3B restoration runner with CUDA / MPS memory management."""

    def __init__(self) -> None:
        self.device = self._detect_device()
        self.loaded_model_path: Optional[str] = None
        self.runner: Any = None
        self.cache_context: Any = None
        self.runtime_dir: Optional[str] = None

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

    @staticmethod
    def _resolve_runtime_dir(model_dir: str) -> str:
        candidates = [
            os.path.join(model_dir, "seedvr2-runtime"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "seedvr2-runtime"),
        ]
        for cand in candidates:
            norm = os.path.abspath(cand)
            if os.path.isdir(os.path.join(norm, "src")) and os.path.isfile(
                os.path.join(norm, "pos_emb.pt")
            ):
                return norm
        raise FileNotFoundError(
            "SeedVR2 runtime ('seedvr2-runtime') not found in models directory. "
            "Re-download SeedVR2 via Model Manager."
        )

    @staticmethod
    def _ensure_dit_alias(model_path: str, model_dir: str) -> str:
        """Ensure a canonical filename (`seedvr2_ema_3b_fp8_e4m3fn.safetensors`) exists for SeedVR2 registry."""
        canonical = "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
        base = os.path.basename(model_path)
        if base == canonical:
            return base
        alias_path = os.path.join(model_dir, canonical)
        if not os.path.isfile(alias_path):
            try:
                os.link(model_path, alias_path)
            except OSError:
                import shutil

                shutil.copy2(model_path, alias_path)
        return canonical

    def unload(self) -> None:
        if self.cache_context is not None:
            try:
                from src.optimization.memory_manager import clear_all_caches  # type: ignore

                clear_all_caches(self.cache_context)
            except Exception:
                pass
        self.runner = None
        self.cache_context = None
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
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"SeedVR2 weights not found at '{model_path}'. Download them via Model Manager."
            )
        model_dir = os.path.dirname(os.path.abspath(model_path))
        vae_path = os.path.join(model_dir, "ema_vae_fp16.safetensors")
        if not os.path.isfile(vae_path):
            raise FileNotFoundError(
                f"SeedVR2 VAE not found at '{vae_path}'. Re-download SeedVR2 via Model Manager."
            )
        runtime_dir = self._resolve_runtime_dir(model_dir)
        if runtime_dir not in sys.path:
            sys.path.insert(0, runtime_dir)
        self.runtime_dir = runtime_dir

        if self.loaded_model_path != model_path:
            send_progress("loading_model", 0, 1, 0.05)
            self.unload()
            self.loaded_model_path = model_path
            send_progress("model_ready", 1, 1, 0.10)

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
        import torch
        from PIL import Image

        self.ensure_loaded(model_path, send_progress)
        img = Image.frombytes("RGBA", (width, height), rgba_bytes)

        # Real SeedVR2 3B 4-phase latent diffusion pipeline
        from src.core.generation_phases import (  # type: ignore
            decode_all_batches,
            encode_all_batches,
            postprocess_all_batches,
            upscale_all_batches,
        )
        from src.core.generation_utils import (  # type: ignore
            compute_generation_info,
            load_text_embeddings,
            prepare_runner,
            setup_generation_context,
        )
        from src.utils.debug import Debug  # type: ignore

        model_dir = os.path.dirname(os.path.abspath(model_path))
        dit_model = self._ensure_dit_alias(model_path, model_dir)
        vae_model = "ema_vae_fp16.safetensors"
        debug = Debug(enabled=False)

        is_cuda = self.device == "cuda"
        is_mps = self.device == "mps"
        dit_offload = "cpu" if is_cuda else None
        vae_offload = "cpu" if is_cuda else None
        tensor_offload = "cpu" if is_cuda else None
        blocks_to_swap = 16 if is_cuda else 0

        send_progress("loading_model", 0, 4, 0.12)
        ctx = setup_generation_context(
            dit_device=self.device,
            vae_device=self.device,
            dit_offload_device=dit_offload,
            vae_offload_device=vae_offload,
            tensor_offload_device=tensor_offload,
            debug=debug,
        )

        runner, cache_context = prepare_runner(
            dit_model=dit_model,
            vae_model=vae_model,
            model_dir=model_dir,
            debug=debug,
            ctx=ctx,
            dit_cache=True,
            vae_cache=True,
            dit_id="upscaler_dit",
            vae_id="upscaler_vae",
            block_swap_config={
                "blocks_to_swap": blocks_to_swap,
                "swap_io_components": False,
                "offload_device": dit_offload,
            },
            encode_tiled=bool(tiled_vae),
            encode_tile_size=(512, 512),
            encode_tile_overlap=(64, 64),
            decode_tiled=bool(tiled_vae),
            decode_tile_size=(512, 512),
            decode_tile_overlap=(64, 64),
            tile_debug="false",
            attention_mode="sdpa",
        )
        self.runner = runner
        self.cache_context = cache_context
        ctx["cache_context"] = cache_context
        ctx["text_embeds"] = load_text_embeddings(
            self.runtime_dir, ctx["dit_device"], ctx["compute_dtype"], debug
        )

        arr = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape(height, width, 4)
        rgb_np = arr[:, :, :3].astype(np.float32) / 255.0
        frames_tensor = torch.from_numpy(rgb_np[None, ...]).to(torch.float16)

        resolution = max(64, min(int(target_width), int(target_height)))
        max_resolution = max(resolution, max(int(target_width), int(target_height)))
        seed = 42

        frames_tensor, _gen_info = compute_generation_info(
            ctx=ctx,
            images=frames_tensor,
            resolution=resolution,
            max_resolution=max_resolution,
            batch_size=1,
            uniform_batch_size=False,
            seed=seed,
            prepend_frames=0,
            temporal_overlap=0,
            debug=debug,
        )

        send_progress("encoding", 1, 4, 0.25)
        ctx = encode_all_batches(
            runner,
            ctx=ctx,
            images=frames_tensor,
            debug=debug,
            batch_size=1,
            uniform_batch_size=False,
            seed=seed,
            progress_callback=lambda c, t, *_a: send_progress(
                "encoding", int(c), max(1, int(t)), 0.25 + 0.15 * (c / max(1, t))
            ),
            temporal_overlap=0,
            resolution=resolution,
            max_resolution=max_resolution,
            input_noise_scale=0.0,
            color_correction="lab",
        )

        send_progress("sampling", 2, 4, 0.42)
        ctx = upscale_all_batches(
            runner,
            ctx=ctx,
            debug=debug,
            progress_callback=lambda c, t, *_a: send_progress(
                "sampling", int(c), max(1, int(t)), 0.42 + 0.35 * (c / max(1, t))
            ),
            seed=seed,
            latent_noise_scale=0.0,
            cache_model=True,
        )

        send_progress("decoding", 3, 4, 0.78)
        ctx = decode_all_batches(
            runner,
            ctx=ctx,
            debug=debug,
            progress_callback=lambda c, t, *_a: send_progress(
                "decoding", int(c), max(1, int(t)), 0.78 + 0.14 * (c / max(1, t))
            ),
            cache_model=True,
        )

        send_progress("finalizing", 4, 4, 0.93)
        ctx = postprocess_all_batches(
            ctx=ctx,
            debug=debug,
            progress_callback=None,
            color_correction="lab",
            prepend_frames=0,
            temporal_overlap=0,
            batch_size=1,
        )

        result_tensor = ctx["final_video"]
        if result_tensor.is_cuda or result_tensor.is_mps:
            result_tensor = result_tensor.cpu()
        if result_tensor.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2, torch.float16):
            result_tensor = result_tensor.to(torch.float32)

        out_rgb = (
            (result_tensor[0].numpy().clip(0.0, 1.0) * 255.0)
            .round()
            .astype(np.uint8)
        )
        out_pil = Image.fromarray(out_rgb, mode="RGB")
        if out_pil.size != (target_width, target_height):
            out_pil = out_pil.resize((target_width, target_height), Image.Resampling.LANCZOS)

        alpha = img.getchannel("A").resize((target_width, target_height), Image.Resampling.LANCZOS)
        out_rgba = np.dstack([np.array(out_pil, dtype=np.uint8), np.array(alpha, dtype=np.uint8)])
        send_progress("finalizing", 4, 4, 0.99)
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
    import pywintypes  # type: ignore
    import win32file  # type: ignore
    import win32pipe  # type: ignore

    ERROR_BROKEN_PIPE = 109
    ERROR_NO_DATA = 232
    ERROR_PIPE_NOT_CONNECTED = 233
    ERROR_PIPE_CONNECTED = 535

    class _PipeAdapter:
        def __init__(self, handle) -> None:
            self._handle = handle

        def recv(self, n: int) -> bytes:
            try:
                _, data = win32file.ReadFile(self._handle, n)
                return data
            except pywintypes.error as exc:
                if exc.winerror in (ERROR_BROKEN_PIPE, ERROR_NO_DATA, ERROR_PIPE_NOT_CONNECTED):
                    return b""
                raise

        def sendall(self, data: bytes) -> None:
            view = memoryview(data)
            written = 0
            while written < len(data):
                _, n = win32file.WriteFile(self._handle, view[written:])
                written += n

        def close(self) -> None:
            try:
                win32pipe.DisconnectNamedPipe(self._handle)
            except Exception:
                pass
            try:
                win32file.CloseHandle(self._handle)
            except Exception:
                pass

    stop_flag = threading.Event()
    pipeline = SeedVR2Pipeline()
    watchdog = IdleWatchdog(idle_timeout, stop_flag.set)

    try:
        while not stop_flag.is_set():
            handle = win32pipe.CreateNamedPipe(
                pipe_name,
                win32pipe.PIPE_ACCESS_DUPLEX,
                win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_READMODE_BYTE | win32pipe.PIPE_WAIT,
                win32pipe.PIPE_UNLIMITED_INSTANCES,
                64 * 1024 * 1024,
                64 * 1024 * 1024,
                0,
                None,
            )
            try:
                win32pipe.ConnectNamedPipe(handle, None)
            except pywintypes.error as exc:
                if exc.winerror != ERROR_PIPE_CONNECTED:
                    win32file.CloseHandle(handle)
                    raise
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
