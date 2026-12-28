#!/usr/bin/env python3
"""NeDO web bridge server (FR-3.2 / FR-3.3).

Streams real solver vertex positions from the Python NeDO solver (CUDA) to a
browser viewer over WebSocket; the viewer (web/static/, vendored Three.js)
renders the live deforming cloth and exposes play/pause/reset, a solver
iteration slider, and wind/drag/gust force buttons.

Architecture:
    - HTTP server  (default 127.0.0.1:8790): static viewer files, with
      CORS + COOP/COEP headers (FR-3.1 SharedArrayBuffer readiness).
    - WebSocket server (default 127.0.0.1:8791): control + frame streaming.
    - Sim thread: owns harness.sim.Sim; ticks at ~30 Hz wall clock, advances
      solver steps toward real-time target (speed=1.0), broadcasts binary
      frames (cloth + collider body). All solver mutations are serialized on
      this thread; control messages arrive via a queue.

Binary frame protocol (server → client), 12-byte 4-byte-aligned header:
    uint32(tag code: 'C'=67 cloth / 'B'=66 body) uint32(frame) uint32(n_verts)
    followed by float32[n*3] little-endian positions.
    (Alignment matters: browser Float32Array views require offset % 4 == 0.)

Control protocol (client → server, JSON text):
    {"type":"control","action":"play"|"pause"|"reset"}
    {"type":"control","action":"set_iterations","value":int}
    {"type":"control","action":"set_force","wind":bool,"strength":float,"drag":float}
    {"type":"control","action":"gust"}
    {"type":"telemetry","fps":float,"rendered":int}   (client → server, ~1 Hz)

Ports 8080/8765/8770/8771 belong to other services on this host and are never
touched. Everything binds 127.0.0.1 only.

Usage:
    .venv/bin/python web/server.py [--config configs/default.yaml]
                                   [--host 127.0.0.1] [--http-port 8790] [--ws-port 8791]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import queue
import struct
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import websockets  # noqa: E402

from harness.sim import Sim, load_raw_config  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOG_DIR = REPO_ROOT / "logs"
BENCH_LOG = LOG_DIR / "web_benchmark.log"

TICK_HZ = 30.0            # broadcast/render tick rate target
SPEED = 1.0               # sim-time per wall-second
MAX_STEPS_PER_TICK = 15   # catch-up cap (dt=1/300 → up to 0.05 s sim per tick)
MAX_LAG_S = 1.0           # beyond this, drop backlog instead of runaway catch-up
WIND_DIRECTION = (1.0, 0.0, 0.0)
GUST_STEPS = 15
GUST_SCALE = 3.0

# Shared state written by sim thread, read by HTTP/WS handlers (display only).
shared_status: dict = {"frame": 0, "sim_time": 0.0, "running": False, "iterations": 0,
                       "steps_per_sec": 0.0, "tick_hz": 0.0, "lag_s": 0.0,
                       "force": {}, "client_fps": None, "started_at": None}
_client_fps_holder: dict = {"fps": None, "t": 0.0}


# --------------------------------------------------------------------------
# HTTP static server (FR-3.1: CORS + COOP/COEP headers)
# --------------------------------------------------------------------------
class StaticHandler(BaseHTTPRequestHandler):
    _head_only = False

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # FR-3.1: CORS + COOP/COEP for SharedArrayBuffer readiness (same-origin
        # vendored assets satisfy require-corp).
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not self._head_only:
            self.wfile.write(body)

    def do_HEAD(self):  # noqa: N802
        self._head_only = True
        self.do_GET()

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            target = STATIC_DIR / "index.html"
        elif path.startswith("/vendor/"):
            target = (REPO_ROOT / "web" / path.lstrip("/")).resolve()
            # confine to web/vendor
            if not str(target).startswith(str((REPO_ROOT / "web" / "vendor").resolve())):
                self._send(403, b"forbidden", "text/plain")
                return
        else:
            target = (STATIC_DIR / path.lstrip("/")).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())):
                self._send(403, b"forbidden", "text/plain")
                return
        if not target.is_file():
            self._send(404, b"not found", "text/plain")
            return
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".txt": "text/plain; charset=utf-8",
            ".json": "application/json",
        }.get(target.suffix, "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)

    def log_message(self, fmt, *args):  # keep stderr quiet
        pass


def start_http_server(host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), StaticHandler)
    t = threading.Thread(target=httpd.serve_forever, name="http", daemon=True)
    t.start()
    return httpd


# --------------------------------------------------------------------------
# WebSocket bridge
# --------------------------------------------------------------------------
class Bridge:
    def __init__(self, loop: asyncio.AbstractEventLoop, control_q: queue.Queue):
        self.loop = loop
        self.control_q = control_q
        self.connections: set = set()
        self.lock = threading.Lock()

    def add(self, ws):
        with self.lock:
            self.connections.add(ws)

    def remove(self, ws):
        with self.lock:
            self.connections.discard(ws)

    def send_threadsafe(self, payload: bytes | str):
        """Called from the sim thread; schedules a broadcast on the asyncio loop."""
        async def _broadcast():
            with self.lock:
                targets = list(self.connections)
            if not targets:
                return
            await asyncio.gather(*(ws.send(payload) for ws in targets), return_exceptions=True)
        try:
            asyncio.run_coroutine_threadsafe(_broadcast(), self.loop)
        except RuntimeError:
            pass  # loop closing during shutdown


def pack_frame(tag: bytes, frame: int, array: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
    # 12-byte header, 4-byte aligned so browser Float32Array can view the payload
    # in place: uint32 tag code | uint32 frame | uint32 vertex count | float32[n*3]
    return struct.pack("<III", tag[0], frame, flat.shape[0] // 3) + flat.tobytes()


# --------------------------------------------------------------------------
# Simulation thread
# --------------------------------------------------------------------------
def sim_thread(sim: Sim, bridge: Bridge, control_q: queue.Queue, stop: threading.Event,
               bench_every_s: float = 5.0):
    dt = sim.config.physics.dt
    running = False
    start_wall = time.perf_counter()
    time_offset = 0.0  # target_sim_time = time_offset + (wall - start_wall) * SPEED

    tick_period = 1.0 / TICK_HZ
    next_tick = time.perf_counter()
    steps_total = 0
    steps_window = 0
    window_start = time.perf_counter()
    last_bench = time.perf_counter()
    events: list[str] = []

    def rebase():
        nonlocal start_wall, time_offset
        start_wall = time.perf_counter()
        time_offset = sim.sim_time

    def bench_line(now: float) -> str:
        window = max(1e-9, now - window_start)
        fps = _client_fps_holder.get("fps")
        lag = 0.0 if not running else max(
            0.0, (time_offset + (now - start_wall) * SPEED) - sim.sim_time)
        return json.dumps({
            "wall": round(now - bench_start, 1),
            "frame": sim.frame,
            "sim_time_s": round(sim.sim_time, 3),
            "steps_per_sec": round(steps_window / window, 1),
            "window_steps": steps_window,
            "lag_s": round(lag, 3),
            "running": running,
            "iterations": sim.config.solver.iterations,
            "wind_ax": sim.force["ax"], "drag": sim.force["drag"],
            "client_fps": round(fps, 1) if fps else None,
            "gpu_peak_mb": round(torch.cuda.max_memory_allocated(sim.device) / 1e6, 1),
            "events": events[-3:],
        })

    bench_start = time.perf_counter()
    shared_status["started_at"] = datetime.now(timezone.utc).isoformat()

    while not stop.is_set():
        now = time.perf_counter()

        # 1) drain control messages
        try:
            while True:
                msg = control_q.get_nowait()
                action = msg.get("action")
                if action == "play":
                    running = True
                    rebase()
                    events.append(f"play@frame{sim.frame}")
                elif action == "pause":
                    running = False
                    events.append(f"pause@frame{sim.frame}")
                elif action == "reset":
                    sim.reset()
                    rebase()
                    events.append("reset")
                    # NOTE: str payload → WebSocket TEXT frame (client parses JSON
                    # from text frames only; .encode() would arrive as binary).
                    bridge.send_threadsafe(json.dumps({"type": "state", "frame": 0,
                                                       "sim_time": 0.0, "running": running}))
                    # Push the rest-pose frame so viewers visually reset too.
                    cloth0 = sim.positions.detach().cpu().numpy()
                    body0 = sim.scene.body_at(sim.config.physics.dt).detach().cpu().numpy()
                    bridge.send_threadsafe(pack_frame(b"C", 0, cloth0))
                    bridge.send_threadsafe(pack_frame(b"B", 0, body0))
                elif action == "set_iterations":
                    sim.set_iterations(int(msg["value"]))
                    events.append(f"iterations={sim.config.solver.iterations}")
                elif action == "set_force":
                    strength = float(msg.get("strength", 6.0))
                    wind = bool(msg.get("wind", False))
                    drag = float(msg.get("drag", 0.0))
                    sim.set_force(
                        ax=WIND_DIRECTION[0] * strength if wind else 0.0,
                        ay=WIND_DIRECTION[1] * strength if wind else 0.0,
                        az=WIND_DIRECTION[2] * strength if wind else 0.0,
                        drag=drag,
                    )
                    events.append(f"force wind={wind} strength={strength} drag={drag}")
                elif action == "gust":
                    sim.gust(steps=GUST_STEPS, scale=GUST_SCALE)
                    events.append(f"gust frames {sim.frame}..{sim.frame + GUST_STEPS}")
                else:
                    events.append(f"unknown action {action}")
        except queue.Empty:
            pass

        # 2) publish shared status (display only)
        shared_status.update({
            "frame": sim.frame, "sim_time": sim.sim_time, "running": running,
            "iterations": sim.config.solver.iterations, "force": dict(sim.force),
        })

        # 3) advance + broadcast
        if running and now >= next_tick:
            target = time_offset + (now - start_wall) * SPEED
            needed = int((target - sim.sim_time) / dt)
            n = max(0, min(needed, MAX_STEPS_PER_TICK))
            if n > 0:
                t0 = time.perf_counter()
                for _ in range(n):
                    sim.step()
                steps_total += n
                steps_window += n
            # lag clamp: drop an unbounded backlog instead of chasing it forever
            target = time_offset + (time.perf_counter() - start_wall) * SPEED
            if target - sim.sim_time > MAX_LAG_S:
                events.append(f"lag_clamped {target - sim.sim_time:.2f}s")
                rebase()
                target = sim.sim_time

            cloth = sim.positions.detach().cpu().numpy()
            body = sim.scene.body_at(sim.sim_time + dt).detach().cpu().numpy()
            frame_id = sim.frame
            bridge.send_threadsafe(pack_frame(b"C", frame_id, cloth))
            bridge.send_threadsafe(pack_frame(b"B", frame_id, body))

            next_tick += tick_period
            if next_tick < time.perf_counter():
                next_tick = time.perf_counter()  # fell behind: resync, don't burst

        # 4) benchmark logging (also while paused: proves thread liveness)
        if time.perf_counter() - last_bench >= bench_every_s:
            line = bench_line(time.perf_counter())
            with BENCH_LOG.open("a") as fh:
                fh.write(line + "\n")
            steps_window = 0
            window_start = time.perf_counter()
            last_bench = time.perf_counter()

        # 5) publish measured client FPS (reported ~1 Hz by the viewer)
        fps = _client_fps_holder.get("fps")
        if fps is not None and time.perf_counter() - _client_fps_holder.get("t", 0.0) < 5.0:
            shared_status["client_fps"] = round(fps, 1)
        else:
            shared_status["client_fps"] = None

        stop.wait(0.005)

    # final summary
    total_window = max(1e-9, time.perf_counter() - bench_start)
    with BENCH_LOG.open("a") as fh:
        fh.write(json.dumps({"event": "server_shutdown",
                             "steps_total": steps_total,
                             "overall_steps_per_sec": round(steps_total / total_window, 1),
                             "frame": sim.frame}) + "\n")


# --------------------------------------------------------------------------
# WebSocket handler
# --------------------------------------------------------------------------
async def ws_handler(ws, sim: Sim, bridge: Bridge, control_q: queue.Queue):
    peer = ws.remote_address
    bridge.add(ws)
    print(f"[web] client connected: {peer}", flush=True)
    try:
        # hello: geometry + config summary
        faces = sim.scene.faces.cpu().numpy().astype(np.int32).reshape(-1).tolist()
        body_faces = sim.scene.body_faces.cpu().numpy().astype(np.int32).reshape(-1).tolist()
        hello = {
            "type": "hello",
            "n_verts": int(sim.scene.positions.shape[0]),
            "faces_flat": faces,
            "n_body": int(sim.scene.body_at(0.0).shape[0]),
            "body_faces_flat": body_faces,
            "dt": sim.config.physics.dt,
            "iterations": sim.config.solver.iterations,
            "speed": SPEED,
            "tick_hz": TICK_HZ,
            "device": str(sim.device),
            "gpu_name": torch.cuda.get_device_name(sim.device) if sim.device.type == "cuda" else "cpu",
            "network_params": sim.param_count,
            "checkpoint": str(sim.checkpoint_path),
            "scene": sim.raw.get("scene"),
            "solver": {k: v for k, v in vars(sim.config.solver).items()
                       if not k.startswith("_")},
            "physics": {"dt": sim.config.physics.dt, "gravity": sim.config.physics.gravity},
            "force": dict(sim.force),
            "wind_direction": list(WIND_DIRECTION),
            "gust": {"steps": GUST_STEPS, "scale": GUST_SCALE},
        }
        await ws.send(json.dumps(hello))
        # initial frame so the viewer renders immediately even when paused
        cloth = sim.positions.detach().cpu().numpy()
        body = sim.scene.body_at(sim.sim_time + sim.config.physics.dt).detach().cpu().numpy()
        await ws.send(pack_frame(b"C", sim.frame, cloth))
        await ws.send(pack_frame(b"B", sim.frame, body))

        async for raw in ws:
            if isinstance(raw, (bytes, bytearray)):
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")
            if mtype == "control":
                control_q.put(msg)
            elif mtype == "telemetry":
                _client_fps_holder["fps"] = float(msg.get("fps", 0.0))
                _client_fps_holder["t"] = time.perf_counter()
            elif mtype == "status_request":
                await ws.send(json.dumps({"type": "status", **shared_status}))
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        bridge.remove(ws)
        print(f"[web] client disconnected: {peer}", flush=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (keep local)")
    parser.add_argument("--http-port", type=int, default=8790)
    parser.add_argument("--ws-port", type=int, default=8791)
    parser.add_argument("--iterations", type=int, default=None, help="override solver iterations")
    args = parser.parse_args(argv)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"[web] WARNING: binding to non-local address {args.host!r}", file=sys.stderr)

    raw = load_raw_config(args.config)
    if args.iterations is not None:
        raw.setdefault("solver", {})["iterations"] = args.iterations
    sim = Sim(raw)
    print(f"[web] sim built: {sim.scene.positions.shape[0]} verts, "
          f"{sim.config.solver.iterations} iterations, checkpoint={sim.checkpoint_path}", flush=True)

    LOG_DIR.mkdir(exist_ok=True)
    httpd = start_http_server(args.host, args.http_port)
    print(f"[web] http  → http://{args.host}:{args.http_port}/", flush=True)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    control_q: queue.Queue = queue.Queue()
    bridge = Bridge(loop, control_q)
    stop = threading.Event()

    t = threading.Thread(target=sim_thread, args=(sim, bridge, control_q, stop),
                         name="sim", daemon=True)
    t.start()

    async def serve():
        async with websockets.serve(
            lambda ws: ws_handler(ws, sim, bridge, control_q),
            args.host, args.ws_port,
            max_size=2 ** 20,
        ):
            print(f"[web] ws    → ws://{args.host}:{args.ws_port}/", flush=True)
            await asyncio.Future()  # run until cancelled

    try:
        loop.run_until_complete(serve())
    except KeyboardInterrupt:
        print("\n[web] shutting down", flush=True)
    finally:
        stop.set()
        t.join(timeout=5.0)
        httpd.shutdown()
        loop.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())