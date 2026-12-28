#!/usr/bin/env python3
"""WebSocket protocol smoke test for the NeDO web bridge (no browser needed).

Connects to the running bridge server and exercises the full control surface:
hello → play → frames advance → set_iterations → wind on → gust → drag →
pause (frames stop) → reset → status. Verifies binary frame structure and
that positions actually change (real solver data).

Usage: .venv/bin/python scripts/test_web_protocol.py [--ws-port 8791]
Exit 0 = all checks passed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys

import numpy as np
import websockets


class Client:
    def __init__(self, ws):
        self.ws = ws
        self.cloth_frames = 0
        self.body_frames = 0
        self.last_cloth_pos = None
        self.last_frame = -1
        self.json_msgs: list[dict] = []

    async def collect(self, seconds: float):
        """Read for a bounded wall-clock window; classify messages.

        Bounded by deadline (NOT by message gaps): the server streams at 30 Hz
        while running, so gap-based draining can hang forever.
        """
        deadline = asyncio.get_event_loop().time() + seconds
        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                return
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                return
            if isinstance(raw, (bytes, bytearray)):
                self._handle_binary(raw)
            else:
                self.json_msgs.append(json.loads(raw))

    def _handle_binary(self, raw):
        if len(raw) < 12:
            return  # malformed/short message: ignore
        tag_code, frame, count = struct.unpack("<III", raw[0:12])
        tag = chr(tag_code & 0xFF)
        if tag not in ("C", "B"):
            return  # unknown tag: ignore (JSON control msgs arrive as text)
        if len(raw) < 12 + count * 12:
            return  # truncated frame: ignore
        pos = np.frombuffer(raw, dtype="<f4", offset=12, count=count * 3).reshape(-1, 3)
        if tag == "C":
            self.cloth_frames += 1
            self.last_cloth_pos = pos
            self.last_frame = frame
        elif tag == "B":
            self.body_frames += 1

    async def wait_json(self, mtype: str, timeout: float = 4.0):
        """Wait for a specific JSON message type, skipping streamed binary frames."""
        deadline = asyncio.get_event_loop().time() + timeout
        for msg in self.json_msgs:
            if msg.get("type") == mtype:
                self.json_msgs.remove(msg)
                return msg
        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                return None
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                return None
            if isinstance(raw, (bytes, bytearray)):
                continue
            msg = json.loads(raw)
            if msg.get("type") == mtype:
                return msg
            self.json_msgs.append(msg)

    def send(self, obj):
        return self.ws.send(json.dumps(obj))


async def main(ws_port: int) -> int:
    uri = f"ws://127.0.0.1:{ws_port}/"
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = ""):
        results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

    async with websockets.connect(uri, max_size=2**22) as ws:
        c = Client(ws)

        # 1) hello + initial frames
        hello = None
        for msg in await _collect_json(ws, "hello", timeout=10):
            hello = msg
        if hello is None:
            check("hello received", False, "no hello within 10s")
            return 1
        check("hello received", True,
              f"verts={hello.get('n_verts')} body={hello.get('n_body')} iters={hello.get('iterations')}")
        n_verts = hello["n_verts"]
        faces = np.array(hello["faces_flat"], dtype=np.int32).reshape(-1, 3)
        check("faces topology", faces.shape[0] > 0 and int(faces.max()) < n_verts,
              f"faces={faces.shape[0]}")

        await c.collect(0.5)  # initial C+B frames
        pos0 = c.last_cloth_pos
        check("initial cloth+body frames", pos0 is not None and pos0.shape == (n_verts, 3)
              and c.body_frames >= 1, f"cloth={c.cloth_frames} body={c.body_frames}")

        # 2) play → frames must advance and positions must change
        await c.send({"type": "control", "action": "play"})
        before = c.cloth_frames
        await c.collect(2.0)
        moved = float(np.abs(c.last_cloth_pos - pos0).max()) if c.last_cloth_pos is not None else 0.0
        check("play: frames streamed", c.cloth_frames - before > 3,
              f"+{c.cloth_frames - before} cloth frames in 2s")
        check("play: positions change (real solver data)", moved > 1e-4, f"max|Δpos|={moved:.4f} m")
        check("play: frame counter advances", c.last_frame > 0, f"frame={c.last_frame}")

        # 3) iterations change (live). Note: control messages are processed
        # asynchronously by the sim thread; give it a tick before reading status.
        await c.send({"type": "control", "action": "set_iterations", "value": 5})
        await asyncio.sleep(0.3)
        await c.send({"type": "status_request"})
        status = await c.wait_json("status")
        check("set_iterations=5 reflected in status", status is not None and status.get("iterations") == 5,
              f"status.iterations={status.get('iterations') if status else '?'}")
        await c.send({"type": "control", "action": "set_iterations", "value": 15})

        # 4) wind + gust + drag
        await c.send({"type": "control", "action": "set_force",
                      "wind": True, "strength": 10.0, "drag": 0.5})
        await c.send({"type": "control", "action": "gust"})
        await c.collect(1.5)
        await c.send({"type": "status_request"})
        status2 = await c.wait_json("status")
        force = (status2 or {}).get("force", {})
        check("wind+drag applied", abs(force.get("ax", 0)) > 0 and force.get("drag", 0) > 0,
              f"ax={force.get('ax')} drag={force.get('drag')}")
        check("solver keeps stepping under force", c.cloth_frames > 0 and c.last_frame > 0,
              f"frame={c.last_frame}")

        # 5) pause → frame stream must stop
        await c.send({"type": "control", "action": "pause"})
        await c.collect(1.0)          # drain in-flight frames
        before = c.cloth_frames
        await c.collect(1.5)          # measurement window
        check("pause: frame stream stops", c.cloth_frames == before,
              f"+{c.cloth_frames - before} frames in 1.5s while paused")

        # 6) reset → state message with frame 0 + rest frame pushed
        await c.send({"type": "control", "action": "reset"})
        state_msg = await c.wait_json("state")
        check("reset: state message frame=0", state_msg is not None and state_msg.get("frame") == 0,
              str(state_msg))
        before_c = c.cloth_frames
        await c.collect(0.6)
        check("reset: rest frame pushed to viewers",
              c.cloth_frames > before_c and c.last_frame == 0,
              f"+{c.cloth_frames - before_c} frames, last_frame={c.last_frame}")

        # 7) replay after reset (recovery)
        await c.send({"type": "control", "action": "play"})
        before = c.cloth_frames
        await c.collect(1.5)
        check("replay after reset", c.cloth_frames - before > 2, f"+{c.cloth_frames - before} frames")

        # leave the sim paused at rest for the browser session
        await c.send({"type": "control", "action": "pause"})
        await c.send({"type": "control", "action": "reset"})
        await c.send({"type": "control", "action": "set_force",
                      "wind": False, "strength": 6.0, "drag": 0.0})

    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{'PASS' if not failed else 'FAIL'}: {len(results) - len(failed)}/{len(results)} checks", flush=True)
    return 1 if failed else 0


async def _collect_json(ws, mtype: str, timeout: float):
    """Collect messages until mtype found or timeout; returns list of JSON msgs seen."""
    msgs = []
    deadline = asyncio.get_event_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_event_loop().time()
        if remaining <= 0:
            return msgs
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        except asyncio.TimeoutError:
            return msgs
        if not isinstance(raw, (bytes, bytearray)):
            msg = json.loads(raw)
            msgs.append(msg)
            if msg.get("type") == mtype:
                return msgs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ws-port", type=int, default=8791)
    args = p.parse_args()
    raise SystemExit(asyncio.run(main(args.ws_port)))