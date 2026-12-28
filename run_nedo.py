#!/usr/bin/env python3
"""GNM-style single-command NeDO pipeline (FR-2.1).

One command: load config → load real checkpoint → build scene → preprocess →
run N solver steps on CUDA → save rollout/metrics/result.

Examples:
    python run_nedo.py                                # configs/default.yaml, 100 steps
    python run_nedo.py --config configs/default.yaml --steps 100
    python run_nedo.py --iterations 30 --dt 0.002     # override single knobs
    python run_nedo.py --force 5 0 0 --drag 0.5       # harness external-force test
    NEDO_CHECKPOINT=checkpoints/2026-12-28.pt python run_nedo.py

Outputs (under --output, default from config):
    rollout.npz     positions (T,N,3), faces, times, dt
    metrics.jsonl   per-check-step edge/energy metrics
    result.json     run metadata + measured timings
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from harness.sim import Sim, edge_metrics, load_raw_config  # noqa: E402

LOG_DIR = REPO_ROOT / "logs"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="weights path (overrides NEDO_CHECKPOINT env and config 'checkpoint:')")
    p.add_argument("--output", type=Path, default=None, help="output dir (overrides config 'output:')")
    p.add_argument("--steps", type=int, default=None, help="solver steps (overrides config 'steps:')")
    p.add_argument("--iterations", type=int, default=None, help="solver iterations per step")
    p.add_argument("--dt", type=float, default=None, help="timestep [s]")
    p.add_argument("--device", default=None, choices=("cuda", "cpu"))
    p.add_argument("--force", type=float, nargs=3, metavar=("AX", "AY", "AZ"), default=None,
                   help="constant external acceleration [m/s^2] (harness extension)")
    p.add_argument("--drag", type=float, default=None, help="drag coefficient [1/s] (harness extension)")
    p.add_argument("--gust-strength", type=float, default=None)
    p.add_argument("--gust-freq", type=float, default=None)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    raw = load_raw_config(args.config)

    # CLI overrides on top of config file (GNM-style: config first, flags override).
    if args.checkpoint is not None:
        raw["checkpoint"] = str(args.checkpoint)
    if args.output is not None:
        raw["output"] = str(args.output)
    if args.steps is not None:
        raw["steps"] = args.steps
    if args.iterations is not None:
        raw.setdefault("solver", {})["iterations"] = args.iterations
    if args.dt is not None:
        raw.setdefault("physics", {})["dt"] = args.dt
    force = dict(raw.get("force") or {})
    if args.force is not None:
        force.update(ax=args.force[0], ay=args.force[1], az=args.force[2])
    if args.drag is not None:
        force["drag"] = args.drag
    if args.gust_strength is not None:
        force["gust_strength"] = args.gust_strength
    if args.gust_freq is not None:
        force["gust_freq"] = args.gust_freq

    sim = Sim(raw, device=args.device, quiet=args.quiet)
    sim.set_force(**{k: float(v) for k, v in force.items() if k in
                     {"ax", "ay", "az", "drag", "gust_strength", "gust_freq"}})

    steps = int(raw.get("steps", 100))
    save_stride = int(raw.get("save_stride", 1))
    check_stride = int(raw.get("check_stride", 10))
    out_dir = Path(raw.get("output", "outputs/default_run"))
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dt = sim.config.physics.dt
    iterations = sim.config.solver.iterations
    device_name = torch.cuda.get_device_name(sim.device) if sim.device.type == "cuda" else "cpu"

    if not args.quiet:
        print(f"[run_nedo] device={sim.device} ({device_name}) checkpoint={sim.checkpoint_path}")
        print(f"[run_nedo] network params={sim.param_count} steps={steps} dt={dt:.6f} iterations={iterations}")

    recorded_positions: list[np.ndarray] = []
    recorded_steps: list[int] = []
    metrics_rows: list[dict] = []
    step_times_ms: list[float] = []
    started = time.monotonic()

    try:
        for frame in range(steps):
            t0 = time.perf_counter()
            compute_energy = (frame % check_stride == 0) or (frame == steps - 1)
            terms = sim.step(compute_energy=compute_energy)
            if sim.device.type == "cuda":
                torch.cuda.synchronize(sim.device)
            step_times_ms.append((time.perf_counter() - t0) * 1e3)

            if frame % save_stride == 0 or frame == steps - 1:
                recorded_positions.append(sim.positions.detach().cpu().numpy())
                recorded_steps.append(sim.frame)
            if compute_energy:
                row = {
                    "step": sim.frame,
                    "time": sim.sim_time,
                    "seconds": time.monotonic() - started,
                    **edge_metrics(sim.model, sim.positions),
                }
                if terms:
                    row["energy"] = terms
                metrics_rows.append(row)
                if not args.quiet:
                    print(json.dumps(row), flush=True)
    except Exception:
        tb = traceback.format_exc()
        LOG_DIR.mkdir(exist_ok=True)
        with (LOG_DIR / "run_error.log").open("a") as fh:
            fh.write(f"=== {datetime.now(timezone.utc).isoformat()} run_nedo ===\n{tb}")
        print(tb, file=sys.stderr)
        return 1

    total_s = time.monotonic() - started
    steady_ms = step_times_ms[1:] if len(step_times_ms) > 1 else step_times_ms  # excl. graph-capture warmup
    result = {
        "status": "complete",
        "case": args.config.name,
        "config": str(args.config),
        "weights": str(sim.checkpoint_path),
        "device": str(sim.device),
        "device_name": device_name,
        "network_params": sim.param_count,
        "steps": sim.frame,
        "total_steps": steps,
        "dt": dt,
        "iterations": iterations,
        "save_stride": save_stride,
        "seconds": round(total_s, 3),
        "step_time_ms": {
            "all_mean": round(float(np.mean(step_times_ms)), 3),
            "steady_mean": round(float(np.mean(steady_ms)), 3),
            "steady_p95": round(float(np.percentile(steady_ms, 95)), 3),
        },
        "steps_per_second": round(sim.frame / total_s, 2) if total_s > 0 else None,
        "gpu_peak_memory_mb": round(sim.gpu_memory_mb(), 1),
        "force": sim.force,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    np.savez(
        out_dir / "rollout.npz",
        positions=np.stack(recorded_positions),
        faces=sim.scene.faces.cpu().numpy(),
        saved_steps=np.array(recorded_steps),
        times=np.array(recorded_steps) * dt,
        dt=dt * save_stride,
    )
    (out_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in metrics_rows))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))

    print(f"[run_nedo] wrote {out_dir}/rollout.npz, metrics.jsonl, result.json")
    print(f"[run_nedo] DONE steps={result['steps']} total={result['seconds']}s "
          f"steady={result['step_time_ms']['steady_mean']}ms/step "
          f"({result['steps_per_second']} steps/s) peak_gpu={result['gpu_peak_memory_mb']}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())