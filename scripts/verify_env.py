#!/usr/bin/env python3
"""Environment verification (FR-4.2): GPU detection, checkpoint load, 10-step CUDA inference.

Runs entirely inside the isolated project venv. Writes a JSON report to
logs/verify_env_<timestamp>.json and appends a summary to logs/verify_env.log.
On failure, the full traceback is also appended to logs/setup_error.log (FR-4.1).

Exit code 0 = PASS, 1 = FAIL.

Usage:
    .venv/bin/python scripts/verify_env.py [--checkpoint PATH] [--steps N] [--quiet]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

LOG_DIR = REPO_ROOT / "logs"


def log_setup_error(text: str):
    LOG_DIR.mkdir(exist_ok=True)
    with (LOG_DIR / "setup_error.log").open("a") as fh:
        fh.write(text)


def check_gpu(report: dict) -> bool:
    import torch
    report["torch_version"] = torch.__version__
    report["cuda_available"] = bool(torch.cuda.is_available())
    report["python"] = platform.python_version()
    if not torch.cuda.is_available():
        report["gpu_error"] = "torch.cuda.is_available() is False"
        return False
    props = torch.cuda.get_device_properties(0)
    report["gpu_name"] = props.name
    report["gpu_total_mb"] = round(props.total_memory / 1e6, 1)
    free, total = torch.cuda.mem_get_info(0)
    report["gpu_free_mb"] = round(free / 1e6, 1)
    report["gpu_used_mb"] = round((total - free) / 1e6, 1)
    report["cuda_runtime"] = torch.version.cuda
    # Best-effort contention snapshot (other processes on the GPU, e.g. the Qwen4 service).
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        report["gpu_processes"] = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001
        report["gpu_processes"] = f"unavailable: {exc}"
    return True


def check_checkpoint(report: dict, checkpoint: Path) -> bool:
    import torch
    from nedo.config import inference_weights, load_checkpoint
    report["checkpoint"] = str(checkpoint)
    report["checkpoint_size_bytes"] = checkpoint.stat().st_size
    ckpt = load_checkpoint(checkpoint)
    report["checkpoint_keys"] = sorted(ckpt.keys())
    report["checkpoint_network_config"] = ckpt["config"]["network"]
    from nedo.nn.network import LearnedOptimizer
    weights = inference_weights(ckpt)
    network = LearnedOptimizer(**weights["config"]["network"])
    network.load_state_dict(weights["network"])
    report["network_params"] = sum(p.numel() for p in network.parameters())
    report["network_state_dict_keys"] = len(weights["network"])
    return True


def check_inference(report: dict, checkpoint: Path, steps: int, quiet: bool) -> bool:
    import time
    import torch
    from harness.sim import Sim, edge_metrics

    raw = {
        "device": "cuda",
        "checkpoint": str(checkpoint),
        "scene": {
            "type": "cloth_sphere",
            "side": 0.6,
            "resolution": 21,          # small mesh: keeps shared-GPU memory headroom
            "layers": 1,
            "layer_gap": 0.008,
            "layer_rotation_step_degrees": 0.0,
            "height": 0.05,
            "sphere_radius": 0.15,
            "sphere_subdivisions": 3,
            "ground_side": 2.0,
            "ground_thickness": 0.1,
            "settle_seconds": 0.5,
            "rotation_seconds": 1.0,
            "hold_seconds": 1.0,
        },
        "material": {"density": 0.4, "tri_ke": 20.0, "tri_ka": 40.0, "edge_ke": 0.003, "friction": 0.6},
        "physics": {"dt": 1.0 / 300.0, "gravity": 9.81},
        "solver": {"collision_backend": "counting", "iterations": 10, "dat": True,
                   "query_radius": 0.02, "filter_rings": 2, "edge_eps": 1e-5,
                   "reuse_contacts": True, "initialization": "adaptive", "scale_scope": "global"},
    }
    sim = Sim(raw)
    report["scene_vertices"] = int(sim.scene.positions.shape[0])
    report["scene_faces"] = int(sim.scene.faces.shape[0])
    report["network_params"] = sim.param_count
    rest = sim.scene.positions.clone()

    step_times = []
    for i in range(steps):
        t0 = time.perf_counter()
        sim.step(compute_energy=(i == steps - 1))
        torch.cuda.synchronize(sim.device)
        step_times.append((time.perf_counter() - t0) * 1e3)

    pos = sim.positions.detach()
    report["inference_steps"] = steps
    report["step_time_ms"] = {
        "first_warmup": round(step_times[0], 3),
        "steady_mean": round(sum(step_times[1:]) / max(1, len(step_times) - 1), 3),
    }
    report["gpu_peak_memory_mb"] = round(torch.cuda.max_memory_allocated(sim.device) / 1e6, 1)
    report["positions_finite"] = bool(torch.isfinite(pos).all())
    displacement = float((pos - rest).norm(dim=1).max())
    report["max_vertex_displacement_m"] = round(displacement, 6)
    report["edge_metrics_last"] = edge_metrics(sim.model, pos)

    ok = report["positions_finite"] and displacement > 1e-4
    report["inference_ok"] = ok
    if not ok:
        report["inference_error"] = (
            f"positions_finite={report['positions_finite']} max_displacement={displacement}"
        )
    if not quiet:
        print(f"[verify_env] {steps} CUDA steps OK: warmup={step_times[0]:.1f}ms "
              f"steady={report['step_time_ms']['steady_mean']:.2f}ms "
              f"displacement={displacement:.4f}m peak_gpu={report['gpu_peak_memory_mb']:.0f}MB")
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO_ROOT / os.environ.get("NEDO_CHECKPOINT", "checkpoints/2026-12-05.pt"))
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    LOG_DIR.mkdir(exist_ok=True)
    report: dict = {"started_at": datetime.now(timezone.utc).isoformat(), "checks": {}}
    verdict = True

    # Check 1: GPU
    try:
        report["checks"]["gpu"] = check_gpu(report)
        verdict &= report["checks"]["gpu"]
    except Exception as exc:  # noqa: BLE001
        report["checks"]["gpu"] = False
        report["gpu_error"] = f"{type(exc).__name__}: {exc}"
        log_setup_error(f"verify_env gpu check:\n{traceback.format_exc()}\n")
        verdict = False

    # Check 2: checkpoint load + param count
    try:
        report["checks"]["checkpoint"] = check_checkpoint(report, args.checkpoint)
        verdict &= report["checks"]["checkpoint"]
    except Exception:  # noqa: BLE001
        report["checks"]["checkpoint"] = False
        report["checkpoint_error"] = traceback.format_exc()
        log_setup_error(f"verify_env checkpoint check:\n{traceback.format_exc()}\n")
        verdict = False

    # Check 3: 10-step CUDA inference on real weights
    if report["checks"].get("gpu") and report["checks"].get("checkpoint"):
        try:
            report["checks"]["inference"] = check_inference(report, args.checkpoint, args.steps, args.quiet)
            verdict &= report["checks"]["inference"]
        except Exception:  # noqa: BLE001
            report["checks"]["inference"] = False
            report["inference_error"] = traceback.format_exc()
            log_setup_error(f"verify_env inference check:\n{traceback.format_exc()}\n")
            verdict = False
    else:
        report["checks"]["inference"] = False
        report["inference_error"] = "skipped: gpu/checkpoint check failed"
        verdict = False

    report["verdict"] = "PASS" if verdict else "FAIL"
    report["finished_at"] = datetime.now(timezone.utc).isoformat()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = LOG_DIR / f"verify_env_{stamp}.json"
    out.write_text(json.dumps(report, indent=2))
    summary = (f"{report['finished_at']} verdict={report['verdict']} "
               f"gpu={report.get('gpu_name', '?')} params={report.get('network_params', '?')} "
               f"report={out.name}\n")
    with (LOG_DIR / "verify_env.log").open("a") as fh:
        fh.write(summary)
    if not args.quiet:
        print(json.dumps({k: report[k] for k in
                          ("verdict", "checks", "gpu_name", "network_params", "checkpoint")
                          if k in report}, indent=2))
        print(f"[verify_env] report: {out}")
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())