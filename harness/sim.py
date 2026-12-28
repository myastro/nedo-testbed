"""Shared NeDO simulation builder/driver for the harness (CLI + web server).

Builds scene/model/solver/network from a config dict and drives solver steps.

External force (harness extension):
    Upstream NeDO exposes no external-force API — gravity is a scalar -Y term in
    ``PhysicsConfig`` applied inside the warp kernel ``_predict_step`` (see
    docs/repo_map.md). This module injects external acceleration as a velocity
    impulse ``v += a*dt`` immediately before each ``Solver.step`` (semi-implicit
    style forcing). The solver's inertial prediction then contains the forced
    motion and the learned optimizer optimizes the incremental potential toward
    it. No upstream code is modified.
"""
from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from examples.scenes import generated_scene
from nedo.config import Config, inference_weights, load_checkpoint, load_config, resolve_device
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_raw_config(path: str | Path) -> dict:
    """Load the full harness YAML (scene/material/physics/solver/run-control)."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config {path} must be a mapping")
    return raw


def resolve_checkpoint(raw: dict, cli_value: str | Path | None = None) -> Path:
    """FR-2.3 checkpoint injection: CLI > env NEDO_CHECKPOINT > config file."""
    candidate = cli_value or os.environ.get("NEDO_CHECKPOINT") or raw.get("checkpoint")
    if not candidate:
        raise ValueError(
            "no checkpoint specified: pass --checkpoint, set NEDO_CHECKPOINT, "
            "or add 'checkpoint:' to the config"
        )
    path = Path(candidate)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def build_network(checkpoint_path: Path, device: torch.device):
    weights = inference_weights(load_checkpoint(checkpoint_path))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    return network, weights


def edge_metrics(model, positions: torch.Tensor) -> dict:
    ratio = model.edge_ratios(positions)
    return {
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
    }


class Sim:
    """One NeDO simulation instance: scene + model + solver + state, stepable."""

    def __init__(self, raw: dict, *, device: str | torch.device | None = None,
                 checkpoint: str | Path | None = None, quiet: bool = False):
        self.raw = raw
        if device is None:
            device = raw.get("device") or "cuda"
        self.device = torch.device(device) if isinstance(device, str) else device
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

        self.config: Config = load_config(REPO_ROOT / "config.yaml")  # base defaults
        # Overlay harness config sections onto the base config.
        sections = {"network": "network", "material": "material", "physics": "physics", "solver": "solver"}
        overrides = {}
        for key in sections:
            if raw.get(key):
                overrides[key] = replace(getattr(self.config, key), **raw[key])
        self.config = replace(self.config, **overrides)

        self.checkpoint_path = resolve_checkpoint(raw, checkpoint)
        self.network, self.weights = build_network(self.checkpoint_path, self.device)
        self.param_count = sum(p.numel() for p in self.network.parameters())

        plan = {"scene": raw["scene"]}
        dt = self.config.physics.dt
        self.scene = generated_scene(plan, REPO_ROOT, dt, self.device)
        if self.scene.tets is not None:
            raise ValueError("harness Sim supports surface-cloth scenes only (scene.tets is not None)")

        self.model = ModelBuilder(
            self.scene.rest,
            self.scene.faces,
            pinned=self.scene.pin_mask,
            stitches=(self.scene.stitch_indices, self.scene.stitch_ratios),
        ).build(self.config.material, self.config.physics, filter_rings=self.config.solver.filter_rings)

        self.solver = Solver(
            self.model,
            self.network,
            self.scene.body_faces,
            config=self.config.solver,
            prescribe_pins=self.scene.prescribe_before_step,
        )

        # Force state (harness extension). Fields: ax/ay/az constant acceleration
        # [m/s^2], drag coefficient [1/s], gust_strength (0..1), gust_freq [Hz],
        # burst_until (sim frame index until which burst_scale multiplies accel),
        # burst_scale (multiplier for one-shot gusts).
        self.force = {"ax": 0.0, "ay": 0.0, "az": 0.0, "drag": 0.0,
                      "gust_strength": 0.0, "gust_freq": 0.0,
                      "burst_until": -1, "burst_scale": 1.0}

        self._previous_body = self.scene.body_at(0.0)
        self.reset()
        self.quiet = quiet

    # -- lifecycle ---------------------------------------------------------
    def reset(self):
        """Fresh state from rest pose; clears solver resident graph (State identity)."""
        self.state = State(self.scene.positions.clone(), self.scene.velocity.clone())
        self.frame = 0
        self.sim_time = 0.0
        self._previous_body = self.scene.body_at(0.0)
        self.solver.iteration_graph = None  # force clean re-capture after reset
        self.force["burst_until"] = -1      # clear one-shot gusts; steady force settings persist

    @property
    def positions(self) -> torch.Tensor:
        return self.state.positions

    def set_iterations(self, iterations: int):
        """Live solver-iteration change (FR-3.3 slider). Graph limit refills per run()."""
        iterations = int(iterations)
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        self.config = replace(self.config, solver=replace(self.config.solver, iterations=iterations))
        self.solver.config = self.config.solver
        self.solver.iteration_graph = None  # rebuild graph cleanly with new limit

    def set_force(self, **kwargs):
        """Update external-force parameters (wind/drag/gust). Unknown keys raise."""
        allowed = {"ax", "ay", "az", "drag", "gust_strength", "gust_freq", "burst_until", "burst_scale"}
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"unknown force parameters: {sorted(unknown)}")
        self.force.update(kwargs)

    def gust(self, steps: int = 15, scale: float = 3.0):
        """One-shot gust: multiply current acceleration by `scale` for `steps` steps."""
        self.force["burst_until"] = self.frame + int(steps)
        self.force["burst_scale"] = float(scale)

    def apply_external_force(self):
        """Velocity-impulse forcing; returns applied |a| (0 when idle)."""
        f = self.force
        ax, ay, az = float(f["ax"]), float(f["ay"]), float(f["az"])
        drag = float(f["drag"])
        gust_strength = float(f["gust_strength"])
        gust_freq = float(f["gust_freq"])
        if ax == ay == az == 0.0 and drag == 0.0:
            return 0.0
        scale = 1.0
        if self.frame < int(f.get("burst_until", -1)):
            scale *= float(f.get("burst_scale", 1.0))
        dt = self.config.physics.dt
        scale = 1.0
        if gust_strength and gust_freq:
            scale = 1.0 + gust_strength * math.sin(2.0 * math.pi * gust_freq * self.sim_time)
        accel = torch.tensor([ax * scale, ay * scale, az * scale],
                             dtype=self.state.positions.dtype, device=self.device)
        impulse = accel * dt
        if drag:
            impulse = impulse - self.state.velocity * (drag * dt)
        self.state.velocity.add_(impulse)
        return float(accel.norm())

    def step(self, *, compute_energy: bool = False):
        """Advance one solver step (dt from config). Returns energy terms or {}."""
        self.apply_external_force()
        t = self.sim_time
        body_next = self.scene.body_at(t + self.config.physics.dt)
        pins = self.scene.pins_at(t + self.config.physics.dt).to(self.device) if self.solver.has_pins else None
        control = Control(self._previous_body, body_next, pins)
        terms = self.solver.step(self.state, control, compute_energy=compute_energy)
        self._previous_body = body_next
        self.frame += 1
        self.sim_time += self.config.physics.dt
        return terms

    def gpu_memory_mb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / 1e6