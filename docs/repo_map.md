# NeDO Repository Map (FR-1.2)

Inspected: 2026-12-29, commit `2b79606a0560144d12eacf4e3ba31f9dddf21850` (working tree clean at inspection).

- **Remote (as cloned by task owner):** `https://github.com/zhojyu/nedo.git` — the paper authors' public
  repository (NVIDIA-affiliated authors; merged PRs reference `nvidia-beer`).
- **Clone mode:** recursive. No `.gitmodules` exists and `git submodule status` is empty → the repository
  has **no submodules**; "recursive" cloning is a no-op here. All dependencies are pip/conda packages.
- **Paper:** "Neural Deformable Optimizer" (arXiv:2612.31513), project page https://zhoujingyu.com/nedo/.

## Top-level layout

```text
nedo/                      # repo root (this directory)
├── infer.py               # inference entrypoint (rollout → outputs/*/rollout.npz + metrics.jsonl)
├── train.py / train.yaml  # self-supervised training entrypoint + config
├── prepare_data.py        # training-data cache preparation
├── render.py              # rollout → video (optional: pyvista, imageio-ffmpeg)
├── render_blender.py      # rollout → animated Blender scene export
├── config.yaml            # default (base) simulation config
├── environment.yml        # upstream tested env: python 3.14.8, torch 2.14.1+cu126, warp-lang 1.18.0
├── pyproject.toml         # packaging; requires-python >=3.12
├── LICENSE                # Apache License 2.0 (see docs/license_check.md)
├── README.md
├── assets/teaser.jpg      # paper teaser image
├── checkpoints/           # PRE-TRAINED WEIGHTS SHIPPED IN REPO (see below)
├── examples/              # scene configs + procedural scene builders
└── nedo/                  # core library
```

## Core learning / inference code (the ~110K lightweight solver network)

| Path | Role |
|---|---|
| `nedo/nn/network.py` | `LearnedOptimizer`: graph neural optimizer. width=96, depth=1 default; input encoder 9→width, mean-field graph blocks, direction head (→3) + adaptive log-scale head (→3). Emits per-vertex update direction and per-component step scale. |
| `nedo/nn/fused.py` | `FusedOptimizer` — fused inference wrapper used by the solver when the network is in eval mode. |
| `nedo/model.py` | `ModelBuilder` (surface cloth) / `TetModelBuilder` (volumetric tets): mass, rest lengths, edge/face adjacency, pin masks. |
| `nedo/energy/` | Incremental potential: `physical.py` (inertia/stretching/bending/gravity/contact/friction terms, warp kernels), `contact.py`, `stitch.py`, `tet.py`. |
| `nedo/solver/solver.py` | `Solver`: time-stepper that alternates energy gradients with learned optimizer updates; CUDA-Graph iteration graph (`solver/graph.py`), resident-step batching (`step_many`). |
| `nedo/solver/deformable_body.py`, `joint_body.py` | co-simulation wrappers (DeformableBody / recorded-body JointBody). |
| `nedo/state.py` | `State`, `Control`, `History`, contact dataclasses. |
| `nedo/scene.py` | `Scene` (from_dir npz / procedural), body trajectory interpolation, pins, attachments. |
| `nedo/config.py` | frozen dataclass configs (`NetworkConfig`, `Material`, `TetMaterial`, `PhysicsConfig`, `SolverConfig`), checkpoint load/save helpers. |
| `nedo/train/` | training loop, dataset, SMPL helpers (training only). |
| `infer.py` | inference driver: plan YAML → scene → solver rollout → `rollout.npz`, `metrics.jsonl`, `result.json`. |

**Parameter count:** the checkpoint files are ~462 KB; with width=96/depth=1 the network is on the order of
~115K parameters (spec's "110K lightweight solver network"). Exact count verified in
`scripts/verify_env.py` output (`logs/verify_env_*.json`) once the venv is installed.

## Pre-trained weights

- **Shipped in-repo (no download needed):** `checkpoints/2026-12-05.pt`, `checkpoints/2026-12-08.pt`,
  `checkpoints/2026-12-28.pt` (each ~462 KB). README documents `2026-12-05.pt` as trained fully
  self-supervised for 500K steps (15 garments, 56 motion sequences) on one RTX 4090.
- **Download script:** none exists in the repo for weights (they are committed). Loading is
  `nedo.config.load_checkpoint()` → `inference_weights()` (`torch.load(..., weights_only=True)`).
- **External example assets (NOT in repo):** `nedo-examples.zip` via a Dropbox link in README
  (garment/body npz sequences for `twist`, `basketball`, `franka`, ...). Scenes that need it:
  `twist`, `squishy_ball`, `teapot`, and all body-motion examples. The harness deliberately uses the
  **procedural** scene types (`cloth_sphere`, `layered_beam`) that need no external download.

## Collision handling module

- `nedo/collision/` — broad-phase and contact detection:
  - `topology.py` (morton mesh permutation), `hash.py` / `hash_kernels.py` (spatial hashing),
    `separators.py`, `counting.py` (counting-based collision backend), `dat.py` (Divide and Truncate,
    adapted from Newton), `body.py` (BodyContactQuery), `fcd_body.py` + `fcd_bridge.cu` (optional
    `fcd`/`hybrid` backends integrating fast-collision-detection; requires building the CUDA bridge —
    not needed for default `counting` backend), `joint.py`.
- Solver config knobs: `solver.collision_backend` (`grid|counting|fcd|hybrid`), `query_radius`,
  `dat`, `filter_rings`, `reuse_contacts` (`nedo/config.py` `SolverConfig`).

## External force / gradient injection interface

- **There is no dedicated external-force API upstream.** Findings:
  - Gravity enters only as a scalar in `PhysicsConfig.gravity` (`nedo/config.py:46`), applied in the
    warp kernel `_predict_step` (`nedo/solver/solver.py:18-40`) as a −Y inertial-target offset, and in
    the energy gravity term (`nedo/energy/physical.py`).
  - The learned optimizer consumes `gradient` from `Energy.gradient(...)` per iteration
    (`nedo/solver/solver.py:228-244`); external work would have to enter through the incremental
    potential or the inertial prediction.
  - `Control` (`nedo/state.py:61-65`) carries body/pin/attachment targets — the closest existing
    "driving" hook (used for body motion and attachments, not forces).
- **Harness approach (documented, no upstream edits):** `web/server.py` and `run_nedo.py` inject external
  acceleration as a velocity impulse (`state.velocity += a·dt`) immediately before each `Solver.step`
  (symplectic-Euler-style forcing). The solver's inertial prediction then includes it, and the learned
  optimizer handles the resulting motion. This is a harness-level extension, not an upstream feature.

## Browser demo source (WebGPU / WASM / Three.js)

- **None exists in the repository.** No `.html`, `.js`, `.wasm`, or WebGPU/Three.js sources anywhere
  (verified by full file listing). The repo is Python/CUDA(warp) only.
- Therefore FR-3.1/3.2/3.3 are satisfied by the harness-built bridge: `web/server.py` (Python solver →
  WebSocket) + `web/static/` (vendored Three.js viewer), bound to `127.0.0.1`. See `docs/test_report.md`.

## Examples & scene builders

- `examples/scenes.py` — `generated_scene()` dispatch: procedural types `cloth_sphere`, `layered_beam`
  (self-contained); file-based types `twist`, `squishy_ball`, `teapot` (need `nedo-examples/` download).
- `examples/configs/*.yaml` — per-scene plans (sphere, twist, basketball, breakdancing, jump, ballet,
  two-layers, franka, rumba, kick, squishy-ball, teapot-*, beam-*, twist).
- `examples/beam_inversion.py`, `two_blocks.py`, `component_refresh.py` — additional scene scripts.

## Harness additions (this project; additive only, upstream untouched)

```text
configs/default.yaml   # externalized simulation config (FR-2.2)
run_nedo.py            # GNM-style single-command CLI (FR-2.1)
scripts/verify_env.py  # env + 10-step CUDA inference check (FR-4.2)
web/server.py          # WebSocket bridge server (FR-3.2/3.3)
web/static/            # Three.js viewer UI (vendored three.js, no runtime CDN)
logs/                  # setup/verify/run/benchmark logs (FR-4.1)
docs/                  # plan.md, repo_map.md, license_check.md, test_report.md
```