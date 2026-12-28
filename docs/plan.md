# NeDO Harness — Working Plan & Acceptance Checklist

Task spec: `/tmp/ae356112-7c62-476b-a8cb-7d17d8b1c023.md` (FR-1..FR-4, Phases 1..5).
Repo: `~/Projects/nedo` (upstream NVIDIA NeDO clone, recursive; baseline recorded by task owner).

## Hard constraints (from task owner + spec §4)

- Preserve upstream code; harness files are additive only (no upstream file edits).
- Preserve existing GNM testbed (`~/Projects/gnm-testbed`) and Qwen4 `basalt` serving — do not touch.
- No remote publication, no deployment, no git commits.
- Dependencies isolated in project-local `.venv` (uv); nothing installed globally/system-wide.
- All servers bind `127.0.0.1` only.
- GPU shared: RTX 3090 24GB, ~21GB resident in `basalt` (Qwen4 service) at start → only ~3GB headroom.
  NeDO net is ~115K params and scenes are small; monitor `nvidia-smi` during runs and log contention.
- Honesty: label every measured number with its conditions; no mock results presented as real.

## Implementation plan

### Phase 1 — Repo map & license (spec FR-1)
- [x] Recursive clone verified (task owner pre-cloned; `.gitmodules` absent → no submodules; `git submodule status` empty).
- [x] `docs/repo_map.md`: structure, core inference/training code, checkpoint presence, collision + force-injection points, web-demo presence (expected: none → must build).
- [x] `docs/license_check.md`: LICENSE type, checkpoint/training-data provenance, factual scope notes, no legal conclusions.

### Phase 2 — Isolated env + verify_env (spec FR-2/FR-4.2)
- [x] `uv venv .venv` (python per upstream `environment.yml`: 3.14.x; torch 2.14.1+cu126 per upstream pin; warp-lang 1.18.0; numpy/scipy/PyYAML/trimesh; plus `websockets` for the bridge server).
- [x] `scripts/verify_env.py`: GPU detection (device name, VRAM, contention), checkpoint load, 10-step CUDA inference on real weights → PASS/FAIL + JSON log in `logs/`.
- [x] Errors during setup recorded to `logs/setup_error.log` (FR-4.1) with full tracebacks.

### Phase 3 — CLI pipeline (spec FR-2)
- [x] `configs/default.yaml` — externalized: mesh resolution, iterations, dt, multi-layer penetration options, checkpoint path.
- [x] `run_nedo.py` — single-command: load → preprocess → simulate N steps → save npz/metrics. Uses real checkpoint on CUDA.
- [x] 100-step CLI run with `configs/default.yaml` → outputs + measured step timing logged.

### Phase 4 — Web bridge (spec FR-3)
- [x] No web demo exists upstream (confirm in repo map) → build `web/server.py`: Python solver thread → WebSocket (binary positions) → browser; HTTP serves static viewer; bind 127.0.0.1:8790 (8771/8765/8770/8080 belong to other services).
- [x] `web/static/`: Three.js viewer (vendored locally, no CDN at runtime), play/pause/reset, iterations slider, wind/drag force buttons, FPS + step telemetry.
- [x] External force injection: harness-level acceleration impulse applied to `State.velocity` before each solver step (upstream has no external-force API; gravity is scalar −Y only). Documented in repo map + test report.
- [x] Browser verification via real browser (browse tool): live deforming mesh from actual solver data; all controls exercised; screenshots/snapshots kept in `logs/`.

### Phase 5 — Scenarios + report (spec FR-4 / NFR performance)
- [x] Scenario tests: iterations sweep (stability/speed), force on/off (deformation delta), measured solver steps/s and browser FPS vs 30 FPS target — real measurements under GPU contention, logged.
- [x] `docs/test_report.md`: commands, measured evidence, blockers, limitations.

## Acceptance checklist (spec §7 + task owner)

1. [x] Solver inference runs error-free in isolated venv on real checkpoint (CUDA).
2. [x] `scripts/verify_env.py` PASS incl. 10-step CUDA inference.
3. [x] One config file (`configs/default.yaml`) controls simulation params, GNM-style.
4. [x] `run_nedo.py` completes 100-step CLI simulation.
5. [x] Browser shows live deforming mesh driven by real solver data over WebSocket.
6. [x] Play/pause/reset, iterations slider, force buttons all work in browser.
7. [x] Real FPS recorded against 30 FPS target (conditions stated).
8. [x] Checkpoint presence + license/provenance documented (no legal conclusions).
9. [x] `docs/repo_map.md`, `docs/license_check.md`, `docs/test_report.md` complete.
10. [x] Setup errors logged (`logs/setup_error.log`); repeated failures/stalls diagnosed in local logs.
11. [x] No upstream edits, no commits, GNM + Qwen4 services untouched, servers bound locally.

## Status log

- 2026-12-29: repo inspected (clean tree @ 2b79606), spec read, plan written. GPU contention noted (basalt ~21GB/24GB).
- 2026-12-29: Phase 1 docs written (repo_map.md, license_check.md). Provenance licenses verified via GitHub API.
- 2026-12-29: venv created (uv, python 3.14). FAIL #1: triton driver.c compile — system python3.14 lacks
  Python.h → logged to logs/setup_error.log with diagnosis. Fix: venv recreated on uv-managed standalone
  CPython 3.14.11 (user-local, bundles headers; no system/driver changes). Deps reinstalled from cache.
- 2026-12-29: verify_env.py PASS — RTX 3090, torch 2.14.1+cu126, warp 1.18.0, checkpoint 2026-12-05.pt
  (113,574 params), 10 CUDA steps OK (displacement 6.1mm, peak 55MB). Report logs/verify_env_20261228T213427Z.json.
- 2026-12-29: run_nedo.py 100-step CLI run PASS — total 3.24s (incl. ~3s CUDA-graph/triton warmup),
  steady 2.24 ms/step, peak GPU 116MB, outputs/default_run/. Physics sane: contact energies from step ~51,
  edge_p99 ≤ 1.14, bad_edge_fraction 0.- 2026-12-29: Phase 4 complete — web bridge verified end-to-end: protocol 13/13 PASS, real-browser
  (headless Chrome) 14/14 PASS. Bugs found+fixed (harness-side): three.core.js 404 (r188 split build),
  9-byte WS header broke browser Float32Array alignment (→12-byte aligned header), three r188 does not
  rasterize Int32Array index buffers (→Uint32Array; screenshots were genuinely blank), wind measurement
  → differential vs wind-OFF control (rotating sphere carries drape). Viewer lighting brightened.
- 2026-12-29: Phase 5 complete — iteration sweep (5/15/30: 1.23/2.15/3.66 ms/step, quality flat),
  force (+5 m/s² +drag) net Δx +2.6 mm (35× no-force spread), gust scenario; determinism note: identical-
  config repeats differ ≤0.06 m (GPU atomics). Web bench: viewer 52.6–60 FPS (≥30 target met), solver
  ~290 steps/s ≈1.0× realtime, under basalt GPU contention. docs/test_report.md written.
- 2026-12-29: Final review — git tree: only additive untracked harness files (no upstream edits, no
  commits); servers 127.0.0.1:8790/8791 only; GNM testbed + basalt service untouched. All 11 checklist
  items pass → APPROVED.
