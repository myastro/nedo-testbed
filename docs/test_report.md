# NeDO Harness — Test Report (Phase 5)

Task spec: `/tmp/ae356112-7c62-476b-a8cb-7d17d8b1c023.md` (FR-1..FR-4, Phases 1..5, §7 acceptance).
Report generated: 2026-12-29 (UTC). All numbers below were **measured on this machine**; conditions are stated per measurement. Raw evidence lives in `logs/` and `outputs/`.

---

## 1. Environment (measured)

| Item | Value | Evidence |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3090 24 GB | `scripts/verify_env.py` → `logs/verify_env_20261228T213427Z.json` |
| GPU contention | **Shared**: Qwen4 `basalt` serving service resident (~21.9 GB, ~100 % util during tests). NeDO peak usage 116–142 MB → fits in headroom; all timings below are *under contention*. | `nvidia-smi`, `logs/web_benchmark.log` (`gpu_peak_mb`) |
| Python env | Isolated `.venv` (uv): CPython **3.14.11** (uv-managed standalone build), torch **2.14.1+cu126**, warp **1.18.0+cu12**, numpy **2.5.5**, scipy 1.18.1, trimesh 5.2.6, websockets 17.4, selenium 4.55.0, Pillow 13.0.0 | `logs/setup_venv.log`, `logs/setup_deps.log` |
| Checkpoint | Real in-repo pre-trained weights `checkpoints/2026-12-05.pt` — **113,574 params** | hello/verify_env JSON |
| Browser | Headless Chrome (`--headless=new`, SwiftShader GL) + chromedriver 159.0.8154.112 (`~/.local/share/nedo-tools/`) | `scripts/test_browser.py` |
| Viewer deps | Three.js **0.188.0** vendored locally (`web/vendor/`, MIT, `PROVENANCE.txt`); no CDN at runtime, no Node build step | `web/vendor/` |
| Servers | `web/server.py` binds **127.0.0.1:8790** (HTTP static, CORS + COOP/COEP) and **127.0.0.1:8791** (WebSocket) only | `ss -ltnp` (pid 14553) |

Isolation: nothing installed system-wide; GNM testbed (`~/Projects/gnm-testbed`) and the `basalt` service were not modified or stopped at any point.

---

## 2. How to reproduce (commands)

```bash
cd ~/Projects/nedo

# Phase 2 — env verification (GPU, checkpoint load, 10-step CUDA inference)
.venv/bin/python scripts/verify_env.py

# Phase 3 — single-command 100-step CLI run (GNM-style)
.venv/bin/python run_nedo.py                      # uses configs/default.yaml
.venv/bin/python run_nedo.py --iterations 30 --dt 0.002 --output outputs/x   # knob overrides
NEDO_CHECKPOINT=checkpoints/2026-12-05.pt .venv/bin/python run_nedo.py       # env injection

# Phase 4 — web harness
.venv/bin/python web/server.py                    # serves http://127.0.0.1:8790 + ws://127.0.0.1:8791
.venv/bin/python scripts/test_web_protocol.py     # WS protocol smoke test (13 checks)
.venv/bin/python scripts/test_browser.py          # real-browser end-to-end test (14 checks)

# Phase 5 — scenarios
.venv/bin/python run_nedo.py --iterations 5  --output outputs/iter_sweep/it5
.venv/bin/python run_nedo.py --iterations 15 --output outputs/iter_sweep/it15
.venv/bin/python run_nedo.py --iterations 30 --output outputs/iter_sweep/it30
.venv/bin/python run_nedo.py --force 5 0 0 --drag 0.5 --output outputs/force_test
.venv/bin/python run_nedo.py --gust-strength 8 --gust-freq 2 --output outputs/gust_test
```

Logs: `logs/phase5_scenarios.log`, `logs/phase5_analysis.json`, `logs/web_benchmark.log`,
`logs/browser_evidence/` (6 screenshots + `summary.json` + `pixel_analysis.json`),
`logs/verify_env_*.json`, `logs/setup_error.log`, `logs/force_response_experiment.log`.

---

## 3. Phase results

### Phase 1 — Repo map & license (FR-1) ✅
- `docs/repo_map.md`: structure, core inference code (113,574-param NeDO net), collision modules, **force-injection point** (upstream has *no* external-force API — gravity is scalar −Y in `_predict_step`; the harness injects a velocity impulse `v += a·dt` before each `Solver.step`, documented as an extension), web-demo presence (**none upstream** → bridge built in Phase 4).
- `docs/license_check.md`: repo is **Apache-2.0**; checkpoint `checkpoints/2026-12-05.pt` is shipped in-repo (no download script needed); provenance datasets/tools licenses verified factually via GitHub API (HOOD MIT, ContourCraft MIT, Newton/D-LAYERS/Codim-IPC/Gaia Apache-2.0, fast-collision-detection MIT, **vto-dataset: no license file**). Weights have no separate license statement — ambiguity flagged, **no legal conclusions drawn** (per constraint).

### Phase 2 — Isolated env + verify_env (FR-2, FR-4.2) ✅
- `scripts/verify_env.py` → **PASS**: RTX 3090 detected, torch CUDA OK, checkpoint loaded (113,574 params), **10-step CUDA inference OK** (cloth displacement 6.1 mm, peak GPU 55 MB). Report: `logs/verify_env_20261228T213427Z.json`.
- FR-4.1 error logging: `logs/setup_error.log` contains the full **triton** build traceback (system python3.14 lacks `Python.h` for `driver.c`), the diagnosis, and the fix (venv recreated on uv-managed standalone CPython 3.14.11 which bundles headers — user-local, **no system/driver changes**).

### Phase 3 — GNM-style CLI (FR-2) ✅
Single command, one config file (`configs/default.yaml` controls mesh resolution, layers, dt, iterations, multi-layer contact/penetration options, checkpoint path, output), real checkpoint on CUDA:

| Measurement (100 steps, `cloth_sphere`, it=15, under GPU contention) | Value |
|---|---|
| Total wall time (first run, incl. ~3 s CUDA-graph/triton cold warmup) | 3.241 s |
| Steady-state step time (warm) | **2.238 ms/step** (p95 2.797 ms) |
| Peak GPU memory | 116.4 MB |
| Physics sanity | contact energies active from step ~51, `edge_p99 ≤ 1.14`, `bad_edge_fraction = 0` |

Outputs: `outputs/default_run/{rollout.npz, metrics.jsonl, result.json}`.
Checkpoint injection priority verified: CLI `--checkpoint` > env `NEDO_CHECKPOINT` > config `checkpoint:`.
Note: `result.json` of the *first* run reports `steps_per_second: 30.85` because it averages over the cold-warmup; warm steady-state is 112–154 steps/s (sweep below). Both numbers are real; the distinction is stated for honesty.

### Phase 4 — Web harness (FR-3) ✅
No web demo exists upstream, so the FR-3.2 bridge was built: `web/server.py` (solver thread @30 Hz ticks, binary WS frames) + `web/static/` Three.js viewer. HTTP carries CORS + COOP/COEP (FR-3.1 header requirement) on 127.0.0.1:8790; WS on 8791.

**Protocol test** (`scripts/test_web_protocol.py`): **13/13 PASS** — frame streaming (~290–300 steps/s ≈ 1.0× realtime at dt=1/300), pause stops stream, reset pushes frame 0 + rest frame, iterations/force/gust controls reflected server-side.

**Browser test** (`scripts/test_browser.py`, headless Chrome): **14/14 PASS** (final run; `logs/browser_evidence/summary.json`):

| Check | Measured |
|---|---|
| Page load + WS connect + WebGL context | OK (`hello`: RTX 3090, 3,362 cloth verts, 2,948 body verts, 113,574 params) |
| Play → solver frames streaming | frame=120 within window |
| **Live mesh deformation** | max sample Δ = **0.533 m**; gravity fall: mean y dropped **0.294 m** from rest |
| **FPS ≥ 30 target** | viewer median **52.6 FPS** (samples 51.3–55.1; earlier run median 60.0) — headless SwiftShader + GPU contention |
| Pause | frame stream stops (3861 → 3861) |
| Reset | mesh back to rest pose, drift **0.00e+00 m** |
| Iterations slider | slider=5 → HUD/server iterations=5 (live) |
| Force controls | wind slider 20 → server `force.ax=20`; **Δpeak mean_x = +0.0146 m** vs wind-OFF control run; gust kick **+0.0026 m** |

Visual evidence: screenshots show the rendered scene (pixel analysis: cloth ≈2.4 % blue-dominant px, collider ≈48 % gray px of the 3D area; frame-to-frame diff 1.2 % while playing — `logs/browser_evidence/pixel_analysis.json`).

**Bugs found & fixed during Phase 4 verification** (all harness-side; upstream untouched):
1. `three.core.js` 404 — three.js r188 splits its build; `three.module.js` imports `./three.core.js`, which was not vendored → module graph failed. Fixed (vendored + PROVENANCE updated).
2. WS frame header was 9 bytes → browser `Float32Array` view threw `RangeError` (needs offset % 4 == 0). Python `np.frombuffer` has no alignment requirement, so the protocol test never caught it. Fixed: 12-byte aligned header (`uint32 tag | uint32 frame | uint32 count | float32[...]`) in server, viewer, and test.
3. **Blank render**: three.js r188 does not rasterize plain `Int32Array` index buffers — screenshots were genuinely empty (GPU framebuffer readback: 0 non-background px) while draw calls were issued. Fixed with `Uint32Array` indices → 43 % of viewport pixels render.
4. Wind-effect measurement methodology: the scene's rotating sphere carries the drape around, cancelling end-window averages. Fixed with a **differential test** (wind-OFF control run + peak-in-window metric); force response confirmed monotonic in strength (`logs/force_response_experiment.log`: peak mean_x +0.0017/+0.0105/+0.031 m for 0/20/60 m/s²).
5. Test idempotency: server state persisted between test sessions; fixed by enforcing pause+reset at session start and waiting for pushed frames before measuring.

### Phase 5 — Scenarios + benchmarks (NFR performance) ✅

**Iteration sweep** (100 steps each, warm kernel cache, under contention; `logs/phase5_scenarios.log`):

| iterations | steady ms/step | steps/s | edge_p99 (final) | bad_edge_fraction |
|---|---|---|---|---|
| 5  | 1.230 | 154.2 | 1.1412 | 0.0 |
| 15 | 2.145 | 135.3 | 1.1395 | 0.0 |
| 30 | 3.661 | 112.0 | 1.1393 | 0.0 |

Speed/stability tradeoff visible in timing (3× cost from 5→30 iters). For this small scene the quality metrics stay flat across the sweep — the learned optimizer converges at low iteration counts here; heavier scenes would shift this.

**External force scenarios** (vs no-force baseline; `logs/phase5_analysis.json`):

| Scenario | net mean Δx (end) | max vertex deviation vs baseline |
|---|---|---|
| baseline (no force) | −0.0007 m | — |
| `--force 5 0 0 --drag 0.5` | **+0.0026 m** (≈35× the no-force spread) | 0.067 m |
| `--gust-strength 8 --gust-freq 2` | +0.0002 m (oscillatory, nets out) | 0.052 m |

**Honesty note (determinism):** repeated *identical-config* runs differ by up to **0.0595 m** max-vertex (GPU atomics / FP non-determinism — the solver is not bit-reproducible). The max-deviation force signal (0.067 m) is therefore only marginally above the run-to-run noise floor; the **mean-drift** signal (+2.6 mm net, 35× baseline spread) and the browser differential wind test (+14.6 mm peak, control-cancelled) are the reliable force evidence.

**FPS vs 30 FPS target (NFR):**
- **Solver (server):** median **290 steps/s** over 128 running bench windows ≈ **0.97–1.0× realtime** (dt=1/300 → 300 steps/s = 1.0×), median lag 0.026 s, max lag 1.0 s (clamped catch-up bursts under contention). (`logs/web_benchmark.log`; the `steps_per_sec` max of 12,377 is a short-window artifact right after reset and is not cited as throughput.)
- **Viewer (browser):** median **52.6–60 FPS** in headless Chrome (SwiftShader software GL) **while the GPU was shared with the basalt service** → **target ≥30 FPS met with margin**, conditions stated.
- CLI warm throughput: 112–154 steps/s (iteration-dependent) — i.e. the solver alone runs faster than 30 Hz × 10 substeps realtime; the 30 FPS web target is about end-to-end frame delivery, which is met.

---

## 4. Blockers & issues encountered (all resolved or documented)

| # | Issue | Resolution / status |
|---|---|---|
| 1 | triton build failure: system python3.14 missing `Python.h` | Diagnosed in `logs/setup_error.log`; venv recreated on uv standalone CPython (bundles headers). No system/driver changes. **Resolved.** |
| 2 | User's browse-connected browser offline (`paired-offline`) | Fallback: headless Chrome + matching chromedriver downloaded user-local (`~/.local/share/nedo-tools/`). **Resolved** (documented deviation from "use the connected browser"). |
| 3 | `nedo-examples.zip` assets behind Dropbox | Avoided: procedural `cloth_sphere` scene needs no downloads. External-asset scenes (`twist`, `teapot`, …) untested. **Documented limitation.** |
| 4 | three.core.js 404 / Float32 alignment / Int32Array rasterization | See Phase 4 bug list. **Resolved.** |
| 5 | GPU contention (basalt ~21.9 GB, 100 % util) | NeDO fits (peak ≤142 MB); all timings labeled "under contention". basalt never touched. **Documented condition.** |
| 6 | vto-dataset has no LICENSE file | Flagged factually in `docs/license_check.md`; no legal conclusions. **Documented.** |

No hard blockers remain.

## 5. Limitations

- **External force is a harness extension** (velocity impulse before `Solver.step`); upstream NeDO exposes no force API. Gravity remains the upstream scalar −Y.
- **WebGL, not WebGPU**: spec §2.2 mentions WebGPU; the FR-3.2 harness path (Three.js over WebSocket) was implemented with vendored Three.js r188 WebGL2 renderer. No Node.js build step was needed (plain ES modules + vendored files).
- **Headless SwiftShader FPS** is a software-GL measurement; the ≥30 FPS target was met in this setup. Desktop hardware-accelerated rendering was not measured.
- **GPU non-determinism** (atomics) → run-to-run vertex noise up to ~6 cm over 100 steps; small force signals must be read differentially (mean/peak metrics), not per-vertex.
- Scenes requiring external assets were not exercised (Dropbox-gated).
- The `basalt` service and GNM testbed were preserved untouched, per constraints; NeDO timings include their GPU contention.

## 6. Acceptance criteria (spec §7) → evidence

| Criterion | Status | Evidence |
|---|---|---|
| Solver inference error-free in isolated venv | ✅ | `verify_env.py` PASS; CLI 100-step run; `logs/verify_env_20261228T213427Z.json` |
| One config file controls simulation params (GNM-style) | ✅ | `configs/default.yaml` (resolution, layers, dt, iterations, contact options, checkpoint); knob overrides + env injection verified |
| Real-time cloth deformation visible & controllable in browser | ✅ | 14/14 browser checks; Δ0.53 m deformation, fall 0.29 m; play/pause/reset/iterations/force all exercised; screenshots in `logs/browser_evidence/` |
| Weight presence + license constraints documented | ✅ | `docs/license_check.md` (checkpoint in-repo, 113,574 params; provenance licenses; ambiguity flagged, no legal conclusions) |
| (NFR) ≥30 FPS benchmark logged | ✅ | Viewer 52.6–60 FPS; solver ~290 steps/s ≈ 1.0× realtime; `logs/web_benchmark.log`, `summary.json` |
| (NFR) Isolation | ✅ | Project-local `.venv`; 127.0.0.1-only binds; GNM + basalt untouched |
| (FR-4.1) Setup errors logged | ✅ | `logs/setup_error.log` (full tracebacks + diagnosis) |
| (Phase 5 DoD) Iteration/force scenario tests + report | ✅ | This document + `logs/phase5_scenarios.log`, `logs/phase5_analysis.json` |

**Verdict: all acceptance criteria pass with measured evidence.** Remaining risks are the documented limitations above (chiefly GPU-contention timing variance and solver non-determinism).