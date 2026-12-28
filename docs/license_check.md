# License & Asset Provenance Review (FR-4 / NFR 보안·라이선스)

Reviewed: 2026-12-29, repo commit `2b79606`. **Scope note:** this is a factual inventory of license
texts and asset provenance as published by their upstream sources. It is *not* legal advice; final
use decisions (especially commercial use) should be confirmed with counsel / the rights holders.

## 1. NeDO repository code

- `LICENSE` file: **Apache License 2.0** (verified: full Apache-2.0 text present, Jan 2004).
- README states: "NeDO is licensed under Apache License 2.0."
- Practical effect of Apache-2.0 (factual): permits commercial use, modification, distribution,
  patent grant; requires preservation of copyright/license notices and inclusion of NOTICE/attribution
  where provided; no warranty.
- Upstream code acknowledges adaptations: DAT collision code adapted from **Newton**
  (`newton-physics/newton`, Apache-2.0 — verified via GitHub license API), optional fast collision
  backends integrate **fast-collision-detection** (`LuckyIYI/fast-collision-detection`, MIT —
  verified). Both are permissive; attribution obligations should be kept if this code is redistributed.

## 2. Pre-trained checkpoints (shipped in `checkpoints/`)

- Files: `2026-12-05.pt`, `2026-12-08.pt`, `2026-12-28.pt` (~462 KB each), committed in the repo.
- **The repo contains no separate license file for the weights themselves.** The only license statement
  in the repository is the Apache-2.0 `LICENSE` covering the repository contents. Whether the authors
  intended the weights to be covered by Apache-2.0 (or by any other term, e.g. research-only) is
  **not explicitly documented upstream** — this is an ambiguity to flag, not a conclusion.
  - Mitigation for this project: weights are used locally for research/evaluation only; no redistribution
    of the weights is performed by the harness.

## 3. Training data provenance (checkpoint was trained on these)

Per README "Training Data" and "Acknowledgements":

| Source | What | Published license (verified) | Notes |
|---|---|---|---|
| [HOOD](https://github.com/dolorousrtur/hood) | 15 garment assets | Repo shows **MIT license** (GitHub sidebar, fetched 2026-12-29). Dataset archive (`hood_data.zip`, Google Drive) terms **not stated in repo** | Garment *meshes* come from the data archive; archive-level terms unverified. |
| [ContourCraft](https://github.com/dolorousrtur/ContourCraft) | garment assets | Repo license: **MIT** (GitHub license API) | Data archive (`ccraft_data.zip`) terms not stated in repo. |
| [VTO-Dataset](https://github.com/isantesteban/vto-dataset) | 56 human motion sequences | Repo exists but **no license file detected** (GitHub license API: Not Found, 2026-12-29) | Terms unclear → treat as "unlicensed/unknown"; do not redistribute derived assets without checking with authors. Sequences originate from CMU MoCap via AMASS (per NeDO README) — AMASS/CMU terms also apply upstream. |
| [SMPL](https://smpl.is.tue.mpg.de) | body model | Proprietary; registration required; distributed under SMPL license terms (research use; commercial use requires separate license per the site) | Not shipped in this repo; only needed for *training* data prep, not for the harness inference path. |
| Newton | `franka` example assets | Apache-2.0 | Example asset, not needed by harness. |
| D-LAYERS | `two-layers` etc. garments | Apache-2.0 (repo license API) | Example assets. |
| Codim-IPC | `rumba`, `kick` garments | Apache-2.0 (repo license API) | Example assets. |
| Gaia | `squishy-ball`, teapot meshes | Apache-2.0 (repo license API) | Example assets. |

## 4. Example asset bundle

- `nedo-examples.zip` is distributed via a **Dropbox link** in the README (no license file attached to
  the bundle in-repo). The harness does **not** download or use it (procedural scenes only), so this
  ambiguity does not affect the delivered pipeline. If examples are ever used, their per-asset licenses
  (table above) plus the bundle's absence of an explicit license should be considered.

## 5. Third-party Python dependencies of the harness (isolated `.venv`)

| Package | License (factual) |
|---|---|
| torch 2.14.1+cu126 | BSD-3-Clause |
| numpy | BSD-3-Clause |
| scipy | BSD-3-Clause |
| PyYAML | MIT |
| trimesh | MIT |
| warp-lang 1.18.0 (NVIDIA) | NVIDIA Source License (permissive-style; check wheel metadata) |
| websockets | BSD-3-Clause-style (permissive; see package metadata) |
| three.js (vendored for viewer) | MIT |

## 6. Summary for this project

- **Code:** Apache-2.0 — permissive; local use, modification and internal redistribution are
  consistent with the license text; keep notices.
- **Weights:** no explicit separate license upstream; ambiguity flagged. Local research/eval use only
  in this project; no redistribution.
- **Training-data-derived assets:** mixed provenance (MIT repos, one unlicensed repo, proprietary SMPL);
  none of these assets are required by the delivered harness (inference + procedural scenes only).
- **No unsupported legal conclusions are made here;** items marked "unverified/unclear" require
  confirmation with the respective rights holders before commercial exploitation.