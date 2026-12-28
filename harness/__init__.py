"""NeDO harness package: additive tooling around the upstream NeDO repository.

Modules:
    sim — shared scene/model/solver builder + step driver with harness-level
          external-force injection (used by run_nedo.py and web/server.py).

Nothing here modifies upstream NeDO code; see docs/repo_map.md for the
external-force injection rationale.
"""