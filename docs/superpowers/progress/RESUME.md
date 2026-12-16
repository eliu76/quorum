# Resume point — Phase 0–1 build (session limit handoff, 2026-12-15)

Branch: `phase-0-1`. Plan: `docs/superpowers/plans/2026-12-15-phase-0-1.md`.
Spec: `docs/superpowers/specs/2026-12-15-phase-0-1-design.md`.
Process: superpowers:subagent-driven-development (manager = controller session; planner = pre-flight;
builders = one implementer per task; reviewers = task review + scoped re-review; final whole-branch review on the strongest model).

## Status
- Tasks 1–5: complete and reviewed (Phase 0 spike harness ready to run on the PC: `spike/planning/README.md`).
- Task 6: built (commit 6e7dea2) and reviewed: **Needs fixes** (missing `.gitattributes` breaks the byte-identical fixture test on Windows; see ledger). Next step: fix round 1, scoped re-review (base 6e7dea2), then Task 7.
- Tasks 7–17: not started.

## Binding context for the next manager
- Pre-flight findings F1–F29 and their rulings: `phase-0-1-preflight.md` (all accepted). Each builder applies the rulings that mention its task.
- Manager rulings and deferred minors: `phase-0-1-ledger.md`.
- Dev env: `.venv` (Python 3.13) via `python3 -m venv .venv && .venv/bin/pip install -e packages/quorum-core -e packages/quorum-flow -e spike pytest hypothesis ruff mypy tomli`; pixi cannot reach conda-forge in the cloud workspace; CI (pixi, Py3.10, Linux+Windows) is the authority.
- Known for Task 7: FlowKit raises a raw `KeyError` on `missing_keywords.fcs` (map to a named error); `empty.fcs` loads with 0 events (raise `EmptySampleError`).
- CI: the latest run showed "Startup failure", likely the Actions policy blocking `prefix-dev/setup-pixi`; allow it and re-run.
- Push after each task's review passes; never merge to `main` without the user.
