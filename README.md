# Quorum

An open flow cytometry gating agent. This repository is a monorepo:

- `packages/quorum-core` - Apache-2.0, shared types (empty in Phase 0-1)
- `packages/quorum-flow` - GPL-3.0-or-later, flow cytometry data layer
- `spike` - GPL-3.0-or-later, Phase 0 planner harness

See `LICENSING.md` for the license split and `docs/superpowers/` for specs and plans.

## Development

Environment manager is [pixi](https://pixi.sh) (Python 3.10):

    pixi run lint
    pixi run typecheck
    pixi run test

Without pixi: `python -m venv .venv && .venv/bin/pip install -e packages/quorum-core
-e packages/quorum-flow -e spike pytest hypothesis ruff mypy tomli types-pyyaml`.
CI makes no model calls and uses only synthetic FCS fixtures.
