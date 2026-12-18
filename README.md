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

## Running on your PC

Commands are for Windows PowerShell and are the same on any OS. Run them from the repository root.

1. **Environment.** Install [pixi](https://pixi.sh), then run `pixi install` once. This is the
   first time the environment is solved, so commit the resulting `pixi.lock` (FlowKit is pinned
   to the tested 1.3 series, but the lock file is what makes the environment reproducible).
   An NVIDIA driver and the llama.cpp CUDA build are needed only for the Phase 0 spike (local
   model), not for anything else below.
2. **Dataset registry.** `pixi run registry` downloads the candidate datasets into
   `registry-data/` (git-ignored) and writes `spike/registry/registry.yaml`. Add
   `--include-large` (`pixi run registry --include-large`) to also fetch the datasets marked
   large (about 17 GB); otherwise they are listed as `skipped_large`. A dataset with status
   `needs_manual` cannot be downloaded by a script (login, R-only access or click-through): follow
   its `instructions`, place the files in `registry-data/<dataset id>/` and re-run. Check that
   `registry.yaml` contains no absolute local paths, then commit it.
3. **Spike.** Follow `spike/planning/README.md` (prompts, local model, frontier model, scoring).
4. **Vertical slice on synthetic data.** `pixi run slice` runs the data layer on a bundled
   fixture and writes `slice-out/report.json` (plus labeled FCS, GatingML and a FlowJo
   workspace). Options: `--fcs`, `--gates`, `--out`, `--instrument`, `--seed`.
5. **Real-data check.** `pixi run slice-real registry-data/zenodo-15723074` checks the Zenodo
   spectral set and writes `real-check-out/real_check.md` (and `<donor>_labeled.fcs` copies of
   real data; the folder is git-ignored, do not commit it). If file names do not match the
   default donor pattern, pass `--donor-regex "<pattern>"`; a run that finds no donors is
   reported as a problem. Other options: `--out`.

`slice-real` exit codes: 0 all good; 1 data-layer problems (including zero donors found);
2 matching warnings only; 3 bad arguments. `slice` exits 0 on success. `registry` exits 1 only
if every downloadable dataset failed and always writes `registry.yaml`.
