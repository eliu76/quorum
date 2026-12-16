# Quorum Phase 0–1 design

Status: approved · 2026-12-15

## Intent

Quorum is an open agent engine for expert scientific analysis that is trusted (established
verifiers plus a conformal error guarantee), bounded (hard token budget, zero dollars) and
reusable (domain packs). Flow cytometry gating is the first domain pack.

Phase 0 answers the riskiest questions before the agent is built: is there enough expert-gated
data, can a local model plan a gating hierarchy, and does it beat a template baseline. Phase 1
builds the data layer every later phase stands on, proven by one study going end to end:
load → gate with a fixed hierarchy → score → export.

Full project context lives in the planning doc ("Quorum: project plan", tabs: plan,
architecture deep dive, work breakdown, problem selection review).

## Goals

- Phase 0: a checked-in dataset registry; a reproducible spike comparing a local model, a free
  frontier chat model and a template baseline on five published panels; a go/reshape decision.
- Phase 1: an installable `quorum-flow` package that loads FCS 2.0–3.1 files, normalizes
  channels, compensates, transforms, holds gates in a typed model, exports them, and runs a
  vertical slice in CI in under a minute.

## Non-goals (this phase)

- No agent loop, verifiers, branching, budget ledger or conformal calibration (Phases 2–5).
- No web app, no second domain pack.
- No real-data tests in CI: CI uses synthetic fixtures only.

## Anti-goals

- Spending any money (paid APIs, licenses, hosting, data).
- A result that cannot be regenerated from a clean checkout.
- GPL code imported anywhere `quorum-core` can reach.
- Silent failures: malformed input that loads anyway, or a gate exported in the wrong
  coordinate space.

## Constraints

- Zero budget. Models are local (llama.cpp on the user's RTX 5070, 12 GB) or free tiers,
  recorded once.
- Licensing: `quorum-core` Apache-2.0 with no GPL dependencies; `quorum-flow` GPL-3.0-or-later;
  R tools only in a separate process. Not legal advice.
- Python 3.10 (FlowKit 1.3.x needs ≥3.10; ConvexGating needs ≤3.10). Environments managed by
  pixi.
- Execution split: code, tests and CI are built in a cloud workspace with no access to Zenodo,
  FlowRepository, Bioconductor or a GPU. Anything needing real data or the GPU ships as a
  script the user runs on their PC with one command.

## Approaches

**What happens if the LLM does not beat templates (decided: both).**
- A. Anchor the problem: the flow pack keeps going and the LLM narrows to naming and ordering;
  the conformal gating result carries the science.
- B. Anchor the method: the engine's agent story is proven in a second domain where the LLM
  clearly matters. The second pack is the coding pack (tests as verifiers); if the spike goes
  badly, it moves earlier than Phase 8.
The user chose both: A governs the flow pack, B governs the engine.

**How Phase 0–1 gets built (decided: hybrid).**
1. Cloud only, push to GitHub: fast, but real-data steps still need the user.
2. On the user's PC through a linked folder: complete, but needs the desktop link and the PC on.
3. Hybrid (chosen): code, tests and CI in the cloud, pushed to `eliu76/quorum`; real-data and
   GPU steps are one-command scripts run on the PC by the user (or by Claude later if a folder
   is linked).

**Template baseline for the spike (my call).** Considered: (a) retrieve the closest published
OMIP strategy by marker overlap; (b) a hand-written rule table mapping canonical lineage
markers to a standard hierarchy; (c) both. Chosen: (b) first, because (a) leaks the answer when
the test panel is itself an OMIP. Revisit (a) with a leave-one-out library if (b) proves too weak
a baseline.

## Decided how

### Repository layout

```
quorum/
  pixi.toml                # envs: default (py3.10), test, r (later)
  packages/
    quorum-core/           # Apache-2.0, empty interfaces only in Phase 1
    quorum-flow/           # GPL-3.0-or-later
      src/quorum_flow/
        io/                # load_sample, errors
        channels.py        # channel normalization
        compensation.py
        transforms.py
        gates.py           # gate model
        export/            # labeled_fcs.py, gatingml.py, flowjo.py
        sampling.py
        slice.py           # vertical slice runner
      tests/
        fixtures/          # synthetic FCS generator + generated files
  spike/                   # Phase 0 scripts (run on the user's PC)
    registry/              # dataset download, checksum, inspect → registry.yaml
    planning/              # panels, prompts, runners, scoring, results
  docs/superpowers/        # specs and plans
  LICENSE-APACHE, LICENSE-GPL, LICENSING.md
```

### Phase 0

- **Registry.** `pixi run registry` downloads each candidate dataset (Zenodo spectral, Zenodo
  MRD sets, FlowCAP-I, HDCytoData), records SHA-256 checksums, opens a few files with FlowKit and
  writes `registry.yaml`: panel, sample count, label format, labeler count, license, status. It
  resumes interrupted downloads and records failures instead of stopping. The MRD set (17 GB)
  is opt-in.
- **Planning spike.** Inputs: the five published panels (OMIP-069, OMIP-090, OMIP-101, a
  50-color spectral panel, Gao et al. 2023), with answers kept in a separate file. Three
  planners produce a hierarchy in one shared JSON schema:
  1. local model through a llama.cpp server, JSON-schema constrained output;
  2. a free frontier chat model, prompt pasted by hand, response saved to a file;
  3. the template baseline.
  Scoring per study: share of expert final populations recovered, parent–child edge agreement,
  invented markers or populations (hallucinations), plus a short manual rubric (sensible /
  partly / not). Results go to `spike/planning/results.md`.
- **Answer keys.** `spike/planning/experts.md` (already transcribed from the papers, with
  sources) is converted to the shared JSON schema. Planners never see it.
- **Matching rule (my call).** A planner's population matches an expert population when their
  marker signatures agree (same required positive and negative markers, ignoring scatter and
  viability gates); names are used only as a tie-break. Edges match when both endpoints match.
- **Template baseline (my call).** A rule table for a standard human blood hierarchy
  (live → singlets → CD45+ leukocytes → T (CD3+: CD4, CD8, γδ, regulatory), B (CD19/CD20),
  NK (CD56/CD16), monocytes (CD14/CD16 subsets), dendritic cells (CD11c, CD123), granulocytes),
  instantiated only with markers present in the panel. It is written and committed before
  anyone opens the answer key.
- **Rubric and rater (my call).** A written rubric is committed before any run: *sensible* = the
  lineage backbone is right and every gate uses markers in the panel; *partly* = backbone right
  but more than a quarter of expert populations missing or misplaced; *not* = backbone wrong or
  invented markers. Claude rates blind (planner identity hidden), and the user spot-checks.
- **Local model (my call).** Qwen3.5-9B, Q6_K GGUF (about 7 GB), with Gemma 4 12B QAT Q4_0 as a
  second run if time allows. Three seeds per planner and panel.
- **Decision rule.** "Beats" means more expert populations recovered on at least 3 of 5 studies,
  averaged over seeds; ties do not count. Go (full planner) if the local model is sensible on at
  least 3 of 5 studies and beats the baseline. Otherwise reshape per Approach A and bring the
  coding pack forward per Approach B. If the frontier model passes and the local model does not,
  escalate per Model escalation below.

### Phase 1

- `load_sample(path) -> Sample` wraps FlowKit/FlowIO; returns events plus normalized metadata;
  every malformed input raises a named error from one error hierarchy.
- Channel normalization maps channels to (antigen, fluorochrome, measurement) from both name
  keywords. Cases it must handle: marker text only in the short ($PnN) or only in the long ($PnS)
  name; spellings such as "CD4-FITC", "CD4 FITC", "FITC-A"; area, height and width variants of one
  detector; vendor-specific scatter and time names; spectral data already unmixed; human versus
  mouse antigen names (CD3 versus CD3e); clone or vendor codes used as names.
- Compensation uses the file's spillover matrix by default, an override file otherwise, and is
  skipped for spectral-unmixed data.
- Transforms: logicle by default (per-channel parameters estimated from data), arcsinh for
  mass cytometry; the transform is stored with every gate.
- Gate model: rectangle, polygon, ellipse, quadrant, boolean; each gate records its parent and
  the transform it was drawn in.
- Export, in order of trust: labeled FCS (original channels plus one 0/1 channel per
  population; always produced), GatingML 2.0, FlowJo workspace through FlowKit. Each export is
  tested by re-importing and comparing per-event membership exactly.
- Downsampling is seeded and stratified so populations under 0.1% survive; fitted gates apply to
  all events.
- Vertical slice: a synthetic study with known populations goes load → fixed hierarchy → score
  → export in CI.
- Real-data check (amended 2026-12-15): Phase 1 also exits only when `pixi run slice-real` runs
  on the Zenodo spectral set on the user's PC. Truth comes from the study's own published
  gated-population FCS files, matched back to each donor's parent (or largest ancestor) file, because
  the PDF gives the gating strategy but not gate coordinates and Phase 1 has no gate-fitting tools.
  It checks loading, channel normalization, transforms and labeled-FCS export on real data. CI never
  touches real data.

### Testing

- Test-first for all package code.
- Synthetic FCS fixtures generated by a seeded script (known populations, spillover, saturated
  events, missing keywords, truncated files; float32 only, because FlowIO writes no other data type) and checked in; no real data in CI.
- CI on GitHub Actions: lint (ruff), types (mypy strict on core), tests, zero model calls.

## Model escalation (decided by the user)

Start with the local model. If its plans prove unsatisfactory (fails the decision rule, or
scores badly on the verifiers in later phases), move up to a free-tier hosted model for the
planning step only: one call per panel, every response recorded and replayable. Local stays the
default, and Quorum must still run fully offline in reduced mode (LLM names and orders a
template) when no hosted model is available.

## Left to the builder

- Exact logicle parameter estimation method, within FlowKit's supported transforms.
- File-level naming inside each module, error class names, fixture sizes.
- Whether FlowJo export ships in Phase 1 or is marked experimental, decided by the round-trip
  test result.
