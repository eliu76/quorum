# Pre-flight conflict scan: Quorum Phase 0-1

Inputs: plan `docs/superpowers/plans/2026-12-15-phase-0-1.md`, spec `docs/superpowers/specs/2026-12-15-phase-0-1-design.md` (binding), data files in `spike/planning/data/` (registry.md, panels.md; experts.md was NOT read for content beyond the S5 header lines).
Verification env: `/tmp/fkenv` = Python 3.13.18 (NOT 3.10), FlowKit 1.3.2, FlowIO 1.4.0, flowutils 1.2.2, numpy 2.5.5, pandas 2.3.3. Python-3.10 behaviour is unverified here.
Findings are `F<n>` (section 5); tables reference them. "OK" = consistent.

## 1. Pairwise table (tasks sharing a file or an interface)

| # | Tasks | Produced vs consumed (exact names/types) | Finding |
|---|---|---|---|
| P1 | T1-T2 | T1: `quorum_spike.__version__`, `spike/pyproject.toml`; T2 adds `schema.py`, needs pydantic | OK. spike/pyproject deps (pydantic) not stated, only pixi deps are (F18) |
| P2 | T1-T3 | T1 package skeleton; T3 `template.py` | OK |
| P3 | T1-T5 | T1 says later tasks add pixi tasks `spike-prompts/-local/-score`; T5 Files list omits `pixi.toml` | Mismatch (F18) |
| P4 | T1-T7 | T1 creates `quorum_flow/__init__.py` only; T7 creates `quorum_flow/io/load.py`, errors.py | No `io/__init__.py` (and none for `export/`, T12/T13) in any Files list (F18) |
| P5 | T1-T15 | pixi task `slice` | pixi.toml not in T15 Files; `slice.py` has no `main`/CLI in Interfaces (F18) |
| P6 | T1-T16 | pixi task `registry` (+`--include-large`) | Same as P5 (F18) |
| P7 | T1-T17 | pixi task `slice-real <dir>` | Same as P5 (F18); task takes a positional arg |
| P8 | T2-T3 | `Panel`, `Hierarchy`, `Population`, `markers()`, `validate_against` vs `template_hierarchy(panel)->Hierarchy` | Marker-name normalization side undefined: template uses `TCRGD`, panel antigen is `TCRgd` (F15) |
| P9 | T2-T4 | `Hierarchy.cumulative_markers`, `Population.kind` vs `match_populations` on cumulative markers of `kind=="cells"` | cumulative_markers merges viability/scatter ancestors; spec says ignore them (F14) |
| P10 | T2-T5 | `Hierarchy.model_json_schema()`, `validate_against` vs `plan_with_llama`/`load_pasted` | OK type-wise; llama.cpp must accept pydantic `$defs`/`additionalProperties` schema (F11). Cycle in LLM output could loop `cumulative_markers` unless validate runs first (F11) |
| P11 | T2-T8 | `normalize_antigen(str)->str` vs "copy the function" into `channels.py` | Copy is not the same rules: T8 adds mouse->human aliases; Greek `γδ` needs explicit map (`'γδ'.upper()=='ΓΔ'`); no parity test (F16) |
| P12 | T2-T4 | S1-S5 panels vs answer keys `validate_against` | S5 is six separate panels, `Lin` composite channel (F15) |
| P13 | T3-T4 | Template and answer keys both through `Hierarchy`; scored by `match_populations` | Same as P9 (F14); T3 test expects cumulative `{CD45:+,CD3:+,CD4:+}` only for a panel with no viability channel |
| P14 | T3-T5 | `template_hierarchy(panel)->Hierarchy(source="template")` vs `spike-score` | OK |
| P15 | T4-T5 | `score(pred,truth,panel)->Score`, answers dir vs `spike-score` + `test_prompt_contains_no_answers` | OK signature. T4 "Consumes" omits `Panel`, minor. Blind rating and decision rule not produced (F13); leak test weak (F12) |
| P16 | T5-T16 | both in `quorum_spike`, `spike/pyproject`, pixi.toml, CLI conventions | Registry has no CLI spec (F18); spike now depends on GPL `quorum_flow` (F17) |
| P17 | T6-T7 | fixtures `basic_31, v30, v20, truncated, not_fcs, empty, unicode name ü, spill_31` vs `load_sample` | `UnsupportedFCSVersionError` has no fixture (F19); empty loads fine in FlowKit so loader must check (F19) |
| P18 | T6-T8 | `odd_names.fcs` vs `normalize_channels` | OK as spec'd; spec cases not covered (F27) |
| P19 | T6-T9 | `spill_31.fcs`, `$SPILLOVER` via `create_fcs(metadata_dict)` | OK (create_fcs lowercases keys, `spillover` read back verbatim). Convention observed = true @ S; `events @ inv(S)` correct |
| P20 | T6-T10 | `saturated_31.fcs`, `saturate_frac` | Values above `$PnR` map to >1 in Logicle (1.35 for 1e7) - finite. NaN/inf map silently to -1 (F2) |
| P21 | T6-T11 | `basic_31.fcs` + `.truth.npz` | OK; hypothesis fixture health (F10) |
| P22 | T6-T12 | fixtures as export input | float32 only (F3, F24) |
| P23 | T6-T13 | `basic_31`, `spill_31` | Compensation space lost in export (F6) |
| P24 | T6-T14 | `basic_31` 100 000 events, 0.05% pop >= 40 events | File size contradiction: 100k x 10 ch x 4 B = 4.0 MB vs "under 2 MB" (F7) |
| P25 | T6-T15 | `basic_31.fcs.truth.npz` naming vs `<fcs>.truth.npz` | OK (name = `basic_31.fcs.truth.npz`). Regeneration could overwrite hand-authored `basic_31.gates.yaml` in same dir (T15) if generator wipes `data/` (F18) |
| P26 | T6-T16 | spike tests need FCS fixtures from `packages/quorum-flow/tests/fixtures` | Cross-package path/importability not specified (F18) |
| P27 | T6-T17 | `make_synthetic_fcs(...)` imported from `tests/fixtures/make_fixtures.py` | Importable only with conftest/pythonpath; exact-row subsets must be taken from the float32 read-back, not the float64 generator (F3) |
| P28 | T7-T8 | `LoadedSample.pnn: list[str]`, `pns: list[str|None]` vs `normalize_channels(pnn, pns)` | FlowKit returns `''` for missing $PnS; loader must convert to `None` (F19) |
| P29 | T7-T9 | `LoadedSample.spillover: DataFrame|None`, `compensated: bool` vs `compensate()` | Loader never sets `compensated`; fine. Only `spillover`/`$SPILL`/`$COMP` keyword for 3.1 tested (F19) |
| P30 | T7-T10 | `events` float64, `metadata` dict vs `default_transforms` | Top-of-scale `t` source unspecified; metadata keys are lower-case without `$` (e.g. `p3r`) (F26) |
| P31 | T7-T11 | `LoadedSample` -> `membership` | OK |
| P32 | T7-T12 | `LoadedSample.metadata` copied into `create_fcs(metadata_dict)` | Keys lower-case; event-layout keys (`par,tot,begindata,p*b...`) must be excluded (plan says so). OK |
| P33 | T7-T13 | `LoadedSample` vs FlowKit `Session(fcs_samples=[Sample])` | FlowKit needs `flowkit.Sample`, not `LoadedSample`; `max_events` subset can't be reproduced from path (F4) |
| P34 | T7-T14 | `events: ndarray` | OK |
| P35 | T7-T15 | `load_sample` in slice | OK |
| P36 | T7-T16 | `load_sample` in `inspect_dataset` | spike -> GPL quorum_flow (F17); FCS 4.x/other versions raise (good, "failed" record) |
| P37 | T7-T17 | `load_sample`, `LoadedSample` rows as bytes-hash | Real Zenodo files may differ in dtype/scale from the parent (F22) |
| P38 | T8-T10 | `ChannelInfo.index/role` vs `default_transforms(channels)` | Role `unknown` (e.g. `FITC-A`) has no transform rule stated (default needed) (F26) |
| P39 | T8-T13 | `ChannelInfo.pnn` as FlowKit Dimension id | OK (FlowKit uses PnN) |
| P40 | T8-T15 | `normalize_channels` | OK |
| P41 | T8-T16 | marker list in `DatasetRecord` | OK |
| P42 | T8-T17 | roles in `real_check.md` | OK |
| P43 | T9-T10 | order compensate -> transform; `compensated=True` | OK. Fixture-without-matrix path warns (F21) |
| P44 | T9-T13 | gates carry a transform, not a compensation reference | Mismatch: FlowKit dimensions default `compensation_ref='uncompensated'`, our membership uses compensated events (F6) |
| P45 | T9-T15 | `compensate()` on `basic_31` (no matrix) | `warnings.warn` in slice (F21) |
| P46 | T10-T11 | `TransformSpec`, `apply_transform` vs `Gate.transforms` | Pydantic/YAML handling of frozen dataclass with tuple-of-tuples (F9) |
| P47 | T10-T13 | `TransformSpec(kind, params)` vs `flowkit.transforms.LogicleTransform(param_t,param_w,param_m,param_a)` / `AsinhTransform(param_t,param_m,param_a)` | `params` keys undefined; FlowKit asinh has no cofactor (F2) |
| P48 | T10-T14 | transformed events -> `stratified_subsample` | Test input (raw vs transformed) unspecified (F8) |
| P49 | T10-T15 | `default_transforms`, YAML gate coordinates | Gate coordinates are in FlowKit's normalized space (~0..1), not raw (F2) |
| P50 | T10-T17 | `default_transforms` consumed | Consumption purpose not stated in T17 text (F26) |
| P51 | T11-T12 | `GatingTree.membership -> dict[str, ndarray]` vs `export_labeled_fcs(membership)` | OK. Gate-id -> channel name sanitization collisions (F24) |
| P52 | T11-T13 | `RectangleGate.bounds`, `PolygonGate.vertices`, `EllipseGate.distance`, `QuadrantGate.quadrant`, `BooleanGate.operands` vs FlowKit `RectangleGate`, `PolygonGate`, `EllipsoidGate(...distance_square)`, `QuadrantGate(dividers, quadrants)`, `BooleanGate(bool_type, gate_refs)` | Ellipse `distance` vs `distance_square`; quadrant model differs (one gate per quadrant vs one gate with all quadrants; ids `++` invalid xs:ID); boolean refs need path/complement; rectangle is [min, max) (F5) |
| P53 | T11-T15 | `GatingTree.from_yaml`, `to_yaml`; `basic_31.gates.yaml` | No discriminator field -> cannot parse union from YAML (F9) |
| P54 | T12-T13 | `ExportError`, `export/` package | `export/__init__.py` unlisted (F18); FlowKit raises `NotImplementedError`/`ValueError` not `ExportError` (F5) |
| P55 | T12-T15 | `export_labeled_fcs`, `read_labels` | OK |
| P56 | T12-T17 | `export_labeled_fcs`, `read_labels` in round trip | OK. Float32 truncation of float64/int originals (F24) |
| P57 | T13-T15 | `export_gatingml`, `export_flowjo` | FlowJo ellipse unsupported; fixture gates yaml must avoid ellipse/quadrant for "all three export files exist" or catch ExportError (F5) |
| P58 | T14-T15 | `stratified_subsample` | Plan's slice text doesn't say where subsampling is used; OK otherwise |
| P59 | T15-T17 | pixi task pattern, fixtures, pipeline | OK |
| P60 | T16-T17 | `registry.yaml`/`data_dir` vs `run_real_check(data_dir)` | T17 assumes parent files exist in Zenodo set; registry.md says 56 files = 8 populations x 7 donors (F22) |
| P61 | T2-T16 | spike package, `schema.py` unused by registry | No coupling; listed for the shared package only. OK |
| P62 | T4-T3 (ordering) | spec: template committed before answer key opened | `experts.md` already in the tree and no git repo exists (F28) |

Pair rows: 62.

## 2. Per-task self-consistency (17 rows)

| Task | Self-consistent? | Notes (tests vs signatures, files, ordering) |
|---|---|---|
| T1 | Mostly | Smoke test asserts `quorum_core` has not imported flowsom/diptest/rpy2: passes trivially (core imports nothing) - weak but harmless. Lives under quorum-flow tests yet imports `quorum_spike` (fine in pixi env). No `git init`/remote step (F18). LICENSE texts must be written offline (GPL-3.0 is ~35 KB) - builder risk only. Ordering OK |
| T2 | No | `Panel.markers()` normalization unspecified vs `validate_against` (F15); `test_panels_load` ">=10 markers" ok for S1-S4, S5 = six 11-color panels with composite `Lin` channel (F15); `TCRγδ->TCRGD` requires explicit transliteration (F16); `cumulative_markers` needs cycle guard. Ordering OK |
| T3 | Mostly | Rule table "only if all markers in panel" vs live/singlets (no markers) vs viability marker leaking into cumulative (F14). `test_template_skips_missing_branch` fine. Commit-before-key claim unverifiable (F28) |
| T4 | No | Matching/edge rules ambiguous with non-cell intermediates (F14); `Score` lacks invented populations (spec: "invented markers or populations"); `Consumes` omits `Panel`. Step 3 "check each with validate_against" will fail S5 (F15) |
| T5 | No | Tests use `httpx.MockTransport` but `plan_with_llama(panel, base_url, model, seed, cache_dir)` has no client injection (F11); invalid-hierarchy error type unnamed (F11); results.md has planner identity next to blank rubric (F13); leak test weak (F12). Consumes T4 `answers/` only in a test. pixi.toml unlisted (F18) |
| T6 | No | "each under 2 MB" vs 100k events (4.0 MB) (F7); spec fixtures `missing keywords`, `odd bit widths` absent and bit widths impossible with `create_fcs` (F3); `create_fcs` needs a file handle; `PopSpec.means` key type (pnn?) unstated. Rare 0.05% pop >= 40 events: use exact allocation (50), not random draw (binomial P(<40) ~ 8%) |
| T7 | Mostly | Not-FCS raises plain `ValueError`, truncated raises `FCSParsingError`, empty loads fine (F19). `UnsupportedFCSVersionError` defined, untested. `io/__init__.py` unlisted. `test_unicode_path_loads`: verified FlowKit loads `Path` with space+ü OK |
| T8 | Mostly | Test list vs spec cases (F27). `("Ir191Di","191Ir_DNA1")` role unspecified. "same rules" copy (F16). `FITC-A` -> unknown consistent with Review Focus 3 |
| T9 | Mostly | `override` precedence vs spec wording (F20); "warn once" ambiguous (per call?) (F21); spec "skipped for spectral-unmixed" realized only via `already_compensated` flag (Ruling in plan, acceptable) |
| T10 | Mostly | `t` source and `params` keys undefined; mass asinh cofactor 5 not expressible in FlowKit params without conversion (F2, F26); `test_round_trip` rtol-only fails near zero for large w (F2); `test_saturated_events_finite` passes vacuously because FlowKit maps NaN/inf to -1 (F2) |
| T11 | No | Gate union lacks discriminator (F9); `EllipseGate.distance` vs FlowKit squared (F5); polygon lib claim false (F1); hypothesis + large fixture (F10); `test_quadrant_partition` needs a stated tie rule; BooleanGate operands referencing non-parents need evaluation-order/cycle rule (the cycle check lists parents only) |
| T12 | Mostly | Float32 truncation, name-collision after sanitizing (F24). `read_labels` keyed by gate id via `$PnS`: verified `/` in `$PnS` round-trips |
| T13 | No | File handles vs paths (F4); WSP cannot write ellipse; quadrant ids invalid; compensation lost (F5, F6); `test_transformed_coordinates_preserved` duplicates round trip (F25). xfail fallback already allowed by plan |
| T14 | No | Contradiction between "keep up to floor events from every occupied bin" and `test_size_exact` (F8) |
| T15 | Mostly | Needs gates in normalized transformed coordinates (F2); compensate warning (F21); `<60 s` wall-time assertion flaky on Windows CI (F29); F1 >= 0.98 on a 50-event population depends on fixture separation (PopSpec sd vs means) |
| T16 | No | DatasetRecord lacks spec fields (label format, labeler count, license, sample count) (F23); HDCytoData and FlowRepository not HTTP-downloadable; Zenodo gives MD5 not SHA-256; Range-resume test needs a custom handler (`SimpleHTTPRequestHandler` ignores Range); URL/licence source (`registry.md`) not named |
| T17 | No | Edits the binding spec inside a task (F22); premise "parent file" unverified (F22); consumes `default_transforms` without stated use; modifying spec bullet text not specified beyond "Ruling's wording" |

## 3. Conflicts with Global Constraints and the spec; reviewer-flaggable defects

- Python: pinned 3.10 in plan/spec; verification env here is 3.13 so 3.10 is untested (F29). `str | None` etc. fine on 3.10.
- Licensing: dependency audit from installed METADATA: FlowKit BSD, FlowIO BSD, flowutils BSD, bokeh BSD-3, contourpy BSD-3 (others well known permissive: numpy/scipy/pandas BSD, lxml BSD, anytree Apache-2, pyarrow Apache-2, networkx BSD, pydantic/PyYAML/pytest/ruff/mypy MIT, httpx BSD-3, hypothesis MPL-2.0 dev-only). No GPL third-party package. matplotlib is NOT a FlowKit 1.3.2 dependency (Requires: anytree, bokeh, contourpy, flowio, flowutils, lxml, networkx, numpy, pandas, psutil, pyarrow, scipy; `import matplotlib` fails in the env). Its licence (PSF-based) is not GPL, so adding it would be legal, but it is unnecessary (F1).
- "No GPL package is imported in this phase" is literally violated by T16 (`quorum_spike` imports GPL `quorum_flow`); quorum-core remains clean (F17).
- Spec deviations: fixtures list (F3/F27), registry fields (F23), blind rating + decision rule (F13), real-data check wording (F22), spectral-skip compensation (F20), Task 17 editing spec (F22).
- Reviewer-flaggable: tests asserting little (T1 sys.modules, T5 leak test, T10 `saturated_finite` vacuous, T13 `transformed_coordinates_preserved`, T15 wall-clock); deliberate duplicate `normalize_antigen` (F16); tests depending on float equality of rare-pop counts; hypothesis misuse (F10).

## 4. Practical builder risks (verified in /tmp/fkenv unless noted)

- `flowkit.Sample(path, preprocess=False, subsample=0)`: works; accepts `str` and `Path`; unicode+space path OK; `get_events(source='raw')` float64; `pns_labels` give `''` for missing; `version` returns `'3.0'`/`'2.0'`/`'3.1'`; spillover string in `get_metadata()['spillover']`.
- `flowio.create_fcs(file_handle, event_data_flat_list, channel_names, opt_channel_names=None, metadata_dict=None)`: takes an OPEN BINARY HANDLE, flat list, float32 only (`DATATYPE F`), header `FCS3.1`, keys lower-cased with `$` stripped, `$PnR` overridable (verified `p2r=2`), empty event list works (0 events). Header rewrite `FCS3.1`->`FCS3.0`/`FCS2.0` loads in FlowKit. flowkit can read back what create_fcs writes (round trip within float32 precision).
- Non-FCS bytes raise `ValueError` (int parse), truncated raises `flowio.exceptions.FCSParsingError`; neither is a FlowIO-specific "not FCS" error.
- `import flowkit.transforms` fails (module lives at `flowkit._models.transforms`); use `from flowkit import transforms`. `LogicleTransform(param_t, param_w, param_m, param_a)`, `AsinhTransform(param_t, param_m, param_a)`, both have `.apply` and `.inverse`; 1-D or (n,1) input OK; output normalized by `t`; Logicle with `w=0` equals Asinh; values > t exceed 1.0; NaN/inf silently become -1.0. Round trip: rel err <= 1.8e-8 (w=0), 5.8e-7 (w=1), 1.4e-4 near zero for w=2.25 (abs err ~5e-10).
- `flowkit.export_gatingml(gating_strategy, file_handle, sample_id=None)`: needs a binary handle; invalid docs are written silently (a Rectangle-style `range_min/max` on a Polygon dimension produced schema-invalid XML; quadrant ids `Q++` invalid `xs:ID`). `parse_gating_xml(path)` re-reads only schema-valid files. Verified exact equal membership after round trip for rectangle, polygon, ellipse.
- `Session.export_wsp(file_handle, group_name)`; verified round trip via `Workspace(path, fcs_samples=[Sample])` + `analyze_samples()` for rectangle+polygon with exact equality; `EllipsoidGate` raises `NotImplementedError`; quadrant/boolean not verified through WSP.
- FlowKit rectangle: min inclusive, max exclusive. Polygon: `flowutils.gating.points_in_polygon` (matplotlib not used).
- There is no `Vertex` class in 1.3.2; polygon vertices are tuples/arrays.
- Hypothesis + large fixture: function-scoped fixture health check and 200 ms deadline (F10).
- `.git` does not exist in `/home/claude/quorum`; plan requires commit-per-task and push to `phase-0-1` (F18).
- Windows CI: non-ASCII fixture filename `unicode name ü.fcs` is fine in git on Windows/Linux; macOS NFD normalization possible (not in CI).

## 5. Findings and proposed rulings

F1. matplotlib is not a FlowKit dependency (T11, Global Constraints, T1 pixi deps).
Ruling: use `flowutils.gating.points_in_polygon` (BSD; the exact function FlowKit uses) for polygon containment, no matplotlib — it is already installed with FlowKit and guarantees identical edge semantics for the Task 13 exact-equality round trip — cost if wrong: `ModuleNotFoundError` on CI, or polygon edge events differing from FlowKit's membership and failing the round trip.

F2. FlowKit transform API/semantics differ from the plan's assumptions (T10, T13, T15).
Ruling: import via `from flowkit import transforms`; fix `TransformSpec.params` keys to `t,w,m,a` (logicle) and `t,m,a` (asinh); implement mass cofactor 5 as `t = 5*sinh(m*ln10)`; document transformed space as FlowKit's normalized scale (~0..1+); reject non-finite input with `TransformError` before applying (FlowKit maps NaN/inf to -1 silently); round-trip test uses `rtol=1e-6, atol=1e-6` — it matches how FlowKit evaluates gates and the spec's "no silent failure" — cost if wrong: gates authored in raw units, silent -1 values, or a flaky property test.

F3. `create_fcs` limits (T6, T12, T17): file handle API, float32 only, no integer datatypes, no "odd bit widths" or "missing keywords" generation.
Ruling: generate fixtures in float32; drop "odd bit widths" from the fixture list (spec amendment note) and cover missing keywords by byte-editing `odd_names.fcs`; Task 17 test subsets must be taken from the float32 read-back — the writer cannot emit other datatypes and a hand-rolled writer is out of scope — cost if wrong: spec fixture claim unmet; exact-row tests failing from float64/float32 mismatch.

F4. Export APIs take file handles; FlowJo export needs `flowkit.Sample` objects and `group_name` (T13).
Ruling: wrappers open `path` as `wb`, build `flowkit.Sample(sample.path, preprocess=False, subsample=0)` (raise `ExportError` if the `LoadedSample` was subsampled via `max_events`), pass `group_name="quorum"` — it is the only supported call shape — cost if wrong: `TypeError` at first export or FlowJo workspace referencing wrong events.

F5. FlowKit gate semantics and export limits (T11, T13).
Ruling: our rectangle is `lo <= x < hi`; ellipse stores `distance` and exports `distance_square=distance**2` with the same inclusive rule FlowKit uses (verify once in test); quadrant model: keep one-gate-per-quadrant in our model, map to a FlowKit QuadrantGate with sanitized NCName ids (`Q_pp`, `Q_pm`...); boolean mapped with `{'ref','path','complement'}`; sanitize all gate ids to xs:ID in GML while preserving the original in a label; catch `NotImplementedError`/`ValueError` from FlowKit and re-raise as `ExportError` naming the gate type; FlowJo ellipse = documented xfail (plan already allows) — exact per-event equality is the acceptance test — cost if wrong: schema-invalid GatingML written silently or one-event membership differences at boundaries.

F6. Compensation is not part of the gate's coordinate space (T9, T11, T13).
Ruling: gates/exports record the compensation matrix used (`GatingTree.membership` takes the compensated sample; exports add the matrix as a FlowKit comp matrix and set `compensation_ref`); add a `spill_31` round-trip test — spec anti-goal "gate exported in the wrong coordinate space" covers compensation — cost if wrong: silent wrong membership in FlowJo/GatingML for any compensated sample.

F7. Fixture size limit contradicts the fixture definition (T6).
Ruling: raise the limit to 5 MB for `basic_31.fcs` (4.0 MB) and generate the other fixtures at <=20k events (<=0.8 MB each); allocate population counts exactly (rare pop = 50 of 100 000) — the rare-population tests need the 100k size — cost if wrong: builder shrinks the file and Task 14's rare-pop test becomes meaningless, or repo bloat.

F8. `stratified_subsample` is self-contradictory (T14).
Ruling: allocate per-bin quota `min(floor, bin_size)` smallest bins first until `n` is exhausted, fill the remainder uniformly at random, always return exactly `n` unique indices; test on transformed marker channels of `basic_31` — keeps `test_size_exact` and the <0.1% survival goal both true — cost if wrong: either size test fails or rare population is dropped silently.

F9. Gate union has no discriminator and YAML cannot dump tuples (T11, T15).
Ruling: add `kind: Literal[...]` to each gate model, use a pydantic discriminated union, serialize with `model_dump(mode="json")` + `yaml.safe_dump` — needed for `from_yaml` to type-check and for the round-trip test — cost if wrong: `to_yaml` raises or `from_yaml` returns wrong gate types.

F10. Hypothesis tests with large fixtures (T10, T11).
Ruling: session-scoped fixtures, `settings(deadline=None, max_examples=50)`, property tests on a 5 000-event slice — avoids `HealthCheck.function_scoped_fixture` and deadline flakes — cost if wrong: flaky CI on Windows.

F11. T5 interface gaps.
Ruling: add `client: httpx.Client | None = None` to `plan_with_llama`; define `InvalidPlanError(Exception)` (carries the validation messages) and `LlamaUnavailableError`; include a schema hash and temperature in the cache key; run `validate_against` before any scoring or `cumulative_markers` call — tests as written cannot inject MockTransport otherwise — cost if wrong: tests monkeypatch internals or the run crashes on a cyclic hierarchy.

F12. `test_prompt_contains_no_answers` is weak (T5).
Ruling: check all five panels, whole-word case-insensitive match of every answer population name (>=3 chars) that is not a panel marker, and also assert the prompt omits the source URLs of `answers/` — the spec's key guarantee is that planners never see answers — cost if wrong: undetected leak invalidates the spike.

F13. Blind rating and the spec's decision rule are not produced (T5; spec Phase 0).
Ruling: `spike-score` also writes a shuffled anonymized `rating_sheet.md` plus a separate key file, and computes "beats" (more recovered on >=3 of 5, ties excluded) and "sensible >=3/5" columns in `results.md` — spec requires blind rating and a decision rule — cost if wrong: unblinded rubric bias and a hand-computed go/reshape decision.

F14. Matching/edge semantics ignore the spec's "ignore scatter and viability gates" (T2, T3, T4).
Ruling: `cumulative_markers(name, cells_only=True)` skips markers of non-`cells` ancestors; edges are between a population and its nearest `cells`-kind ancestor; add `n_pred_unmatched` to `Score` for invented populations — the spec's matching rule and the hallucination metric — cost if wrong: viability-dye naming differences zero out recall and bias the go/reshape decision.

F15. S5 is six panels; `Lin` is a composite channel; marker normalization side undefined (T2, T4).
Ruling: S5.json is the union of the six panels (distinct antigens), `Lin` expanded into CD3/CD19/CD56 channels sharing one fluorochrome; `Panel.markers()` and `validate_against` both return/compare `normalize_antigen` output — otherwise key validation fails (`Lin` vs CD3) and `TCRgd` vs `TCRGD` mismatches — cost if wrong: false "marker not in panel" failures or false hallucination counts.

F16. Deliberate copy of `normalize_antigen` in T8 (T2, T8).
Ruling: keep the copy (packages independent) with a header comment naming the original; add a parity test in `spike/tests` over a shared case list (alias table excluded), and implement `γδ->GD` explicitly in both — a reviewer will flag silent drift — cost if wrong: template/answer naming diverges from channel naming.

F17. Licensing wording (T1, T16).
Ruling: license `quorum-spike` GPL-3.0-or-later in LICENSING.md (it imports GPL `quorum_flow`), reword the constraint to "no third-party GPL package", add a check that `quorum-core` declares no dependencies and imports nothing from flow/spike — spec anti-goal is GPL reaching core — cost if wrong: compliance ambiguity.

F18. Task wiring omissions (T1, T5, T6, T7, T12, T13, T15, T16, T17).
Ruling: add `pixi.toml` as Modify in T5/T15/T16/T17, specify `main(argv)` entry points for `slice.py`, `real_check.py`, `registry.py`, add `io/__init__.py`, `export/__init__.py`, list pydantic/yaml/httpx in spike deps, add `git init` + remote `eliu76/quorum` branch `phase-0-1` to T1, make `make_fixtures.py` write only its own files, add `conftest.py` exposing fixtures to spike tests — "one command on the PC" is a deliverable CI doesn't cover — cost if wrong: pixi tasks fail on the user's machine.

F19. Loader error mapping (T7).
Ruling: sniff the first 6 header bytes (`FCS2.0/3.0/3.1` accepted; `FCS` + other version -> `UnsupportedFCSVersionError`; else `NotFCSError`), catch `ValueError`/`FCSParsingError`/`OSError` at the boundary, check `event_count == 0` -> `EmptySampleError`, convert `''` to `None`, add a `v40.fcs` fixture and test — otherwise one named error is untested and `ValueError` leaks — cost if wrong: raw exceptions reach users.

F20. Compensation precedence (T9; spec).
Ruling: `override` wins over the file matrix when given; file matrix is the default; Phase 1 takes a DataFrame only (no override-file reader); spectral skip via `already_compensated=True` as the plan ruled — spec wording is ambiguous, explicit user input should win — cost if wrong: swapped precedence, trivial to flip.

F21. Warning inside the vertical slice (T9, T15).
Ruling: `run_slice` only calls `compensate` when `sample.spillover is not None` and otherwise records "no matrix" in `report.json`; `test_missing_matrix_warns...` uses `pytest.warns`; ensure pytest config does not use `filterwarnings = error` for that path — avoids a warning failing CI — cost if wrong: red CI on a harmless warning.

F22. Task 17 edits the binding spec and rests on an unverified premise.
Ruling: the controller (user) approves the spec amendment before the build starts, not a builder at T17; define `labels_from_population_files(parent, populations)` where `parent` is an explicit argument (the largest ancestor population file per donor if the Zenodo set has no ungated file: registry.md says 56 FCS = 8 populations x 7 donors) and report matched fraction without failing — Phase 1 exit check would otherwise be untestable — cost if wrong: `slice-real` cannot produce labels; fallback to load/channels/transform/export check only (which the plan already accepts).

F23. Registry task vs registry.md and spec (T16).
Ruling: transcribe `datasets.yaml` from `spike/planning/data/registry.md` (name it as input); carry label format, labeler count, license, sample count into `DatasetRecord`; mark HDCytoData (Bioconductor object) and FlowRepository (login/click-through) `manual: true` with status `needs_manual`, not `failed`; `expected_sha256` optional because Zenodo publishes MD5; Range test uses a custom handler — cloud workspace has no network to verify URLs — cost if wrong: registry.yaml missing spec fields; fabricated checksums.

F24. Labeled FCS export fidelity (T12).
Ruling: raise `ExportError` if casting original events to float32 changes any value; dedupe sanitized channel names with a numeric suffix and test collisions (`CD4+ T` vs `CD4- T`) — spec: "silent failures" are anti-goals — cost if wrong: silently altered original channels or clobbered label channels.

F25. `test_transformed_coordinates_preserved` is self-referential (T13).
Ruling: parse the exported GatingML and assert each dimension has the transformation reference and coordinates in transformed units, plus a negative control exporting a raw-space copy and showing membership differs — otherwise it duplicates the round trip and proves nothing independent — cost if wrong: the spec's key anti-goal untested.

F26. Transform defaults underspecified (T10, T15, T17).
Ruling: `t` = channel `$PnR` from metadata (fallback max event value), `unknown` role channels get no transform, 5th percentile taken over the negative values as the plan states, clamp upper to `m/2` as planned; T17 drops `default_transforms` from Consumes unless used — builders otherwise guess — cost if wrong: gate coordinates shift per builder choice.

F27. Channel normalization spec coverage (T8; spec Phase 1).
Ruling: add four parametrized cases: clone/vendor code as name, vendor scatter/time names (e.g. `FS INT LIN`, `Time (s)`), H/W variants of one detector, spectral-unmixed names — spec lists them as "must handle" — cost if wrong: spec non-conformance found in review.

F28. Pre-registration order is not evidenced (T3, T4).
Ruling: `git init` in T1 and add only paths explicitly (never `git add -A`) so `spike/planning/data/experts.md` is committed no earlier than T4; record the template commit hash in the T3 report — spec: template committed before the key is opened — cost if wrong: claim of template-before-key cannot be defended.

F29. Environment and timing (Global Constraints, T15).
Ruling: treat 3.10 as unverified here (CI is the authority per plan Ruling); the `<60 s` test measures only `run_slice`, not fixture generation, with a 2x margin note — spec says "under a minute in CI" — cost if wrong: flaky Windows CI.

Counts: pair rows 62, per-task rows 17, findings 29.
