# SDD ledger — plan: docs/superpowers/plans/2026-12-15-phase-0-1.md

Spec: docs/superpowers/specs/2026-12-15-phase-0-1-design.md
Branch: phase-0-1
Roles: manager = controller session; planner = pre-flight subagent; builders = implementer subagents (haiku for mechanical, sonnet for integration); reviewers = task reviewers (sonnet) + final whole-branch reviewer (opus).

## Pre-flight (planner subagent)
Full table: preflight.md (62 pair rows, 17 task rows, 29 findings F1–F29).
Ruling: accept all 29 planner rulings in preflight.md as binding amendments to the plan — they fix real API mismatches verified against FlowKit 1.3.2/FlowIO 1.4.0 — cost if wrong: rework in the affected task, caught by task review.
Ruling: F22 — manager amended the spec now (real-data check uses published population files; float32 fixtures) instead of deferring to Task 17 — keeps the binding spec consistent before build — cost if wrong: one spec edit to revert; user told at the end.
Ruling: F28 — experts.md is already committed (commit 480fc59, before the template); builders of Tasks 2–3 are instructed not to open it, and the Task 3 report records the template commit hash — the file in git cannot be un-committed without rewriting pushed history — cost if wrong: weaker "template before key" evidence, stated openly in results.
Ruling: F18 — git repo, remote and branch phase-0-1 already exist; Task 1 skips git init.
Task 1: complete (commits 98dc9e0..862522b, review clean; minors deferred: CI permissions block, flowkit pin ~=1.3.0, license-files for publishing, pytest --import-mode=importlib before Task 16)
Ruling: ⚠️ pixi.toml/CI/Py3.10 unverifiable here — first GitHub Actions run on phase-0-1 is the check; manager inspects it after Task 2 — cost if wrong: CI red, fixed in a follow-up commit.
Note T2: antigen naming uses first-listed names (CD337, CD159a, BTLA, CCR7, TCRgd); S2 instrument set 'conventional' (not stated in paper). Ruling for Task 4: answer keys must use the same antigen names as panels S*.json (add aliases in the answer key, not in the scorer) — cost if wrong: false misses in scoring.
Task 2: complete (commits 862522b..715c635, review clean; minors: delta alias Vδ/Vdelta/Vd -> carried to Task 4 answer keys and Task 8 normalize parity; S2 instrument guessed conventional)
Ruling: Task 3 template uses the panel's own antigen spellings via normalize_antigen; Task 4 answer keys must spell antigens exactly as S*.json does — cost if wrong: false misses.
Task 3 review: Needs fixes (Important: no RED evidence). Minors folded into fix: weak tests strengthened.
Task 3 fix round 1: RED via stub (7 fail) + stronger tests (5378eec, 7026d1c).
Ruling: template treats the CD45 node as transparent when CD45 is absent (children re-parent to Singlets/Live) — S2 collapsing to Singlets-only would make the baseline artificially weak and bias the go/reshape decision toward the LLM — cost if wrong: baseline slightly over-credited on no-CD45 panels.
Task 3 fix round 2: transparent CD45 (f7916bd).
Task 3: minor (deferred): NK requires CD3 in panel by spec rule.
Task 3 re-review: all addressed. Task 3: minor (deferred): S2 reparent test accepts {Singlets, Live cells}; could pin to Singlets.
Task 3: complete (commits 715c635..f7916bd, review clean after 2 fix rounds)
Task 4 review: Needs fixes (Important: S4 classical monocytes CD16+).
Ruling: edges credited when matched pred parent is the nearest MATCHED cells ancestor of the matched child — spec says "Edges match when both endpoints match"; stricter rule penalized harmless intermediate gates — cost if wrong: edge metric slightly lenient.
Ruling: Tconv in S2/S5 keys does not require CD25 (source says CD25-/+); S5 plasmablasts re-parented per experts.md:94 — fairness of the go/reshape decision — cost if wrong: small recall shifts in two keys.
Task 4 fix round 1: f688e5f.
Task 4: complete (commits f7916bd..f688e5f, review clean after 1 fix round)
Ruling: off-panel markers are scored as invented (not failed seeds); structural errors stay failed seeds — spec requires a hallucination metric — cost if wrong: none material. Choices kept: failed run = 0 recovered; sensible = strict majority of attempted runs.
Task 5 review: Needs fixes (blind rating: no recorded shuffle seed; results.md leaks labels pre-rating). Fix round 1: 7d2286e.
Task 5: minor (deferred): legacy flat rating_key.json raises KeyError (no pre-fix runs exist).
Task 5: complete (commits f688e5f..7d2286e, review clean after 1 fix round)
Task 6 notes for Task 7: missing_keywords.fcs raises raw KeyError in FlowKit -> loader maps to named error; empty.fcs loads with 0 events -> EmptySampleError check.
Task 6: built (6e7dea2), review IN PROGRESS at session-limit handoff — resume by re-running the Task 6 review (base 7d2286e, head 6e7dea2) before dispatching Task 7.
Task 6 review: Needs fixes. Important #1: no .gitattributes -> not_fcs.fcs gets CRLF on Windows checkout, breaking the byte-identical regeneration test; fix with `packages/quorum-flow/tests/fixtures/data/** -text` (or *.fcs/*.npz binary). Minors to fold in: assert rare == 50 exactly; einsum/explicit spillover math or allclose for spill_31 to avoid BLAS ulp drift; narrow pytest.raises(Exception) in test_corrupt_fixtures_fail. NEXT: fix round 1 (resume or fresh implementer with task-6 brief + report + these findings), then scoped re-review, then Task 7.
Task 6 fix round 1: 6175e70 (.gitattributes, rare==50, einsum, narrowed raises).
Task 6: minor (deferred): gitattributes test should skip when not in a git checkout.
Task 6: complete (commits 7d2286e..6175e70, review clean after 1 fix round)
Ruling: load_sample reads bytes and passes BytesIO to FlowKit — FlowKit leaks handles on errors (Windows file locks) — cost if wrong: ~2x peak memory on large files (revisit when huge-file support is built).
Task 7 review: Needs fixes (raw EOFError on short truncation; weak TDD evidence). Fix round 1: 1be74a9 (test-first).
Task 7: minors (deferred): test_load.py:189 exempts 6-byte cut from __cause__ check; IndexError/struct.error branches untested; $COMP keyword not parsed; ~2x peak memory from BytesIO.
Task 7: complete (commits 4136c99..1be74a9, review clean after 1 fix round)
Ruling: builders from Task 8 on are told explicitly to record a behavioural RED (not ModuleNotFoundError) before implementing — two builders skipped TDD — cost if wrong: slightly longer builder turns.
Task 8: minors (deferred): dubious CD4A alias in channels_vocab.yaml; type-ignores in _vocab cache; no installed-wheel package-data test.
Task 8: complete (commits d6587f0..bb19fbd, review clean)
Task 9 note for Task 15: run_slice calls compensate only when sample.spillover is not None (warning fires every call, F21).
Task 9: minors (deferred): already_compensated=True on a compensated sample raises (undocumented); already_compensated+override silently ignores override; no condition-number check on near-singular matrices; _truth reloaded per population in test.
Task 9: complete (commits fd9d974..c27de42, review clean)
Ruling: supersedes F26 — unknown- and viability-role channels get the marker transform (logicle/asinh); scatter/time linear — an unlabeled detector (e.g. FITC-A) is still a fluorescence channel and gates may use it — cost if wrong: one-line change in default_transforms.
Task 10: minors (deferred): all-zero marker channel with no $PnR makes default_transforms raise for the whole sample (watch in real-data check, Task 17); hypothesis range not 0..2^18 (ad hoc check passed); _build ignores extra params.
Task 10: complete (commits e40c3d2..bcca92e, review clean)
Task 11 notes for Task 13: sanitize gate ids to xs:ID (quadrant '++' invalid in GatingML); map tree compensated flag to a FlowKit comp matrix on export. Boolean gates AND in their own parent.
Task 11: minors (deferred): dead median div in test_quadrant_partition; misnamed test_polygon_in_transformed_space; no polygon/ellipse boundary-point tests; rectangle allows lo==hi; NaN events fall in '-' quadrants (FlowKit excludes); GatingTree typed list[Any].
Task 11 notes for Task 13: group four QuadrantGates into one FlowKit QuadrantGate with Quadrant ids + divider refs; express FlowKit operand `complement` via `not`.
Task 11: complete (commits 3dfc182..b4bb02e, review clean)
Ruling: labeled FCS exports RAW original events (not compensated/transformed), keeps $SPILLOVER, atomic temp-file write — labels carry the analysis; other tools re-compensate — cost if wrong: users expecting compensated values in the file.
Task 12 review: Needs fixes (datatype copied -> non-float inputs fail; vacuous spillover test). Fix round 1: b950e75 (+ umask perms).
Task 12 re-review 1: finding 2 open (vacuous assert left), new minor umask race fixed now. Fix round 2: ad8ff17.
Task 12: minors (deferred): no /proc -> fixed 0o644 regardless of umask (macOS/BSD); datatype-I test uses float values (not true int encoding); fd leak if os.fdopen fails.
Task 12: complete (commits 7d0960b..ad8ff17, review clean after 2 fix rounds)
Ruling: compensate() returns the applied matrix in sample.spillover; exporters use spillover= or sample.spillover and raise ExportError when a compensated tree has no known matrix — prevents silently exporting gates in the wrong compensation space — cost if wrong: callers must pass spillover= in edge cases.
Ruling: FlowKit `not` boolean exported with complement=False (FlowKit's not already negates); proven by per-event round trip.
Task 13 notes: FlowJo export supports rectangle/polygon with linear/logicle only (ellipse, quadrant, boolean, asinh raise ExportError; README records it); spillover copied into each FlowJo Sample for FlowKit's reader; not opened in real FlowJo yet (Phase 6 trial).
Task 13 review: Needs fixes (matrix id 'spillover' collides with a gate id). Fix round 1: a627973.
Ruling: FlowJo population names keep original ids except '/' -> '_' (FlowKit's reader splits on '/') — cost if wrong: FlowJo users see '_' instead of '/'.
Ruling: export refuses a compensated tree + uncompensated sample without spillover= — ambiguous matrix — cost if wrong: callers pass the compensated sample.
Task 13: minors (deferred): FlowJo round trip uses midpoint coords only (no boundary events); FlowKit matrix has no transforms:id; logicle polygon fidelity in real FlowJo unproven (Phase 6 FlowJo trial).
Task 13: complete (commits 57c4951..a627973, review clean after 1 fix round)
Ruling: subsampling default bins = clamp(round(2*(n/floor)^(1/d)),2,32) — grid binning with fixed 32 bins/dim fails on 6+ channels; factor 2 is empirical on one fixture — cost if wrong: rare populations under-sampled on real panels; revisit on real data (Task 17 / Phase 2 rare-event check).
Task 14 review: Approved; minors folded (input validation, docstring honesty): 0620c1d.
Task 14: minors (deferred): docstring says ">=7 do not keep" (7 keeps ~35/50, 8 keeps 29; fully keeps only 4-6); ragged docstring wrap; occupancy-targeted bin search if Task 17 shows rare loss.
Task 14: complete (commits 89e342b..0620c1d, review clean)
Task 15 review: Needs fixes (GatingML/FlowJo not re-imported in slice). Fix round 1: 3070c57 (+ round_trip recorded in report.json).
Task 15 fix round 2: 4adfbb9 (exporter name map, per-export errors recorded, compensated slice on spill_31; bug: labeled FCS now written from raw sample since compensated events aren't float32-exact).
Task 15: minors (deferred): spill_31 "truth never opened" claim not test-enforced; FCS-open error branch in _round_trips untested; run_slice does not catch ExportError from labeled export of non-float32-exact (double) FCS -> aborts before report.json (fix before real data if Task 17 hits it).
Task 15: complete (commits c2adc4f..4adfbb9, review clean after 2 fix rounds)
Task 16 note: Zenodo REST API shape unverified live (no network here; fetch permission withdrawn) — first PC run is the check.
Task 16 review: Needs fixes (416/stale-part acceptance, untested resume edges). Fix round 1: deb431b. registry.yaml not committed: produced by the user's PC run.
Task 16: minors (deferred): same-size stale part with no checksum accepted unverified (by design); error/inspect_errors strings can carry absolute local paths into the committed registry.yaml — check before committing the PC-generated file.
Task 16: complete (commits 35d382b..deb431b, review clean after 1 fix round)
Task 17 review: Needs fixes (0% match = false green; bytes-per-row memory; channel subset unreported). Fix round 1: 70bcd3d. Exit codes: 0 ok, 1 data-layer, 2 matching warnings, 3 bad args (argparse usage also 2 — collision noted).
Task 17: minors (deferred): byte comparison treats -0.0 vs 0.0 as different and NaN byte-exact (undocumented); argparse usage errors exit 2, colliding with "matching warnings" exit 2 (could override ap.error to exit 3).
Task 17: complete (commits 68a9a62..70bcd3d, review clean after 1 fix round)
ALL 17 TASKS COMPLETE. Next: final whole-branch review (most capable model).
Final review (opus): ready after fixes. Critical: CI startup_failure since f688e5f (repo/account Actions setting) — user action. Important: slice-real exit 0 with 0 donors; output dirs not gitignored; PC workflow undocumented; flowkit pin loose/no lockfile; (deferred) GatingML/FlowJo export of already_compensated spectral samples.
Ruling: export of spectral samples marked already_compensated deferred to before Phase 2 — needs a design for recording "unmixed, no matrix" in GatingML/FlowJo — cost if wrong: Phase 1 real-data check exports labeled FCS only for such data.
Ruling: pixi.lock to be generated on the user's PC (conda-forge unreachable here); FlowKit pinned >=1.3.2,<1.4 meanwhile — cost if wrong: an unpinned conda dependency drifts before the lock exists.
Final fix wave dispatched (one fixer, all findings).
Final fix wave: complete (commits 53a0ff0..aed5ac6); scoped re-review: all 6 findings ADDRESSED, no new breakage.
minor (deferred): safe_message scrubs only the roots it is given; an OSError path outside those roots (e.g. system temp) could still surface in registry.yaml — check registry.yaml before committing it (already a user-side step).
Final review: clean.
