# Phase 0 rubric (committed before any run)

Each planner output (hierarchy for one panel and seed) is rated by one of three labels.
Raters see anonymized outputs only; planner identity is hidden until all ratings are recorded.

- **sensible**: the lineage backbone is right and every gate uses markers in the panel.
- **partly**: backbone right but more than a quarter of expert populations missing or misplaced.
- **not**: backbone wrong or invented markers.

## Matching rule

A planner population matches an expert population when their marker signatures agree (same
required positive and negative markers, ignoring scatter and viability gates); names are used
only as a tie-break. Edges match when both endpoints match.

## Decision rule

"Beats" means more expert populations recovered on at least 3 of 5 studies, averaged over
seeds; ties do not count. Go (full planner) if the local model is sensible on at least 3 of 5
studies and beats the baseline. Otherwise reshape per Approach A and bring the coding pack
forward per Approach B. If the frontier model passes and the local model does not, escalate per
Model escalation in the spec.

## Process

Claude rates blind (planner identity hidden); the user spot-checks.
