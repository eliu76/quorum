"""Template baseline: a fixed rule table of textbook gating hierarchies.

This is the bar a local LLM must beat. Rules are data; a rule is instantiated only
if its parent was instantiated and all of its markers are in the panel.
"""

from __future__ import annotations

from dataclasses import dataclass

from quorum_spike.schema import (
    Hierarchy,
    MarkerState,
    Panel,
    Population,
    normalize_antigen,
)

Markers = dict[str, MarkerState]


@dataclass(frozen=True)
class Rule:
    """One template population.

    ``options`` are alternative marker sets (e.g. B cells by CD19 or by CD20); the
    first option whose markers are all in the panel is used. Marker names are
    normalized (``normalize_antigen``) spellings, as ``Panel.markers()`` returns.
    """

    name: str
    parent: str
    options: tuple[Markers, ...]


LEUKOCYTES = "CD45+ leukocytes"
T_CELLS = "T cells"
CD4_T = "CD4 T cells"

RULES: tuple[Rule, ...] = (
    Rule(LEUKOCYTES, "Singlets", ({"CD45": "+"},)),
    Rule(T_CELLS, LEUKOCYTES, ({"CD3": "+"},)),
    Rule(CD4_T, T_CELLS, ({"CD4": "+"},)),
    Rule("CD8 T cells", T_CELLS, ({"CD8": "+"},)),
    Rule("gamma-delta T cells", T_CELLS, ({"TCRGD": "+"},)),
    Rule("Regulatory T cells", CD4_T, ({"CD25": "+", "CD127": "lo"},)),
    Rule("B cells", LEUKOCYTES, ({"CD19": "+"}, {"CD20": "+"})),
    Rule("NK cells", LEUKOCYTES, ({"CD3": "-", "CD56": "+"},)),
    Rule("CD16+ NK cells", "NK cells", ({"CD16": "+"},)),
    Rule("CD16- NK cells", "NK cells", ({"CD16": "-"},)),
    Rule("Classical monocytes", LEUKOCYTES, ({"CD14": "+", "CD16": "-"},)),
    Rule("Intermediate monocytes", LEUKOCYTES, ({"CD14": "+", "CD16": "+"},)),
    Rule("Non-classical monocytes", LEUKOCYTES, ({"CD14": "lo", "CD16": "+"},)),
    Rule("Myeloid dendritic cells", LEUKOCYTES, ({"HLADR": "+", "CD11C": "+"},)),
    Rule("Plasmacytoid dendritic cells", LEUKOCYTES, ({"HLADR": "+", "CD123": "+"},)),
    Rule("Granulocytes", LEUKOCYTES, ({"CD66B": "+"}, {"CD15": "+"})),
)


def template_hierarchy(panel: Panel) -> Hierarchy:
    """Instantiate the rule table against ``panel``."""
    available = panel.markers()
    pops: list[Population] = []
    if any(c.role == "viability" for c in panel.channels):
        pops.append(Population(name="Live cells", parent=None, markers={}, kind="viability"))
        pops.append(Population(name="Singlets", parent="Live cells", markers={}, kind="singlets"))
    else:
        pops.append(Population(name="Singlets", parent=None, markers={}, kind="singlets"))
    present = {p.name for p in pops}
    for rule in RULES:
        if rule.parent not in present:
            continue
        for option in rule.options:
            if all(normalize_antigen(m) in available for m in option):
                pops.append(Population(name=rule.name, parent=rule.parent, markers=dict(option)))
                present.add(rule.name)
                break
    return Hierarchy(panel_id=panel.panel_id, source="template", populations=pops)
