from __future__ import annotations

import json
from pathlib import Path

import pytest

from quorum_spike.schema import Channel, Panel
from quorum_spike.template import template_hierarchy

PANELS = Path(__file__).resolve().parents[1] / "planning" / "panels"


def make_panel(*antigens: str, viability: bool = False) -> Panel:
    channels = [Channel(antigen=a, fluorochrome=None, role="marker") for a in antigens]
    if viability:
        channels.append(Channel(antigen=None, fluorochrome="LD", role="viability"))
    return Panel(
        panel_id="T",
        species="human",
        tissue="PBMC",
        instrument="conventional",
        channels=channels,
    )


@pytest.mark.parametrize("panel_id", ["S1", "S2", "S3", "S4", "S5"])
def test_template_uses_only_panel_markers(panel_id: str) -> None:
    panel = Panel.model_validate(json.loads((PANELS / f"{panel_id}.json").read_text("utf-8")))
    h = template_hierarchy(panel)
    assert h.source == "template"
    assert h.validate_against(panel) == []
    by = {p.name: p for p in h.populations}
    # S2 has no CD45 channel, so the template legitimately stops at singlets there.
    assert ("CD45+ leukocytes" in by) == ("CD45" in panel.markers())
    if "CD45" in panel.markers():
        assert by["CD45+ leukocytes"].kind == "cells"
        assert by["CD45+ leukocytes"].parent is not None


def test_template_skips_missing_branch() -> None:
    h = template_hierarchy(make_panel("CD45", "CD3", "CD4", "CD8", "CD19"))
    names = {p.name for p in h.populations}
    assert "NK cells" not in names
    assert "CD16+ NK cells" not in names
    assert "B cells" in names


def test_template_t_cells() -> None:
    h = template_hierarchy(make_panel("CD45", "CD3", "CD4", "CD8"))
    by = {p.name: p for p in h.populations}
    assert by["CD4 T cells"].parent == "T cells"
    assert by["CD8 T cells"].parent == "T cells"
    cums = [h.cumulative_markers(p.name) for p in h.populations]
    assert {"CD45": "+", "CD3": "+", "CD4": "+"} in cums
    assert {"CD45": "+", "CD3": "+", "CD8": "+"} in cums


def test_template_top_structure_and_alternatives() -> None:
    h = template_hierarchy(make_panel("CD45", "CD20", "CD15", viability=True))
    by = {p.name: p for p in h.populations}
    assert by["Live cells"].kind == "viability" and by["Live cells"].parent is None
    assert by["Singlets"].kind == "singlets" and by["Singlets"].parent == "Live cells"
    assert by["B cells"].markers == {"CD20": "+"}
    assert by["Granulocytes"].markers == {"CD15": "+"}


def test_template_without_cd45_reparents() -> None:
    h = template_hierarchy(make_panel("CD3", "CD4"))
    by = {p.name: p for p in h.populations}
    assert "CD45+ leukocytes" not in by
    assert by["T cells"].parent == "Singlets"
    assert by["CD4 T cells"].parent == "T cells"
    assert h.cumulative_markers("CD4 T cells") == {"CD3": "+", "CD4": "+"}


def test_template_without_cd45_reparents_s2() -> None:
    panel = Panel.model_validate(json.loads((PANELS / "S2.json").read_text("utf-8")))
    h = template_hierarchy(panel)
    assert h.validate_against(panel) == []
    cells = [p for p in h.populations if p.kind == "cells"]
    assert cells
    by = {p.name: p for p in h.populations}
    assert by["T cells"].parent in {"Singlets", "Live cells"}


def test_template_t_subsets_still_require_cd3() -> None:
    h = template_hierarchy(make_panel("CD4", "CD8"))
    assert [p.name for p in h.populations] == ["Singlets"]
