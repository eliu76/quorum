import json
from pathlib import Path

import pytest

from quorum_spike.schema import Channel, Hierarchy, Panel, Population, normalize_antigen

PANEL_DIR = Path(__file__).parents[1] / "planning" / "panels"


def _panel() -> Panel:
    return Panel(
        panel_id="T",
        species="human",
        tissue="blood",
        instrument="conventional",
        channels=[
            Channel(antigen="CD3", fluorochrome="FITC", role="marker"),
            Channel(antigen="CD4", fluorochrome="PE", role="marker"),
            Channel(antigen="TCRgd", fluorochrome="APC", role="marker"),
            Channel(antigen=None, fluorochrome="LD", role="viability"),
        ],
    )


def _h(*pops: Population) -> Hierarchy:
    return Hierarchy(panel_id="T", source="test", populations=list(pops))


def test_cumulative_markers_inherit() -> None:
    h = _h(
        Population(name="T", parent=None, markers={"CD3": "+"}),
        Population(name="CD4 T", parent="T", markers={"CD4": "+"}),
    )
    assert h.cumulative_markers("CD4 T") == {"CD3": "+", "CD4": "+"}


def test_cumulative_child_overrides() -> None:
    h = _h(
        Population(name="A", parent=None, markers={"CD3": "+"}),
        Population(name="B", parent="A", markers={"CD3": "hi"}),
    )
    assert h.cumulative_markers("B") == {"CD3": "hi"}


def test_cumulative_skips_non_cells_ancestors() -> None:
    h = _h(
        Population(name="Live", parent=None, markers={"LD": "-"}, kind="viability"),
        Population(name="T", parent="Live", markers={"CD3": "+"}),
    )
    assert h.cumulative_markers("T") == {"CD3": "+"}
    assert h.cumulative_markers("T", cells_only=False) == {"LD": "-", "CD3": "+"}


def test_validate_ok() -> None:
    h = _h(Population(name="T", parent=None, markers={"CD3": "+", "TCRGD": "-"}))
    assert h.validate_against(_panel()) == []


def test_validate_detects_unknown_parent() -> None:
    h = _h(Population(name="B", parent="Nope", markers={"CD3": "+"}))
    assert any("parent" in p for p in h.validate_against(_panel()))


def test_validate_detects_cycle() -> None:
    h = _h(
        Population(name="A", parent="B", markers={}),
        Population(name="B", parent="A", markers={}),
    )
    assert any("cycle" in p for p in h.validate_against(_panel()))


def test_validate_detects_duplicate_name() -> None:
    h = _h(
        Population(name="A", parent=None, markers={}),
        Population(name="A", parent=None, markers={}),
    )
    assert any("duplicate" in p for p in h.validate_against(_panel()))


def test_validate_detects_marker_not_in_panel() -> None:
    h = _h(Population(name="A", parent=None, markers={"CD99": "+"}))
    assert any("CD99" in p for p in h.validate_against(_panel()))


def test_validate_compares_normalized() -> None:
    h = _h(Population(name="A", parent=None, markers={"TCRγδ": "+", "cd3": "+"}))
    assert h.validate_against(_panel()) == []


def test_cumulative_on_cycle_terminates() -> None:
    h = _h(
        Population(name="A", parent="B", markers={"CD3": "+"}),
        Population(name="B", parent="A", markers={"CD4": "+"}),
    )
    assert set(h.cumulative_markers("A")) == {"CD3", "CD4"}


def test_markers_normalized() -> None:
    assert _panel().markers() == {"CD3", "CD4", "TCRGD"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HLA-DR", "HLADR"),
        ("cd4", "CD4"),
        ("TCRγδ", "TCRGD"),
        ("TCRgd", "TCRGD"),
        ("TCR Vδ2", "TCRVD2"),
        ("TCR Vdelta2", "TCRVD2"),
        ("TCRVd2", "TCRVD2"),
        (" CD 45 RA ", "CD45RA"),
    ],
)
def test_normalize_antigen(raw: str, expected: str) -> None:
    assert normalize_antigen(raw) == expected


@pytest.mark.parametrize("n", range(1, 6))
def test_panels_load(n: int) -> None:
    panel = Panel.model_validate(json.loads((PANEL_DIR / f"S{n}.json").read_text("utf-8")))
    assert panel.panel_id == f"S{n}"
    assert len(panel.markers()) >= 10


def test_s5_lin_expanded() -> None:
    panel = Panel.model_validate(json.loads((PANEL_DIR / "S5.json").read_text("utf-8")))
    assert {"CD3", "CD19", "CD56"} <= panel.markers()
    assert "LIN" not in panel.markers()
    lin = {c.fluorochrome for c in panel.channels if c.antigen in ("CD19", "CD56")}
    assert lin == {"APC/Fire750"}


def test_structural_and_off_panel_split_matches_validate_against() -> None:
    from quorum_spike.schema import Channel, Hierarchy, Panel, Population

    panel = Panel(
        panel_id="T",
        species="human",
        tissue="x",
        instrument="conventional",
        channels=[Channel(antigen="CD3", fluorochrome=None, role="marker")],
    )
    h = Hierarchy(
        panel_id="T",
        source="x",
        populations=[
            Population(name="A", parent="Nope", markers={"CD3": "+", "ZZZ9": "+"}),
        ],
    )
    assert h.off_panel_markers(panel) == ["ZZZ9"]
    assert h.structural_problems(panel) == ["population 'A' has unknown parent 'Nope'"]
    assert sorted(h.validate_against(panel)) == sorted(
        h.structural_problems(panel)
        + [f"population 'A' uses marker {m!r} not in panel" for m in ["ZZZ9"]]
    )


PARITY_CASES = [
    "HLA-DR", "cd4", "TCRγδ", "TCRΓΔ", "TCRgd", "TCR Vδ2", "TCR Vdelta2", "TCR Vd2",
    "Vδ2", " CD 45 RA ", "CD3e", "Ki-67", "", "PD-1", "CD45RA", "γδ T",
]  # fmt: skip


@pytest.mark.parametrize("raw", PARITY_CASES)
def test_normalize_antigen_parity_with_quorum_flow(raw: str) -> None:
    """quorum_flow carries a deliberate copy; it must not drift from the spike original."""
    from quorum_flow.channels import normalize_antigen as flow_normalize

    assert flow_normalize(raw) == normalize_antigen(raw)
