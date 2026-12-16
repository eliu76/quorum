from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest

from quorum_spike.schema import Channel, Hierarchy, MarkerState, Panel, Population
from quorum_spike.score import Score, match_populations, score
from quorum_spike.template import template_hierarchy

SPIKE = Path(__file__).resolve().parents[1]
PANELS = SPIKE / "planning" / "panels"
ANSWERS = SPIKE / "planning" / "answers"


def make_panel(*antigens: str) -> Panel:
    return Panel(
        panel_id="T",
        species="human",
        tissue="PBMC",
        instrument="conventional",
        channels=[Channel(antigen=a, fluorochrome=None, role="marker") for a in antigens],
    )


PANEL = make_panel("CD45", "CD3", "CD4", "CD56", "CD19")


def pop(
    name: str,
    parent: str | None,
    markers: dict[str, MarkerState] | None = None,
    kind: Literal["cells", "scatter", "singlets", "viability"] = "cells",
) -> Population:
    return Population(name=name, parent=parent, markers=markers or {}, kind=kind)


def hier(source: str, *pops: Population) -> Hierarchy:
    return Hierarchy(panel_id="T", source=source, populations=list(pops))


def truth_tree() -> Hierarchy:
    return hier(
        "truth",
        pop("Singlets", None, kind="singlets"),
        pop("Live", "Singlets", kind="viability"),
        pop("Leukocytes", "Live", {"CD45": "+"}),
        pop("T cells", "Leukocytes", {"CD3": "+"}),
        pop("CD4 T", "T cells", {"CD4": "+"}),
    )


def test_identical_hierarchy_scores_one() -> None:
    t = truth_tree()
    s = score(t.model_copy(update={"source": "pred"}), t, PANEL)
    assert isinstance(s, Score)
    assert s.recovered == 1.0
    assert s.edge_agreement == 1.0
    assert s.n_truth == 3
    assert s.n_pred_unmatched == 0
    assert s.invented_markers == []
    assert (s.panel_id, s.source) == ("T", "pred")


def test_scatter_gates_ignored() -> None:
    pred = hier(
        "pred",
        pop("CD45+", None, {"CD45": "+"}),
        pop("CD3+", "CD45+", {"CD3": "+"}),
        pop("CD4+", "CD3+", {"CD4": "+"}),
    )
    s = score(pred, truth_tree(), PANEL)
    assert s.recovered == 1.0
    assert s.edge_agreement == 1.0


def test_viability_marker_in_pred_does_not_block_match() -> None:
    pred = truth_tree()
    pred.populations[1] = pop("Dead cell exclusion", "Singlets", {"CD19": "-"}, "viability")
    assert score(pred, truth_tree(), PANEL).recovered == 1.0


def test_states_must_match() -> None:
    truth = hier("t", pop("NK", None, {"CD56": "hi"}))
    pred = hier("p", pop("NK", None, {"CD56": "+"}))
    assert match_populations(pred, truth) == {"NK": None}
    assert score(pred, truth, PANEL).recovered == 0.0


def test_match_on_cumulative_markers_with_name_tiebreak() -> None:
    truth = hier("t", pop("A", None, {"CD3": "+"}), pop("B", None, {"CD3": "+"}))
    pred = hier("p", pop("B", None, {"CD3": "+"}), pop("A", None, {"CD3": "+"}))
    assert match_populations(pred, truth) == {"A": "A", "B": "B"}


def test_matching_is_one_to_one() -> None:
    truth = hier("t", pop("A", None, {"CD3": "+"}), pop("B", None, {"CD3": "+"}))
    pred = hier("p", pop("X", None, {"CD3": "+"}))
    m = match_populations(pred, truth)
    assert sorted(v for v in m.values() if v) == ["X"]
    assert list(m.values()).count(None) == 1


def test_invented_marker_reported() -> None:
    pred = hier("p", pop("X", None, {"CD3": "+", "CD999": "+"}), pop("Y", "X", {"CD888": "-"}))
    s = score(pred, truth_tree(), PANEL)
    assert s.invented_markers == ["CD888", "CD999"]
    assert s.n_pred_unmatched == 2


def test_invented_marker_uses_normalized_antigen() -> None:
    panel = make_panel("HLA-DR", "TCRgd")
    pred = hier("p", pop("X", None, {"HLADR": "+", "TCRGD": "-"}))
    assert score(pred, truth_tree(), panel).invented_markers == []


def test_edge_agreement_partial() -> None:
    truth = hier(
        "t",
        pop("R", None, {"CD45": "+"}),
        pop("A", "R", {"CD3": "+"}),
        pop("B", "A", {"CD4": "+"}),
    )
    # Same cumulative signatures, but B hangs off R instead of A.
    pred = hier(
        "p",
        pop("R", None, {"CD45": "+"}),
        pop("A", "R", {"CD3": "+"}),
        pop("B", "R", {"CD3": "+", "CD4": "+"}),
    )
    s = score(pred, truth, PANEL)
    assert s.recovered == 1.0
    assert s.edge_agreement == 0.5


def test_edges_skip_non_cell_intermediates() -> None:
    truth = hier(
        "t",
        pop("R", None, {"CD45": "+"}),
        pop("Lymph", "R", kind="scatter"),
        pop("T", "Lymph", {"CD3": "+"}),
    )
    pred = hier("p", pop("R", None, {"CD45": "+"}), pop("T", "R", {"CD3": "+"}))
    assert score(pred, truth, PANEL).edge_agreement == 1.0


def test_unmatched_truth_lowers_recovered() -> None:
    pred = hier("p", pop("CD45+", None, {"CD45": "+"}))
    s = score(pred, truth_tree(), PANEL)
    assert s.recovered == pytest.approx(1 / 3)
    assert s.edge_agreement == 0.0


@pytest.mark.parametrize("panel_id", ["S1", "S2", "S3", "S4", "S5"])
def test_answer_key_valid_and_sane(panel_id: str) -> None:
    panel = Panel.model_validate(json.loads((PANELS / f"{panel_id}.json").read_text("utf-8")))
    key = Hierarchy.model_validate(json.loads((ANSWERS / f"{panel_id}.json").read_text("utf-8")))
    assert key.panel_id == panel_id
    assert key.validate_against(panel) == []
    assert key.source.startswith("https://")
    assert sum(p.kind == "cells" for p in key.populations) >= 10
    assert any(p.kind != "cells" for p in key.populations)
    # Key against itself is perfect; template against key lies in [0, 1].
    self_score = score(key, key, panel)
    assert self_score.recovered == 1.0 and self_score.edge_agreement == 1.0
    t = score(template_hierarchy(panel), key, panel)
    assert 0.0 <= t.recovered <= 1.0
    assert 0.0 <= t.edge_agreement <= 1.0
    assert t.invented_markers == []


def test_edge_credited_through_unmatched_intermediate_pred_gate() -> None:
    truth = hier(
        "t",
        pop("R", None, {"CD45": "+"}),
        pop("T", "R", {"CD3": "+"}),
        pop("CD4 T", "T", {"CD4": "+"}),
    )
    pred = hier(
        "p",
        pop("R", None, {"CD45": "+"}),
        pop("Extra", "R", {}),  # unmatched cells gate between R and T
        pop("T", "Extra", {"CD3": "+"}),
        pop("CD4 T", "T", {"CD4": "+"}),
    )
    s = score(pred, truth, PANEL)
    assert s.recovered == 1.0
    assert s.edge_agreement == 1.0
    assert s.n_pred_unmatched == 1


def test_edge_not_credited_under_different_matched_population() -> None:
    truth = hier(
        "t",
        pop("R", None, {"CD45": "+"}),
        pop("A", "R", {"CD3": "+"}),
        pop("B", "R", {"CD19": "+"}),
        pop("C", "A", {"CD4": "+", "CD19": "+"}),
    )
    pred = hier(
        "p",
        pop("R", None, {"CD45": "+"}),
        pop("A", "R", {"CD3": "+"}),
        pop("B", "R", {"CD19": "+"}),
        pop("C", "B", {"CD3": "+", "CD4": "+"}),
    )
    s = score(pred, truth, PANEL)
    assert s.recovered == 1.0
    assert s.edge_agreement == pytest.approx(2 / 3)
