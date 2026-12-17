"""GatingML export: proven by re-import and exact per-event membership."""

from __future__ import annotations

import re
from pathlib import Path

import flowkit as fk
import numpy as np
import pytest
from export_helpers import full_tree
from lxml import etree

from quorum_flow.channels import normalize_channels
from quorum_flow.compensation import compensate
from quorum_flow.errors import ExportError
from quorum_flow.export.gatingml import export_gatingml, gate_name_map, to_flowkit_strategy
from quorum_flow.gates import GatingTree, RectangleGate
from quorum_flow.io.load import LoadedSample, load_sample
from quorum_flow.transforms import TransformSpec

NCNAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
GML = "http://www.isac-net.org/std/Gating-ML/v2.0/gating"


def prepared(fcs_paths, name: str) -> tuple[LoadedSample, LoadedSample, list]:
    raw = load_sample(fcs_paths[name])
    channels = normalize_channels(raw.pnn, raw.pns)
    gated = compensate(raw) if raw.spillover is not None else raw
    return raw, gated, channels


def fk_membership(gml_path: Path, fcs_path: Path, names: dict[str, str]) -> dict[str, np.ndarray]:
    strategy = fk.parse_gating_xml(str(gml_path))
    sample = fk.Sample(str(fcs_path), preprocess=False, subsample=0)
    session = fk.Session(gating_strategy=strategy, fcs_samples=[sample])
    session.analyze_samples(use_mp=False)
    return {ours: session.get_gate_membership(sample.id, fkname) for ours, fkname in names.items()}


@pytest.mark.parametrize("fixture", ["basic_31.fcs", "spill_31.fcs"])
@pytest.mark.parametrize("on_event", [True, False])
def test_gatingml_round_trip(tmp_path, fcs_paths, fixture, on_event):
    raw, gated, channels = prepared(fcs_paths, fixture)
    tree = full_tree(gated, channels, compensated=gated.compensated, on_event=on_event)
    ours = tree.membership(gated)
    assert {g.kind for g in tree.gates} == {
        "rectangle",
        "polygon",
        "ellipse",
        "quadrant",
        "boolean",
    }
    for gid, m in ours.items():  # non-vacuous: every gate selects some but not all events
        assert 0 < m.sum() < len(m), gid

    out = export_gatingml(tree, gated, channels, tmp_path / "gates.xml")
    theirs = fk_membership(out, raw.path, gate_name_map(tree))
    for gid, m in ours.items():
        assert np.array_equal(m, theirs[gid]), f"membership differs for gate {gid!r}"


def test_gate_ids_are_valid_xs_ids_and_mapped(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    tree = full_tree(gated, channels, compensated=False)
    mapping = gate_name_map(tree)
    assert set(mapping) == {g.id for g in tree.gates}
    assert all(NCNAME.match(v) for v in mapping.values())
    assert len(set(mapping.values())) == len(mapping)
    out = export_gatingml(tree, raw, channels, tmp_path / "g.xml")
    root = etree.parse(str(out)).getroot()
    ids = [el.get(f"{{{GML}}}id") for el in root.iter() if el.get(f"{{{GML}}}id")]
    assert len(ids) == len(set(ids))
    assert all(NCNAME.match(i) for i in ids)


def test_sanitized_id_collisions_are_deduplicated(fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    lin = TransformSpec("linear", ())
    mk = lambda gid: RectangleGate(  # noqa: E731
        id=gid, channels=(0,), transforms=(lin,), bounds=[(None, 5.0)]
    )
    mapping = gate_name_map(GatingTree([mk("CD4+ T"), mk("CD4- T"), mk("CD4_ T")]))
    assert len(set(mapping.values())) == 3


def test_not_gate_maps_to_flowkit_not_without_double_negation(fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    tree = full_tree(gated, channels, compensated=False)
    strategy = to_flowkit_strategy(tree, channels)
    gate = strategy.get_gate(gate_name_map(tree)["not"])
    assert gate.type == "not"
    # FlowKit's "not" already negates its reference; complement=True would cancel it out
    # (the round-trip test proves the membership is right)
    assert [r["complement"] for r in gate.gate_refs] == [False]


def test_four_quadrants_become_one_flowkit_quadrant_gate(fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    tree = full_tree(gated, channels, compensated=False)
    strategy = to_flowkit_strategy(tree, channels)
    quad_gates = [
        strategy.get_gate(gid, path)
        for gid, path in strategy.get_gate_ids()
        if _is_quadrant_gate(strategy, gid, path)
    ]
    assert len(quad_gates) == 1
    assert len(quad_gates[0].quadrants) == 4
    assert len(quad_gates[0].dimensions) == 2  # two dividers


def _is_quadrant_gate(strategy, gid, path) -> bool:
    try:
        return strategy.get_gate(gid, path).gate_type == "QuadrantGate"
    except Exception:
        return False


def test_ungroupable_quadrants_raise_export_error(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    tree = full_tree(gated, channels, compensated=False)
    quad = next(g for g in tree.gates if g.kind == "quadrant")
    dup = quad.model_copy(update={"id": "dup quadrant"})  # same quadrant label twice
    bad = GatingTree([*tree.gates, dup])
    with pytest.raises(ExportError, match="quadrant"):
        export_gatingml(bad, raw, channels, tmp_path / "x.xml")


def test_unrepresentable_asinh_parameters_raise_export_error(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    bad = TransformSpec("asinh", (("t", -1.0), ("m", 4.5), ("a", 0.0)))
    tree = GatingTree(
        [RectangleGate(id="g", channels=(4,), transforms=(bad,), bounds=[(None, 0.5)])]
    )
    with pytest.raises(ExportError, match="rectangle"):
        export_gatingml(tree, raw, channels, tmp_path / "x.xml")


def test_transformed_coordinates_preserved(tmp_path, fcs_paths):
    """Coordinates are written in transformed units, referencing the logicle transform."""
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    tree = full_tree(gated, channels, compensated=False)
    names = gate_name_map(tree)
    out = export_gatingml(tree, raw, channels, tmp_path / "g.xml")
    root = etree.parse(str(out)).getroot()
    q = lambda tag: f"{{{GML}}}{tag}"  # noqa: E731
    cd3 = next(g for g in root.iter(q("RectangleGate")) if g.get(q("id")) == names["CD3+"])
    dim = cd3.find(q("dimension"))
    ref = dim.get(q("transformation-ref"))
    assert ref is not None
    xns = GML.replace("gating", "transformations")
    holder = next(e for e in root if e.get(f"{{{xns}}}id") == ref)
    logicle = holder[0]
    assert etree.QName(logicle).localname == "logicle"
    assert float(logicle.get(f"{{{xns}}}T")) == 262144.0
    ours_min = next(g for g in tree.gates if g.id == "CD3+").bounds[0][0]
    assert float(dim.get(q("min"))) == ours_min
    assert 0.0 < ours_min < 2.0  # transformed units, not raw (raw would be up to 262144)


def test_compensation_is_part_of_the_exported_space(tmp_path, fcs_paths):
    """On spill_31 the compensated and uncompensated exports select different events."""
    raw, gated, channels = prepared(fcs_paths, "spill_31.fcs")
    comp_tree = full_tree(gated, channels, compensated=True, on_event=False)
    plain_tree = GatingTree(comp_tree.gates, compensated=False)
    names = gate_name_map(comp_tree)
    comp_out = export_gatingml(comp_tree, gated, channels, tmp_path / "c.xml")
    plain_out = export_gatingml(plain_tree, raw, channels, tmp_path / "p.xml")
    comp_fk = fk_membership(comp_out, raw.path, names)
    plain_fk = fk_membership(plain_out, raw.path, names)
    plain_ours = plain_tree.membership(raw)
    assert all(np.array_equal(plain_ours[g], plain_fk[g]) for g in names)
    assert any(not np.array_equal(comp_fk[g], plain_fk[g]) for g in names)


def test_override_compensated_sample_exports_with_the_override_matrix(tmp_path, fcs_paths):
    import pandas as pd

    raw = load_sample(fcs_paths["spill_31.fcs"])
    channels = normalize_channels(raw.pnn, raw.pns)
    names = ["FITC-A", "PE-A", "APC-A"]
    override = pd.DataFrame(np.eye(3), index=names, columns=names)
    override.loc["FITC-A", "PE-A"] = 0.3
    gated = compensate(raw, override=override)
    tree = full_tree(gated, channels, compensated=True, on_event=False)
    out = export_gatingml(tree, gated, channels, tmp_path / "o.xml")
    theirs = fk_membership(out, raw.path, gate_name_map(tree))
    for gid, m in tree.membership(gated).items():
        assert np.array_equal(m, theirs[gid]), gid


def test_compensated_tree_without_matrix_requires_explicit_spillover(tmp_path, fcs_paths):
    raw = load_sample(fcs_paths["spill_31.fcs"])
    channels = normalize_channels(raw.pnn, raw.pns)
    gated = compensate(raw, already_compensated=True)
    tree = full_tree(gated, channels, compensated=True, on_event=False)
    with pytest.raises(ExportError, match="spillover="):
        export_gatingml(tree, gated, channels, tmp_path / "n.xml")
    assert not (tmp_path / "n.xml").exists()


def test_gate_named_like_the_matrix_id_does_not_collide(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "spill_31.fcs")
    tree = full_tree(gated, channels, compensated=True, on_event=False)
    renamed = GatingTree(_rename(tree, "ellipse", "spillover"), compensated=True)
    out = export_gatingml(renamed, gated, channels, tmp_path / "s.xml")
    theirs = fk_membership(out, raw.path, gate_name_map(renamed))
    for gid, m in renamed.membership(gated).items():
        assert np.array_equal(m, theirs[gid]), gid


def _rename(tree, old, new):
    out = []
    for g in tree.gates:
        upd = {}
        if g.id == old:
            upd["id"] = new
        if g.parent == old:
            upd["parent"] = new
        if g.kind == "boolean" and old in g.operands:
            upd["operands"] = [new if o == old else o for o in g.operands]
        out.append(g.model_copy(update=upd) if upd else g)
    return out


def test_compensated_tree_on_uncompensated_sample_needs_explicit_spillover(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "spill_31.fcs")
    tree = full_tree(gated, channels, compensated=True, on_event=False)
    with pytest.raises(ExportError, match="spillover="):
        export_gatingml(tree, raw, channels, tmp_path / "a.xml")
    export_gatingml(tree, raw, channels, tmp_path / "b.xml", spillover=raw.spillover)
