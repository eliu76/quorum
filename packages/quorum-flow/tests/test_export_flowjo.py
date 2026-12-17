"""FlowJo workspace export: proven by re-import with FlowKit's Workspace reader."""

from __future__ import annotations

from pathlib import Path

import flowkit as fk
import numpy as np
import pytest
from export_helpers import full_tree, simple_gates
from lxml import etree

from quorum_flow.channels import normalize_channels
from quorum_flow.compensation import compensate
from quorum_flow.errors import ExportError
from quorum_flow.export.flowjo import export_flowjo
from quorum_flow.gates import GatingTree, RectangleGate
from quorum_flow.io.load import load_sample
from quorum_flow.transforms import TransformSpec


def prepared(fcs_paths, name):
    raw = load_sample(fcs_paths[name])
    channels = normalize_channels(raw.pnn, raw.pns)
    gated = compensate(raw) if raw.spillover is not None else raw
    return raw, gated, channels


def wsp_membership(wsp: Path, fcs: Path, names: dict[str, str]) -> dict[str, np.ndarray]:
    sample = fk.Sample(str(fcs), preprocess=False, subsample=0)
    ws = fk.Workspace(str(wsp), fcs_samples=[sample])
    ws.analyze_samples(sample_id=sample.id, use_mp=False)
    return {ours: ws.get_gate_membership(sample.id, n) for ours, n in names.items()}


@pytest.mark.parametrize("fixture", ["basic_31.fcs", "spill_31.fcs"])
def test_flowjo_round_trip(tmp_path, fcs_paths, fixture):
    raw, gated, channels = prepared(fcs_paths, fixture)
    gates, _, _ = simple_gates(gated, channels)
    tree = GatingTree(gates, compensated=gated.compensated)
    ours = tree.membership(gated)
    for gid, m in ours.items():
        assert 0 < m.sum() < len(m), gid
    out = export_flowjo(tree, gated, channels, tmp_path / "gates.wsp")
    theirs = wsp_membership(out, raw.path, {g.id: g.id.replace("/", "_") for g in tree.gates})
    for gid, m in ours.items():
        assert np.array_equal(m, theirs[gid]), f"membership differs for gate {gid!r}"


@pytest.mark.parametrize("kind", ["ellipse", "quadrant", "boolean"])
def test_flowjo_unsupported_gate_types_raise_export_error(tmp_path, fcs_paths, kind):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    tree = full_tree(gated, channels, compensated=False)
    only = GatingTree(
        _closure(tree, next(g.id for g in tree.gates if g.kind == kind)), compensated=False
    )
    with pytest.raises(ExportError, match=kind):
        export_flowjo(only, raw, channels, tmp_path / "x.wsp")


def _closure(tree: GatingTree, gid: str):
    by_id = {g.id: g for g in tree.gates}
    keep: dict[str, object] = {}

    def add(i: str) -> None:
        if i in keep:
            return
        g = by_id[i]
        keep[i] = g
        if g.parent:
            add(g.parent)
        for o in getattr(g, "operands", []):
            add(o)

    add(gid)
    return list(keep.values())


def test_flowjo_asinh_raises_export_error(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    asinh = TransformSpec(
        "asinh",
        (
            (
                "t",
                5 * np.sinh(4.5 * np.log(10)),
            ),
            ("m", 4.5),
            ("a", 0.0),
        ),
    )
    tree = GatingTree(
        [RectangleGate(id="g", channels=(4,), transforms=(asinh,), bounds=[(None, 0.5)])]
    )
    with pytest.raises(ExportError, match="asinh"):
        export_flowjo(tree, raw, channels, tmp_path / "x.wsp")


def test_flowjo_subsampled_sample_is_rejected(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "basic_31.fcs")
    gates, _, _ = simple_gates(gated, channels)
    small = load_sample(fcs_paths["basic_31.fcs"], max_events=1000)
    with pytest.raises(ExportError, match="subsample"):
        export_flowjo(GatingTree(gates), small, channels, tmp_path / "x.wsp")


def test_flowjo_compensated_tree_without_matrix_requires_explicit_spillover(tmp_path, fcs_paths):
    raw = load_sample(fcs_paths["spill_31.fcs"])
    channels = normalize_channels(raw.pnn, raw.pns)
    gated = compensate(raw, already_compensated=True)
    gates, _, _ = simple_gates(gated, channels)
    with pytest.raises(ExportError, match="spillover="):
        export_flowjo(GatingTree(gates, compensated=True), gated, channels, tmp_path / "n.wsp")


def test_flowjo_populations_keep_original_ids_and_matrix_sits_after_dataset(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "spill_31.fcs")
    gates, _, _ = simple_gates(gated, channels)
    tree = GatingTree(gates, compensated=True)
    out = export_flowjo(tree, gated, channels, tmp_path / "g.wsp")
    root = etree.parse(str(out)).getroot()
    assert {p.get("name") for p in root.iter("Population")} == {
        g.id.replace("/", "_") for g in tree.gates
    }
    sample_el = root.find("SampleList/Sample")
    assert etree.QName(sample_el[0]).localname == "DataSet"
    assert etree.QName(sample_el[1]).localname == "spilloverMatrix"


def test_flowjo_compensated_tree_on_uncompensated_sample_needs_spillover(tmp_path, fcs_paths):
    raw, gated, channels = prepared(fcs_paths, "spill_31.fcs")
    gates, _, _ = simple_gates(gated, channels)
    tree = GatingTree(gates, compensated=True)
    with pytest.raises(ExportError, match="spillover="):
        export_flowjo(tree, raw, channels, tmp_path / "a.wsp")
    export_flowjo(tree, raw, channels, tmp_path / "b.wsp", spillover=raw.spillover)
