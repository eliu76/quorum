"""Gate model, gating-tree membership and YAML round trip."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from flowutils.gating import points_in_ellipsoid
from hypothesis import given, settings
from hypothesis import strategies as st

from quorum_flow.compensation import compensate
from quorum_flow.errors import GateTreeError, QuorumFlowError
from quorum_flow.gates import (
    BooleanGate,
    EllipseGate,
    GatingTree,
    PolygonGate,
    QuadrantGate,
    RectangleGate,
)
from quorum_flow.io.load import LoadedSample, load_sample
from quorum_flow.transforms import TransformSpec, apply_transform

LIN = TransformSpec("linear", ())
LOGICLE = TransformSpec("logicle", (("t", 262144.0), ("w", 0.5), ("m", 4.5), ("a", 0.0)))
SETTINGS = settings(deadline=None, max_examples=50)


@pytest.fixture(scope="session")
def basic(fcs_paths) -> LoadedSample:
    return load_sample(fcs_paths["basic_31.fcs"])


@pytest.fixture(scope="session")
def truth(fixture_dir):
    return dict(np.load(fixture_dir / "basic_31.fcs.truth.npz"))


@pytest.fixture(scope="session")
def small(basic) -> LoadedSample:
    return dataclasses.replace(basic, events=basic.events[:5000])


def test_errors_subclass_base():
    assert issubclass(GateTreeError, QuorumFlowError)


@SETTINGS
@given(
    a=st.tuples(st.floats(-1e5, 3e5), st.floats(0, 2e5)),
    b=st.tuples(st.floats(-1e5, 3e5), st.floats(0, 2e5)),
)
def test_child_within_parent(small, a, b):
    parent = RectangleGate(
        id="p",
        parent=None,
        channels=(0,),
        transforms=(LIN,),
        bounds=[(a[0], a[0] + a[1])],
    )
    child = RectangleGate(
        id="c",
        parent="p",
        channels=(1,),
        transforms=(LIN,),
        bounds=[(b[0], b[0] + b[1])],
    )
    m = GatingTree([parent, child]).membership(small)
    assert not np.any(m["c"] & ~m["p"])
    assert m["p"].dtype == bool and m["p"].shape == (5000,)


def test_rectangle_half_open_and_unbounded(small):
    x = small.events[:, 0]
    v = float(x[0])
    g = RectangleGate(id="r", parent=None, channels=(0,), transforms=(LIN,), bounds=[(v, None)])
    h = RectangleGate(id="h", parent=None, channels=(0,), transforms=(LIN,), bounds=[(None, v)])
    m = GatingTree([g, h]).membership(small)
    assert m["r"][0] and not m["h"][0]
    assert np.array_equal(m["r"], x >= v)
    assert np.array_equal(m["h"], x < v)


def test_polygon_matches_truth(basic, truth):
    # T population: FSC-A ~60000, SSC-A ~30000, sd 1500. Square around +-6 sd.
    cx, cy, h = 60000.0, 30000.0, 9000.0
    poly = PolygonGate(
        id="t",
        parent=None,
        channels=(0, 1),
        transforms=(LIN, LIN),
        vertices=[(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)],
    )
    m = GatingTree([poly]).membership(basic)["t"]
    recovered = (m & truth["T"]).sum() / truth["T"].sum()
    assert recovered >= 0.99


def test_polygon_in_transformed_space(basic, truth):
    ch = basic.pnn.index("CD3-A")
    t = apply_transform(np.array([20000.0]), LOGICLE)[0]
    g = RectangleGate(
        id="cd3",
        parent=None,
        channels=(ch,),
        transforms=(LOGICLE,),
        bounds=[(float(t) - 0.1, None)],
    )
    m = GatingTree([g]).membership(basic)["cd3"]
    assert (m & truth["T"]).sum() / truth["T"].sum() >= 0.99


def test_ellipse_mahalanobis(small):
    cov = ((4e6, 1e6), (1e6, 9e6))
    e = EllipseGate(
        id="e",
        parent=None,
        channels=(0, 1),
        transforms=(LIN, LIN),
        center=(60000.0, 30000.0),
        covariance=cov,
        distance=2.0,
    )
    m = GatingTree([e]).membership(small)["e"]
    xy = small.events[:, :2]
    d = xy - np.array([60000.0, 30000.0])
    d2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(np.array(cov)), d)
    assert np.array_equal(m, d2 <= 4.0)
    # same semantics as flowutils (FlowKit) with distance_square = distance ** 2
    ref = points_in_ellipsoid(np.array(cov), np.array([60000.0, 30000.0]), 4.0, xy)
    assert np.array_equal(m, ref)
    assert 0 < m.sum() < len(m)


def test_ellipse_rejects_bad_parameters():
    with pytest.raises(ValueError):
        EllipseGate(
            id="e",
            parent=None,
            channels=(0, 1),
            transforms=(LIN, LIN),
            center=(0.0, 0.0),
            covariance=((1.0, 2.0), (2.0, 1.0)),
            distance=1.0,
        )


def test_quadrant_partition(small):
    div = (float(np.median(small.events[:, 0])), float(np.median(small.events[:, 1])))
    # tie rule: "+" means >= divider
    div = (float(small.events[0, 0]), float(small.events[0, 1]))  # forces exact ties
    gates = [
        RectangleGate(id="p", parent=None, channels=(2,), transforms=(LIN,), bounds=[(0.0, None)]),
        *[
            QuadrantGate(
                id=q,
                parent="p",
                channels=(0, 1),
                transforms=(LIN, LIN),
                dividers=div,
                quadrant=q,
            )
            for q in ("++", "+-", "-+", "--")
        ],
    ]
    m = GatingTree(gates).membership(small)
    total = sum(m[q].astype(int) for q in ("++", "+-", "-+", "--"))
    assert np.array_equal(total, m["p"].astype(int))
    assert m["++"][0]


def test_boolean_not_and_or(small):
    a = RectangleGate(id="a", parent=None, channels=(0,), transforms=(LIN,), bounds=[(6e4, None)])
    b = RectangleGate(id="b", parent=None, channels=(1,), transforms=(LIN,), bounds=[(3e4, None)])
    n = BooleanGate(id="n", parent=None, op="not", operands=["a"])
    both = BooleanGate(id="both", parent=None, op="and", operands=["a", "b"])
    either = BooleanGate(id="either", parent=None, op="or", operands=["a", "b"])
    m = GatingTree([a, b, n, both, either]).membership(small)
    assert np.array_equal(m["n"], ~m["a"])
    assert np.array_equal(m["both"], m["a"] & m["b"])
    assert np.array_equal(m["either"], m["a"] | m["b"])


def test_boolean_respects_parent(small):
    p = RectangleGate(id="p", parent=None, channels=(0,), transforms=(LIN,), bounds=[(6e4, None)])
    a = RectangleGate(id="a", parent=None, channels=(1,), transforms=(LIN,), bounds=[(3e4, None)])
    n = BooleanGate(id="n", parent="p", op="not", operands=["a"])
    m = GatingTree([p, a, n]).membership(small)
    assert np.array_equal(m["n"], m["p"] & ~m["a"])


def test_order_independent(small):
    p = RectangleGate(id="p", parent=None, channels=(0,), transforms=(LIN,), bounds=[(6e4, None)])
    c = RectangleGate(id="c", parent="p", channels=(1,), transforms=(LIN,), bounds=[(3e4, None)])
    m1 = GatingTree([p, c]).membership(small)
    m2 = GatingTree([c, p]).membership(small)
    assert np.array_equal(m1["c"], m2["c"])


def _rect(id_, parent=None):
    return RectangleGate(
        id=id_, parent=parent, channels=(0,), transforms=(LIN,), bounds=[(0.0, 1.0)]
    )


def test_tree_rejects_cycle_and_unknown_parent():
    with pytest.raises(GateTreeError, match="unknown parent"):
        GatingTree([_rect("a", "zzz")])
    with pytest.raises(GateTreeError, match="cycle"):
        GatingTree([_rect("a", "b"), _rect("b", "a")])
    with pytest.raises(GateTreeError, match="cycle"):
        GatingTree([_rect("a", "a")])
    with pytest.raises(GateTreeError, match="duplicate"):
        GatingTree([_rect("a"), _rect("a")])
    with pytest.raises(GateTreeError, match="operand"):
        GatingTree([_rect("a"), BooleanGate(id="n", parent=None, op="not", operands=["x"])])
    with pytest.raises(GateTreeError, match="cycle"):
        GatingTree(
            [
                BooleanGate(id="n", parent=None, op="not", operands=["m"]),
                BooleanGate(id="m", parent=None, op="not", operands=["n"]),
            ]
        )


def test_boolean_arity():
    with pytest.raises(ValueError):
        BooleanGate(id="n", parent=None, op="not", operands=["a", "b"])
    with pytest.raises(ValueError):
        BooleanGate(id="n", parent=None, op="and", operands=["a"])


def test_channel_out_of_range_and_arity(small):
    bad = RectangleGate(id="r", parent=None, channels=(99,), transforms=(LIN,), bounds=[(0.0, 1.0)])
    with pytest.raises(GateTreeError, match="channel"):
        GatingTree([bad]).membership(small)
    with pytest.raises(ValueError):
        RectangleGate(id="r", parent=None, channels=(0, 1), transforms=(LIN,), bounds=[(0.0, 1.0)])


def test_compensation_state_recorded_and_checked(fcs_paths):
    raw = load_sample(fcs_paths["spill_31.fcs"])
    comp = compensate(raw)
    g = _rect("r")
    assert GatingTree([g]).compensated is False
    tree = GatingTree([g], compensated=True)
    assert tree.compensated is True
    tree.membership(comp)
    with pytest.raises(GateTreeError, match="compensat"):
        tree.membership(raw)
    with pytest.raises(GateTreeError, match="compensat"):
        GatingTree([g]).membership(comp)


def test_yaml_round_trip(small):
    gates = [
        RectangleGate(
            id="r", parent=None, channels=(0,), transforms=(LOGICLE,), bounds=[(None, 0.7)]
        ),
        PolygonGate(
            id="p",
            parent="r",
            channels=(0, 1),
            transforms=(LIN, LIN),
            vertices=[(0.0, 0.0), (9e4, 0.0), (9e4, 9e4)],
        ),
        EllipseGate(
            id="e",
            parent=None,
            channels=(0, 1),
            transforms=(LIN, LIN),
            center=(6e4, 3e4),
            covariance=((4e6, 1e6), (1e6, 9e6)),
            distance=2.0,
        ),
        QuadrantGate(
            id="q",
            parent=None,
            channels=(0, 1),
            transforms=(LIN, LIN),
            dividers=(6e4, 3e4),
            quadrant="+-",
        ),
        BooleanGate(id="b", parent=None, op="and", operands=["p", "e"]),
    ]
    tree = GatingTree(gates, compensated=True)
    text = tree.to_yaml()
    back = GatingTree.from_yaml(text)
    assert back.gates == tree.gates
    assert back.compensated is True
    assert back.to_yaml() == text
    m1, m2 = tree.membership(dataclasses.replace(small, compensated=True)), None
    m2 = back.membership(dataclasses.replace(small, compensated=True))
    assert all(np.array_equal(m1[k], m2[k]) for k in m1)


def test_from_yaml_errors():
    with pytest.raises(GateTreeError):
        GatingTree.from_yaml("gates: [{kind: nonsense, id: x}]")
    with pytest.raises(GateTreeError):
        GatingTree.from_yaml("[1, 2")
