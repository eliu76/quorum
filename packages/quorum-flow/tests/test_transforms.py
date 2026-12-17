"""Transforms: exact, invertible display transforms; every gate lives in transformed space."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quorum_flow.channels import normalize_channels
from quorum_flow.errors import TransformError
from quorum_flow.io.load import load_sample
from quorum_flow.transforms import (
    TransformSpec,
    apply_transform,
    default_transforms,
    estimate_logicle,
    invert_transform,
)


def _p(spec: TransformSpec) -> dict[str, float]:
    return dict(spec.params)


def test_logicle_w_zero_without_negatives() -> None:
    spec = estimate_logicle(np.array([1.0, 10.0, 1e4]), t=262144.0)
    assert spec.kind == "logicle"
    assert _p(spec) == {"t": 262144.0, "w": 0.0, "m": 4.5, "a": 0.0}


def test_logicle_w_from_fifth_percentile() -> None:
    vals = np.concatenate([-np.linspace(1, 1000, 1000), np.linspace(1, 1e5, 1000)])
    r = float(np.percentile(vals[vals < 0], 5))
    expected = (4.5 - math.log10(262144.0 / abs(r))) / 2
    assert _p(estimate_logicle(vals, t=262144.0))["w"] == pytest.approx(expected)
    assert 0 < expected < 2.25


def test_logicle_w_clamped() -> None:
    huge_neg = _p(estimate_logicle(np.array([-1e9, -1e9, 5.0]), t=262144.0))["w"]
    assert huge_neg == 4.5 / 2
    tiny_neg = _p(estimate_logicle(np.array([-1e-3, 5.0]), t=262144.0))["w"]
    assert tiny_neg == 0.0


def test_spec_is_hashable_and_frozen() -> None:
    spec = TransformSpec("linear", ())
    assert hash(spec) == hash(TransformSpec("linear", ()))
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.kind = "asinh"  # type: ignore[misc]


_SPECS = [
    TransformSpec("logicle", (("t", 262144.0), ("w", 0.5), ("m", 4.5), ("a", 0.0))),
    TransformSpec("logicle", (("t", 1e6), ("w", 2.25), ("m", 4.5), ("a", 0.0))),
    TransformSpec("asinh", (("t", 5 * math.sinh(4.5 * math.log(10))), ("m", 4.5), ("a", 0.0))),
    TransformSpec("linear", ()),
]


@pytest.mark.parametrize("spec", _SPECS)
@settings(deadline=None, max_examples=50)
@given(
    x=st.lists(
        st.floats(min_value=-1e5, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=200,
    )
)
def test_round_trip(spec: TransformSpec, x: list[float]) -> None:
    arr = np.array(x, dtype=np.float64)
    back = invert_transform(apply_transform(arr, spec), spec)
    np.testing.assert_allclose(back, arr, rtol=1e-6, atol=1e-6)


def test_apply_known_values() -> None:
    logicle = _SPECS[0]
    out = apply_transform(np.array([0.0, 262144.0]), logicle)
    assert out[1] == pytest.approx(1.0, abs=1e-6)
    assert 0 < out[0] < 0.5
    asinh = _SPECS[2]
    out = apply_transform(np.array([0.0, 5.0 * 10**4.5]), asinh)
    # cofactor 5: asinh(x/5)/(m ln10); x=0 -> 0 offset by a=0
    assert out[0] == pytest.approx(0.0, abs=1e-12)
    assert out[1] == pytest.approx(math.asinh(10**4.5) / (4.5 * math.log(10)), rel=1e-9)
    np.testing.assert_array_equal(apply_transform(np.array([1.5, -2.0]), _SPECS[3]), [1.5, -2.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("fn", [apply_transform, invert_transform])
def test_non_finite_rejected(fn, bad: float) -> None:  # type: ignore[no-untyped-def]
    for spec in _SPECS:
        with pytest.raises(TransformError):
            fn(np.array([1.0, bad]), spec)


def test_unknown_kind_and_missing_params() -> None:
    with pytest.raises(TransformError):
        apply_transform(np.array([1.0]), TransformSpec("logicle", (("t", 1.0),)))
    with pytest.raises(TransformError):
        apply_transform(np.array([1.0]), TransformSpec("bogus", ()))  # type: ignore[arg-type]


def test_estimate_logicle_rejects_bad_input() -> None:
    with pytest.raises(TransformError):
        estimate_logicle(np.array([1.0]), t=0.0)
    with pytest.raises(TransformError):
        estimate_logicle(np.array([1.0, np.nan]), t=1e5)


def test_saturated_events_finite(fixture_dir: Path) -> None:
    sample = load_sample(fixture_dir / "saturated_31.fcs")
    chans = normalize_channels(sample.pnn, sample.pns)
    specs = default_transforms(sample, chans, "conventional")
    assert specs
    top_seen = False
    for idx, spec in specs.items():
        col = sample.events[:, idx]
        out = apply_transform(col, spec)
        assert np.all(np.isfinite(out))
        if spec.kind == "logicle":
            top_seen = top_seen or bool(np.any(out > 1.0 - 1e-9))
            np.testing.assert_allclose(invert_transform(out, spec), col, rtol=1e-6, atol=1e-3)
    assert top_seen  # saturated events actually reached the top of scale


def test_default_roles_conventional(fixture_dir: Path) -> None:
    sample = load_sample(fixture_dir / "basic_31.fcs")
    chans = normalize_channels(sample.pnn, sample.pns)
    specs = default_transforms(sample, chans, "conventional")
    assert set(specs) == {c.index for c in chans}
    for c in chans:
        if c.role in ("scatter", "time"):
            assert specs[c.index].kind == "linear"
        else:
            assert specs[c.index].kind == "logicle"
            p = _p(specs[c.index])
            r = sample.metadata.get(f"p{c.index + 1}r")
            expected_t = float(r) if r else float(sample.events[:, c.index].max())
            assert p["t"] == expected_t
            assert 0.0 <= p["w"] <= 2.25 and p["m"] == 4.5 and p["a"] == 0.0
    assert any(c.role == "marker" for c in chans)


def test_spectral_uses_logicle(fixture_dir: Path) -> None:
    sample = load_sample(fixture_dir / "basic_31.fcs")
    chans = normalize_channels(sample.pnn, sample.pns)
    specs = default_transforms(sample, chans, "spectral")
    assert {s.kind for s in specs.values()} == {"linear", "logicle"}


def test_t_falls_back_to_data_max(fixture_dir: Path) -> None:
    sample = load_sample(fixture_dir / "basic_31.fcs")
    md = {k: v for k, v in sample.metadata.items() if not (k.startswith("p") and k.endswith("r"))}
    sample = dataclasses.replace(sample, metadata=md)
    chans = normalize_channels(sample.pnn, sample.pns)
    specs = default_transforms(sample, chans, "conventional")
    for c in chans:
        if specs[c.index].kind == "logicle":
            assert _p(specs[c.index])["t"] == float(sample.events[:, c.index].max())


def test_mass_uses_asinh(fixture_dir: Path) -> None:
    sample = load_sample(fixture_dir / "basic_31.fcs")
    chans = normalize_channels(sample.pnn, sample.pns)
    specs = default_transforms(sample, chans, "mass")
    kinds = {c.role: specs[c.index].kind for c in chans}
    assert kinds["marker"] == "asinh"
    assert kinds["scatter"] == "linear"
    spec = specs[next(c.index for c in chans if c.role == "marker")]
    p = _p(spec)
    assert p["t"] == pytest.approx(5 * math.sinh(4.5 * math.log(10)))
    # cofactor 5: x -> asinh(x / 5) / (m ln 10)
    out = apply_transform(np.array([100.0]), spec)
    assert out[0] == pytest.approx(math.asinh(100.0 / 5.0) / (4.5 * math.log(10)), rel=1e-9)


def test_empty_events_rejected(fixture_dir: Path) -> None:
    sample = load_sample(fixture_dir / "basic_31.fcs")
    chans = normalize_channels(sample.pnn, sample.pns)
    empty = dataclasses.replace(sample, events=sample.events[:0], metadata={})
    with pytest.raises(TransformError):
        default_transforms(empty, chans, "conventional")
