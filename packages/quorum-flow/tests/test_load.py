from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import pytest

from quorum_flow.errors import (
    EmptySampleError,
    FCSReadError,
    MissingKeywordError,
    NotFCSError,
    QuorumFlowError,
    TruncatedFCSError,
    UnsupportedFCSVersionError,
)
from quorum_flow.io.load import LoadedSample, load_sample


@pytest.mark.parametrize(
    ("name", "version"), [("basic_31.fcs", "3.1"), ("v30.fcs", "3.0"), ("v20.fcs", "2.0")]
)
def test_loads_31_30_20(fixture_dir: Path, name: str, version: str) -> None:
    s = load_sample(fixture_dir / name)
    assert isinstance(s, LoadedSample)
    assert s.fcs_version == version
    assert s.events.dtype == np.float64
    assert s.events.shape[1] == len(s.pnn) == len(s.pns)
    assert s.compensated is False
    assert s.pns[0] is None and s.pns[4] == "CD3"


def test_not_fcs_raises(fixture_dir: Path) -> None:
    with pytest.raises(NotFCSError) as ei:
        load_sample(fixture_dir / "not_fcs.fcs")
    assert ei.value.path == fixture_dir / "not_fcs.fcs"
    assert ei.value.reason


def test_truncated_raises(fixture_dir: Path) -> None:
    with pytest.raises(TruncatedFCSError) as ei:
        load_sample(fixture_dir / "truncated.fcs")
    assert ei.value.__cause__ is not None


def test_unsupported_version_raises(fixture_dir: Path) -> None:
    with pytest.raises(UnsupportedFCSVersionError, match="4.0"):
        load_sample(fixture_dir / "v40.fcs")


def test_empty_raises(fixture_dir: Path) -> None:
    with pytest.raises(EmptySampleError):
        load_sample(fixture_dir / "empty.fcs")


def test_missing_keyword_raises(fixture_dir: Path) -> None:
    with pytest.raises(MissingKeywordError) as ei:
        load_sample(fixture_dir / "missing_keywords.fcs")
    assert "p1r" in ei.value.keyword
    assert isinstance(ei.value.__cause__, KeyError)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FCSReadError):
        load_sample(tmp_path / "nope.fcs")


def test_errors_share_base() -> None:
    for exc in (NotFCSError, TruncatedFCSError, UnsupportedFCSVersionError, EmptySampleError):
        assert issubclass(exc, FCSReadError)
    assert issubclass(FCSReadError, QuorumFlowError)


def test_unicode_path_loads(fcs_paths: dict[str, Path]) -> None:
    p = fcs_paths["unicode name ü.fcs"]
    assert " " in p.name and "ü" in p.name
    s = load_sample(p)
    assert s.events.shape[0] > 0
    assert s.path == p


def test_spillover_parsed(fixture_dir: Path) -> None:
    s = load_sample(fixture_dir / "spill_31.fcs")
    assert s.spillover is not None
    names = ["FITC-A", "PE-A", "APC-A"]
    assert list(s.spillover.index) == names
    assert list(s.spillover.columns) == names
    assert s.spillover.loc["FITC-A", "PE-A"] == pytest.approx(0.12)
    assert s.spillover.loc["PE-A", "FITC-A"] == pytest.approx(0.05)
    assert load_sample(fixture_dir / "basic_31.fcs").spillover is None


def test_max_events_seeded(fixture_dir: Path) -> None:
    p = fixture_dir / "basic_31.fcs"
    a = load_sample(p, max_events=500, seed=3)
    b = load_sample(p, max_events=500, seed=3)
    c = load_sample(p, max_events=500, seed=4)
    full = load_sample(p)
    assert a.events.shape[0] == 500
    np.testing.assert_array_equal(a.events, b.events)
    assert not np.array_equal(a.events, c.events)
    assert full.events.shape[0] > 500
    assert load_sample(p, max_events=10**9).events.shape == full.events.shape


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("not_fcs.fcs", NotFCSError),
        ("truncated.fcs", TruncatedFCSError),
        ("missing_keywords.fcs", MissingKeywordError),
    ],
)
def test_no_resource_warning_on_corrupt(fixture_dir: Path, name: str, error: type) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        with pytest.raises(error):
            load_sample(fixture_dir / name)
        gc.collect()
