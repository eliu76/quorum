"""Compensation: remove spillover with events @ inv(S) on the matrix's channel subset."""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from make_fixtures import HI, SPILL_POPS

from quorum_flow.compensation import compensate
from quorum_flow.errors import CompensationError
from quorum_flow.io.load import LoadedSample, load_sample

FLUORS = ["FITC-A", "PE-A", "APC-A"]


@pytest.fixture(scope="module")
def spill(fixture_dir: Path) -> LoadedSample:
    return load_sample(fixture_dir / "spill_31.fcs")


def _truth(fixture_dir: Path) -> dict[str, np.ndarray]:
    with np.load(fixture_dir / "spill_31.fcs.truth.npz") as z:
        return {k: z[k] for k in z.files}


def test_spillover_removed(spill: LoadedSample, fixture_dir: Path) -> None:
    out = compensate(spill)
    assert out.compensated is True
    cols = [spill.pnn.index(c) for c in FLUORS]
    for pop in SPILL_POPS:
        mask = _truth(fixture_dir)[pop.name]
        expected = np.array([pop.means.get(c, 0.0) for c in FLUORS])
        got = out.events[mask][:, cols].mean(axis=0)
        raw = spill.events[mask][:, cols].mean(axis=0)
        # Within 2% of the full-scale (population mean HI) synthetic means.
        assert np.all(np.abs(got - expected) <= 0.02 * HI), (pop.name, got, expected)
        if pop.name != "neg":
            # The uncompensated data is genuinely off, so the test is not vacuous.
            assert np.any(np.abs(raw - expected) > 0.02 * HI)
    # Channels outside the matrix are untouched, input is not mutated.
    other = [i for i in range(len(spill.pnn)) if i not in cols]
    assert np.array_equal(out.events[:, other], spill.events[:, other])
    assert not spill.compensated


def test_override_used(spill: LoadedSample) -> None:
    ident = pd.DataFrame(np.eye(3), index=FLUORS, columns=FLUORS)
    out = compensate(spill, override=ident)
    assert out.compensated is True
    assert np.allclose(out.events, spill.events)
    # Override wins over the file matrix (preflight F20): a different matrix gives other values.
    half = ident.copy()
    half.loc["FITC-A", "PE-A"] = 0.5
    other = compensate(spill, override=half)
    assert not np.allclose(other.events, compensate(spill).events)


def test_override_works_without_file_matrix(fixture_dir: Path) -> None:
    basic = load_sample(fixture_dir / "basic_31.fcs")
    names = ["CD3-A", "CD4-A"]
    mat = pd.DataFrame([[1.0, 0.1], [0.0, 1.0]], index=names, columns=names)
    out = compensate(basic, override=mat)
    assert out.compensated
    assert not np.allclose(out.events, basic.events)


def test_missing_matrix_warns_and_passes_through(fixture_dir: Path) -> None:
    basic = load_sample(fixture_dir / "basic_31.fcs")
    with pytest.warns(UserWarning, match="spillover") as rec:
        out = compensate(basic)
    assert len(rec) == 1
    assert out is basic
    assert out.compensated is False


def test_matrix_names_missing_channel_raises(spill: LoadedSample) -> None:
    bad = pd.DataFrame(np.eye(2), index=["FITC-A", "BV421-A"], columns=["FITC-A", "BV421-A"])
    with pytest.raises(CompensationError, match="BV421-A"):
        compensate(spill, override=bad)


def test_invalid_matrix_raises(spill: LoadedSample) -> None:
    singular = pd.DataFrame(np.ones((2, 2)), index=FLUORS[:2], columns=FLUORS[:2])
    with pytest.raises(CompensationError, match="singular"):
        compensate(spill, override=singular)
    nonsquare = pd.DataFrame(np.ones((2, 3)), index=FLUORS[:2], columns=FLUORS)
    with pytest.raises(CompensationError, match="square"):
        compensate(spill, override=nonsquare)
    mismatched = pd.DataFrame(np.eye(2), index=FLUORS[:2], columns=FLUORS[1:])
    with pytest.raises(CompensationError, match="rows and columns"):
        compensate(spill, override=mismatched)


def test_already_compensated_noop(spill: LoadedSample) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = compensate(spill, already_compensated=True)
    assert out.compensated is True
    assert np.array_equal(out.events, spill.events)
    # An explicit flag, never auto-detected: the plain call still compensates.
    assert not np.array_equal(compensate(spill).events, spill.events)


def test_not_reapplied(spill: LoadedSample) -> None:
    once = compensate(spill)
    with pytest.raises(CompensationError, match="already compensated"):
        compensate(once)
    with pytest.raises(CompensationError, match="already compensated"):
        compensate(dataclasses.replace(spill, compensated=True), already_compensated=True)


def test_returned_spillover_is_the_matrix_applied(spill: LoadedSample) -> None:
    half = pd.DataFrame(np.eye(3), index=FLUORS, columns=FLUORS)
    half.loc["FITC-A", "PE-A"] = 0.5
    out = compensate(spill, override=half)
    assert out.spillover is not None
    assert np.array_equal(out.spillover.to_numpy(), half.to_numpy())
    assert list(out.spillover.columns) == FLUORS
    # With no override the file matrix is the one applied.
    from_file = compensate(spill)
    assert spill.spillover is not None
    assert np.array_equal(from_file.spillover.to_numpy(), spill.spillover.to_numpy())
    # Declared already compensated: no matrix was applied, so none is reported.
    assert compensate(spill, already_compensated=True).spillover is None
