"""Real-data check: matching, report content and robustness, all on synthetic files."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from make_fixtures import BASIC_CHANNELS, BASIC_POPS, RANGE, _write, make_synthetic_fcs

import quorum_flow.real_check as rc
from quorum_flow.errors import InvalidArgumentError
from quorum_flow.io.load import LoadedSample, load_sample
from quorum_flow.real_check import (
    labels_from_population_files,
    main,
    match_populations,
    run_real_check,
)

N = 2000
META = {f"p{j + 1}r": str(RANGE) for j in range(len(BASIC_CHANNELS))}


def _parent(path: Path, seed: int = 1) -> LoadedSample:
    make_synthetic_fcs(path, BASIC_CHANNELS, BASIC_POPS, N, seed)
    return load_sample(path)


def _subset(path: Path, parent: LoadedSample, rows: np.ndarray) -> LoadedSample:
    """Write an exact row subset (taken from the float32 read-back) as its own FCS file."""
    _write(path, parent.events[rows], BASIC_CHANNELS, META)
    return load_sample(path)


def test_labels_recovered_exactly(tmp_path: Path) -> None:
    parent = _parent(tmp_path / "parent.fcs")
    rows = {"T": np.arange(0, N, 3), "B": np.arange(1, N, 7)}
    pops = {k: _subset(tmp_path / f"{k}.fcs", parent, v) for k, v in rows.items()}
    labels = labels_from_population_files(parent, pops)
    for name, idx in rows.items():
        expected = np.zeros(N, dtype=bool)
        expected[idx] = True
        assert labels[name].dtype == np.bool_
        assert np.array_equal(labels[name], expected)


def test_unmatched_rows_reported(tmp_path: Path) -> None:
    parent = _parent(tmp_path / "parent.fcs")
    idx = np.arange(0, N, 4)
    sub = _subset(tmp_path / "T.fcs", parent, idx)
    altered = sub.events.copy()
    altered[:3, 4] += 12345.0
    _write(tmp_path / "T.fcs", altered, BASIC_CHANNELS, META)
    pop = load_sample(tmp_path / "T.fcs")
    matches = match_populations(parent, {"T": pop})
    assert matches["T"].n_events == len(idx)
    assert matches["T"].n_unmatched == 3
    assert matches["T"].n_matched == len(idx) - 3
    labels = labels_from_population_files(parent, {"T": pop})
    assert int(labels["T"].sum()) == len(idx) - 3


def test_duplicate_rows_handled(tmp_path: Path) -> None:
    base = _parent(tmp_path / "base.fcs")
    ev = base.events.copy()
    ev[11] = ev[10]
    ev[12] = ev[10]
    _write(tmp_path / "parent.fcs", ev, BASIC_CHANNELS, META)
    parent = load_sample(tmp_path / "parent.fcs")
    pop = _subset(tmp_path / "T.fcs", parent, np.array([10, 500]))
    labels = labels_from_population_files(parent, {"T": pop})
    assert np.flatnonzero(labels["T"]).tolist() == [10, 11, 12, 500]


def test_float32_promotion_does_not_break_equality(tmp_path: Path) -> None:
    parent = _parent(tmp_path / "parent.fcs")
    pop = _subset(tmp_path / "T.fcs", parent, np.arange(0, N, 2))
    assert parent.events.dtype == np.float64
    assert match_populations(parent, {"T": pop})["T"].n_unmatched == 0


def test_no_shared_channels_raises(tmp_path: Path) -> None:
    parent = _parent(tmp_path / "parent.fcs")
    other = [("X1", None), ("X2", None)]
    _write(tmp_path / "o.fcs", np.ones((5, 2)), other, {"p1r": "10", "p2r": "10"})
    with pytest.raises(InvalidArgumentError):
        match_populations(parent, {"o": load_sample(tmp_path / "o.fcs")})


def _donor(root: Path, donor: str, *, with_parent: bool, seed: int) -> None:
    d = root / donor
    d.mkdir(parents=True)
    parent = _parent(d / "ungated.fcs", seed)
    if not with_parent:
        (d / "ungated.fcs").unlink()
    _subset(d / "T cells.fcs", parent, np.arange(0, N, 2))
    _subset(d / "rare.fcs", parent, np.array([5]))
    _subset(d / "B.fcs", parent, np.arange(1, N, 5))


def test_run_real_check_report(tmp_path: Path) -> None:
    data = tmp_path / "zen odo"
    _donor(data, "donor1", with_parent=True, seed=1)
    _donor(data, "donor2", with_parent=False, seed=2)
    (data / "misc.fcs").write_bytes(b"not an fcs file")
    (data / "donor3_bad.fcs").write_bytes(b"not an fcs file")
    out = tmp_path / "out"
    report = run_real_check(data, out)
    text = report.read_text(encoding="utf-8")
    assert report == out / "real_check.md"
    assert str(tmp_path) not in text
    assert "donor1" in text and "donor2" in text
    assert "round trip ok" in text.lower()
    assert "misc.fcs" in text  # unassigned
    assert "NotFCSError" in text  # bad file recorded, run continued
    assert "rare" in text and "< 0.1%" in text
    assert "largest population file" in text  # donor2 had no ungated parent
    assert "ungated.fcs" in text  # donor1 reference
    assert (out / "donor1_labeled.fcs").exists()


def test_all_zero_channel_without_range_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # FlowIO always writes $PnR, so drop it at load time to mimic a real file without one.
    data = tmp_path / "data"
    d = data / "donor1"
    d.mkdir(parents=True)
    ev = load_sample(make_and_path(tmp_path / "seed.fcs")).events.copy()
    ev[:, 6] = 0.0
    _write(d / "ungated.fcs", ev, BASIC_CHANNELS, META)
    parent = load_sample(d / "ungated.fcs")
    _subset(d / "T.fcs", parent, np.arange(0, N, 2))
    real = rc.load_sample

    def no_range(path: Path, *a: object, **k: object) -> LoadedSample:
        s = real(path)
        meta = {k2: v for k2, v in s.metadata.items() if k2 != "p7r"}
        return dataclasses.replace(s, metadata=meta)

    monkeypatch.setattr(rc, "load_sample", no_range)
    text = run_real_check(data, tmp_path / "out").read_text(encoding="utf-8")
    assert "TransformError" in text
    assert BASIC_CHANNELS[6][0] in text
    assert "round trip ok" in text.lower()  # export still ran


def make_and_path(p: Path) -> Path:
    make_synthetic_fcs(p, BASIC_CHANNELS, BASIC_POPS, N, 3)
    return p


def test_export_error_is_recorded_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    _donor(data, "donor1", with_parent=True, seed=1)
    real = rc.load_sample

    def doubled(path: Path, *a: object, **k: object) -> LoadedSample:
        s = real(path)
        return dataclasses.replace(s, events=s.events + 1e-9)

    monkeypatch.setattr(rc, "load_sample", doubled)
    text = run_real_check(data, tmp_path / "out").read_text(encoding="utf-8")
    assert "ExportError" in text


def test_main(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _donor(data, "donor1", with_parent=True, seed=1)
    assert main([str(data), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "real_check.md").exists()
    assert main([str(tmp_path / "missing")]) == 3


# ---------------------------------------------------------------- fix round 1


def _bad_donor(root: Path, donor: str) -> None:
    """A donor whose population files share no rows with the reference (rescaled)."""
    d = root / donor
    d.mkdir(parents=True)
    parent = _parent(d / "ungated.fcs", 5)
    _write(d / "T.fcs", parent.events[::2] * 1.5 + 0.25, BASIC_CHANNELS, META)


def test_total_matching_failure_is_a_warning_and_exit_2(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _bad_donor(data, "donor1")
    out = tmp_path / "out"
    assert main([str(data), "--out", str(out)]) == 2
    text = (out / "real_check.md").read_text(encoding="utf-8")
    assert "matching warnings: 1" in text
    assert "data-layer problems: 0" in text
    assert "not verbatim subsets" in text


def test_data_layer_problem_exit_1(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _donor(data, "donor1", with_parent=True, seed=1)
    (data / "donor1" / "bad.fcs").write_bytes(b"nope")
    assert main([str(data), "--out", str(tmp_path / "o")]) == 1


def test_clean_run_has_zero_counts(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _donor(data, "donor1", with_parent=True, seed=1)
    text = run_real_check(data, tmp_path / "o").read_text(encoding="utf-8")
    assert "data-layer problems: 0" in text and "matching warnings: 0" in text


def test_reordered_reduced_channels_matched_and_reported(tmp_path: Path) -> None:
    parent = _parent(tmp_path / "parent.fcs")
    order = [9, 4, 0, 1]  # reordered subset of channels
    chans = [BASIC_CHANNELS[i] for i in order]
    idx = np.arange(0, N, 3)
    _write(tmp_path / "T.fcs", parent.events[idx][:, order], chans, {"p1r": "1"})
    pop = load_sample(tmp_path / "T.fcs")
    m = match_populations(parent, {"T": pop})["T"]
    assert m.n_unmatched == 0 and int(m.mask.sum()) >= len(idx)
    assert (m.n_channels_used, m.n_channels_parent) == (4, len(BASIC_CHANNELS))
    assert set(np.flatnonzero(m.mask)) >= set(idx.tolist())


def test_reduced_channels_warned_in_report(tmp_path: Path) -> None:
    data = tmp_path / "data"
    d = data / "donor1"
    d.mkdir(parents=True)
    parent = _parent(d / "ungated.fcs")
    order = [0, 1, 2, 3, 4]
    _write(d / "T.fcs", parent.events[::2][:, order], [BASIC_CHANNELS[i] for i in order], {})
    text = run_real_check(data, tmp_path / "o").read_text(encoding="utf-8")
    assert "matched on 5 of 10 channels" in text
    assert "matching warnings: 1" in text


def test_float64_datatype_path(tmp_path: Path) -> None:
    parent = _parent(tmp_path / "parent.fcs")
    pop = _subset(tmp_path / "T.fcs", parent, np.arange(0, N, 2))

    def as_double(s: LoadedSample) -> LoadedSample:
        meta = {**s.metadata, "datatype": "D"}
        return dataclasses.replace(s, events=s.events + 1e-9, metadata=meta)

    m = match_populations(as_double(parent), {"T": as_double(pop)})["T"]
    assert m.n_unmatched == 0 and int(m.mask.sum()) == N // 2
    # mixed float/double compares as float64: the 1e-9 offset makes rows differ
    mixed = match_populations(as_double(parent), {"T": pop})["T"]
    assert mixed.n_unmatched == N // 2


def test_unexpected_exception_per_donor_still_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    _donor(data, "donor1", with_parent=True, seed=1)
    _donor(data, "donor2", with_parent=True, seed=2)
    real = rc.normalize_channels

    def boom(pnn: list[str], pns: list[str | None]) -> list:  # type: ignore[type-arg]
        if len(pnn) and (data / "donor1").exists() and boom.n == 0:
            boom.n += 1
            raise MemoryError(f"out of memory near {data}")
        return real(pnn, pns)

    boom.n = 0  # type: ignore[attr-defined]
    monkeypatch.setattr(rc, "normalize_channels", boom)
    text = run_real_check(data, tmp_path / "out").read_text(encoding="utf-8")
    assert "MemoryError" in text and str(tmp_path) not in text
    assert "## donor2" in text and "data-layer problems: 1" in text


def test_rare_note_names_sibling_reference(tmp_path: Path) -> None:
    data = tmp_path / "data"
    d = data / "donor1"
    d.mkdir(parents=True)
    parent = _parent(tmp_path / "seed.fcs", 1)
    _subset(d / "big.fcs", parent, np.arange(N))
    _subset(d / "rare.fcs", parent, np.array([5]))
    text = run_real_check(data, tmp_path / "o").read_text(encoding="utf-8")
    assert "rare (< 0.1% of reference; reference is the largest sibling file, not a parent)" in text


def test_zero_donors_is_a_data_problem_exit_1(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "o"
    assert main([str(empty), "--out", str(out)]) == 1
    text = (out / "real_check.md").read_text(encoding="utf-8")
    assert "donors found: 0" in text
    assert "--donor-regex" in text
    assert "data-layer problems: 1" in text


def test_no_file_matches_donor_regex_exit_1(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _parent(data / "sample_A.fcs", 1)
    out = tmp_path / "o"
    assert main([str(data), "--out", str(out)]) == 1
    text = (out / "real_check.md").read_text(encoding="utf-8")
    assert "sample_A.fcs" in text and "--donor-regex" in text


def test_argparse_usage_errors_exit_3(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 3
    assert main([str(tmp_path), "--bogus"]) == 3
    assert "usage" in capsys.readouterr().err.lower()
