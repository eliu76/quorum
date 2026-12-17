"""Labeled FCS export: original channels plus one 0/1 label channel per gate."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import flowio
import numpy as np
import pytest

from quorum_flow.errors import ExportError, QuorumFlowError
from quorum_flow.export.labeled_fcs import (
    _default_file_mode,
    export_labeled_fcs,
    read_labels,
)
from quorum_flow.gates import GatingTree, RectangleGate
from quorum_flow.io.load import LoadedSample, load_sample
from quorum_flow.transforms import TransformSpec

LIN = TransformSpec("linear", ())


@pytest.fixture(scope="module")
def basic(fcs_paths) -> LoadedSample:
    return load_sample(fcs_paths["basic_31.fcs"])


@pytest.fixture(scope="module")
def membership(basic) -> dict[str, np.ndarray]:
    tree = GatingTree(
        [
            RectangleGate(
                id="bright", parent=None, channels=(0,), transforms=(LIN,), bounds=[(None, 60000)]
            ),
            RectangleGate(
                id="CD4+ T/naive",
                parent="bright",
                channels=(5,),
                transforms=(LIN,),
                bounds=[(None, 10000)],
            ),
        ]
    )
    m = tree.membership(basic)
    assert 0 < m["bright"].sum() < len(basic.events)  # non-trivial labels
    return m


def _read_all(path: Path) -> tuple[np.ndarray, flowio.FlowData]:
    fd = flowio.FlowData(str(path))
    return np.asarray(fd.events, dtype=np.float64).reshape(-1, fd.channel_count), fd


def test_round_trip_exact(tmp_path, basic, membership):
    out = export_labeled_fcs(basic, membership, tmp_path / "out.fcs")
    labels = read_labels(out)
    assert set(labels) == set(membership)
    for gid, mask in membership.items():
        assert labels[gid].dtype == bool
        assert np.array_equal(labels[gid], mask)


def test_original_channels_unchanged(tmp_path, basic, membership):
    out = export_labeled_fcs(basic, membership, tmp_path / "out.fcs")
    events, fd = _read_all(out)
    n = basic.events.shape[1]
    assert fd.channel_count == n + len(membership)
    # Fixture events are float32 on disk, held as float64 in memory: "unchanged" means
    # equal after the float32 round trip (the only precision FCS float export has).
    expected = basic.events.astype(np.float32).astype(np.float64)
    assert np.array_equal(events[:, :n], expected)
    assert np.array_equal(events[:, :n], basic.events)  # fixture is float32-exact
    assert list(fd.pnn_labels[:n]) == basic.pnn


def test_label_channel_attributes(tmp_path, basic, membership):
    out = export_labeled_fcs(basic, membership, tmp_path / "out.fcs")
    _, fd = _read_all(out)
    n = basic.events.shape[1]
    assert list(fd.pnr_values[n:]) == [2] * len(membership)
    assert list(fd.pns_labels[n:]) == list(membership)
    assert all(name.startswith("Q_") for name in fd.pnn_labels[n:])


def test_gate_id_sanitized(tmp_path, basic, membership):
    out = export_labeled_fcs(basic, membership, tmp_path / "out.fcs")
    _, fd = _read_all(out)
    n = basic.events.shape[1]
    names = list(fd.pnn_labels[n:])
    assert names == ["Q_bright", "Q_CD4__T_naive"]
    assert list(fd.pns_labels[n:])[1] == "CD4+ T/naive"
    assert np.array_equal(read_labels(out)["CD4+ T/naive"], membership["CD4+ T/naive"])


def test_sanitized_name_collisions_are_disambiguated(tmp_path, basic):
    m = np.zeros(len(basic.events), dtype=bool)
    m[::3] = True
    mem = {"CD4+ T": m, "CD4- T": ~m, "Q_CD4__T": m}
    out = export_labeled_fcs(basic, mem, tmp_path / "out.fcs")
    _, fd = _read_all(out)
    names = list(fd.pnn_labels[basic.events.shape[1] :])
    assert len(set(names)) == 3
    labels = read_labels(out)
    assert set(labels) == set(mem)
    for gid in mem:
        assert np.array_equal(labels[gid], mem[gid])


def test_unicode_output_path(tmp_path, basic, membership):
    d = tmp_path / "résumé dir ü 日本"
    d.mkdir()
    out = export_labeled_fcs(basic, membership, d / "sämple ñ.fcs")
    assert out.exists()
    assert np.array_equal(read_labels(out)["bright"], membership["bright"])


def test_no_partial_file_on_failure(tmp_path, basic):
    bad = {"g": np.ones(len(basic.events) - 1, dtype=bool)}
    target = tmp_path / "out.fcs"
    with pytest.raises(ExportError):
        export_labeled_fcs(basic, bad, target)
    assert list(tmp_path.iterdir()) == []


def test_float32_lossy_original_raises(tmp_path, basic, membership):
    events = basic.events.copy()
    events[0, 0] = 16777217.0  # not representable in float32
    lossy = dataclasses.replace(basic, events=events)
    with pytest.raises(ExportError, match="float32"):
        export_labeled_fcs(lossy, membership, tmp_path / "out.fcs")
    assert list(tmp_path.iterdir()) == []


def test_non_boolean_membership_raises(tmp_path, basic):
    with pytest.raises(ExportError):
        export_labeled_fcs(
            basic, {"g": np.zeros(len(basic.events), dtype=np.int64)}, tmp_path / "o.fcs"
        )


def test_read_labels_ignores_files_without_labels(tmp_path, fcs_paths):
    assert read_labels(fcs_paths["basic_31.fcs"]) == {}


def test_export_error_is_named():
    assert issubclass(ExportError, QuorumFlowError)


def _spillover_text(fd: flowio.FlowData) -> str | None:
    return next((v for k, v in fd.text.items() if k.lower().lstrip("$") == "spillover"), None)


def test_spillover_kept_verbatim(tmp_path, fcs_paths):
    sample = load_sample(fcs_paths["spill_31.fcs"])
    expected = sample.metadata["spillover"]
    mask = np.zeros(len(sample.events), dtype=bool)
    mask[::2] = True
    out = export_labeled_fcs(sample, {"g": mask}, tmp_path / "out.fcs")
    _, fd = _read_all(out)
    assert _spillover_text(fd) == expected


def test_non_float_input_datatype_exports(tmp_path, basic, membership):
    integer = dataclasses.replace(basic, metadata={**basic.metadata, "datatype": "I"})
    out = export_labeled_fcs(integer, membership, tmp_path / "out.fcs")
    events, fd = _read_all(out)
    n = basic.events.shape[1]
    assert fd.text["datatype"].upper() == "F"
    assert np.array_equal(events[:, :n], basic.events)
    assert np.array_equal(read_labels(out)["bright"], membership["bright"])


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions only")
def test_output_permissions_follow_umask(tmp_path, basic, membership):
    old = os.umask(0o022)
    try:
        out = export_labeled_fcs(basic, membership, tmp_path / "out.fcs")
    finally:
        os.umask(old)
    assert out.stat().st_mode & 0o777 == 0o644


def test_default_file_mode_reads_status_and_falls_back(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tx\nUmask:\t0077\n")
    assert _default_file_mode(str(status)) == 0o600
    assert _default_file_mode(str(tmp_path / "missing")) == 0o644
    status.write_text("Name:\tx\n")
    assert _default_file_mode(str(status)) == 0o644
    status.write_text("Umask:\tzz\n")
    assert _default_file_mode(str(status)) == 0o644
