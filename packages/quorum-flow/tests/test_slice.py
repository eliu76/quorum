"""Vertical slice: one synthetic study through every Phase 1 stage, scored against truth."""

from __future__ import annotations

import json
import time
from pathlib import Path

import flowkit as fk
import numpy as np
import pytest

from quorum_flow.errors import InvalidArgumentError
from quorum_flow.export.flowjo import population_name
from quorum_flow.export.gatingml import gate_name_map
from quorum_flow.export.labeled_fcs import read_labels
from quorum_flow.gates import GatingTree
from quorum_flow.io.load import load_sample
from quorum_flow.slice import run_slice, score_membership

POPULATIONS = ("T", "B", "Mono", "rare")


def test_score_membership_f1() -> None:
    truth = {"a": np.array([1, 1, 1, 0, 0], dtype=bool), "b": np.zeros(5, dtype=bool)}
    pred = {"a": np.array([1, 1, 0, 1, 0], dtype=bool), "b": np.zeros(5, dtype=bool)}
    scores = score_membership(pred, truth)
    assert scores["a"] == pytest.approx(2 / 3)  # tp=2, fp=1, fn=1
    assert scores["b"] == 1.0  # both empty: nothing missed, nothing invented


def test_score_membership_rejects_missing_prediction() -> None:
    with pytest.raises(InvalidArgumentError, match="rare"):
        score_membership({}, {"rare": np.ones(3, dtype=bool)})


@pytest.fixture(scope="module")
def slice_run(tmp_path_factory: pytest.TempPathFactory, fixture_dir: Path) -> dict[str, object]:
    out = tmp_path_factory.mktemp("slice")
    start = time.perf_counter()
    scores = run_slice(
        fixture_dir / "basic_31.fcs",
        fixture_dir / "basic_31.gates.yaml",
        out,
        instrument="conventional",
        seed=0,
    )
    return {"scores": scores, "out": out, "seconds": time.perf_counter() - start}


def test_slice_end_to_end(slice_run: dict[str, object]) -> None:
    scores = slice_run["scores"]
    assert isinstance(scores, dict)
    assert set(POPULATIONS) <= set(scores)
    for pop in POPULATIONS:
        assert scores[pop] >= 0.98, (pop, scores[pop])
    out = slice_run["out"]
    assert isinstance(out, Path)
    for name in ("labeled.fcs", "gates.xml", "workspace.wsp", "report.json"):
        assert (out / name).stat().st_size > 0, name
    # Generous bound (spec: under a minute in CI); only run_slice is timed, not fixture setup.
    assert slice_run["seconds"] < 60


def test_report_contents(slice_run: dict[str, object], fixture_dir: Path) -> None:
    out = slice_run["out"]
    assert isinstance(out, Path)
    report = json.loads((out / "report.json").read_text("utf-8"))
    assert report["seed"] == 0
    assert report["instrument"] == "conventional"
    assert report["compensation"] == "no spillover matrix in file; not compensated"
    assert set(report["versions"]) == {"quorum_flow", "flowkit", "flowio", "numpy"}
    assert report["event_count"] == 100_000
    assert set(POPULATIONS) <= set(report["f1"])
    assert report["event_counts"]["rare"]["truth"] == 50
    assert report["event_counts"]["T"]["predicted"] > 50_000
    assert Path(report["paths"]["labeled_fcs"]).name == "labeled.fcs"
    assert report["scored"] is True


def test_labeled_export_matches_membership(slice_run: dict[str, object], fixture_dir: Path) -> None:
    out = slice_run["out"]
    assert isinstance(out, Path)
    tree = GatingTree.from_yaml((fixture_dir / "basic_31.gates.yaml").read_text("utf-8"))
    expected = tree.membership(load_sample(fixture_dir / "basic_31.fcs"))
    labels = read_labels(out / "labeled.fcs")
    for gid, mask in expected.items():
        np.testing.assert_array_equal(labels[gid], mask)


def _tree_and_membership(fixture_dir: Path) -> tuple[GatingTree, dict[str, np.ndarray]]:
    tree = GatingTree.from_yaml((fixture_dir / "basic_31.gates.yaml").read_text("utf-8"))
    return tree, tree.membership(load_sample(fixture_dir / "basic_31.fcs"))


def test_gatingml_output_reimports_with_exact_membership(
    slice_run: dict[str, object], fixture_dir: Path
) -> None:
    out = slice_run["out"]
    assert isinstance(out, Path)
    tree, expected = _tree_and_membership(fixture_dir)
    strategy = fk.parse_gating_xml(str(out / "gates.xml"))
    sample = fk.Sample(str(fixture_dir / "basic_31.fcs"), preprocess=False, subsample=0)
    session = fk.Session(gating_strategy=strategy, fcs_samples=[sample])
    session.analyze_samples(use_mp=False)
    for gid, fkname in gate_name_map(tree).items():
        theirs = session.get_gate_membership(sample.id, fkname)
        assert np.array_equal(expected[gid], theirs), gid


def test_flowjo_output_reimports_with_exact_membership(
    slice_run: dict[str, object], fixture_dir: Path
) -> None:
    out = slice_run["out"]
    assert isinstance(out, Path)
    tree, expected = _tree_and_membership(fixture_dir)
    names = gate_name_map(tree)
    sample = fk.Sample(str(fixture_dir / "basic_31.fcs"), preprocess=False, subsample=0)
    ws = fk.Workspace(str(out / "workspace.wsp"), fcs_samples=[sample])
    ws.analyze_samples(sample_id=sample.id, use_mp=False)
    for gid in names:
        theirs = ws.get_gate_membership(sample.id, population_name(gid, names))
        assert np.array_equal(expected[gid], theirs), gid


def test_report_records_exact_round_trips(slice_run: dict[str, object]) -> None:
    out = slice_run["out"]
    assert isinstance(out, Path)
    report = json.loads((out / "report.json").read_text("utf-8"))
    assert report["round_trip"] == {
        "labeled_fcs": {"exact": True, "mismatched_gates": []},
        "gatingml": {"exact": True, "mismatched_gates": []},
        "flowjo": {"exact": True, "mismatched_gates": []},
    }


def test_labeled_reread_matches_report_counts(slice_run: dict[str, object]) -> None:
    out = slice_run["out"]
    assert isinstance(out, Path)
    report = json.loads((out / "report.json").read_text("utf-8"))
    labels = read_labels(out / "labeled.fcs")
    assert set(labels) == set(report["event_counts"])
    for gid, counts in report["event_counts"].items():
        assert int(np.count_nonzero(labels[gid])) == counts["predicted"], gid


def test_gates_are_authored_not_fitted(fixture_dir: Path) -> None:
    """The YAML must document its derivation from the generator's known means (not truth)."""
    text = (fixture_dir / "basic_31.gates.yaml").read_text("utf-8")
    assert "make_fixtures.py" in text
    assert "basic_31.fcs.truth.npz was never opened" in text


def test_no_truth_file_skips_scoring(tmp_path: Path, fixture_dir: Path) -> None:
    fcs = tmp_path / "copy.fcs"
    fcs.write_bytes((fixture_dir / "basic_31.fcs").read_bytes())
    scores = run_slice(fcs, fixture_dir / "basic_31.gates.yaml", tmp_path / "o", "conventional", 0)
    assert scores == {}
    report = json.loads((tmp_path / "o" / "report.json").read_text("utf-8"))
    assert report["scored"] is False


def test_flowjo_check_uses_exporter_name_map(tmp_path: Path, fixture_dir: Path) -> None:
    """Gate ids with '/' and '+' (sanitized by the exporters) still round-trip exactly."""
    text = (fixture_dir / "basic_31.gates.yaml").read_text("utf-8")
    assert "id: cells," in text
    text = text.replace("id: cells,", "id: live/cells+,").replace(
        "parent: cells,", "parent: live/cells+,"
    )
    gates = tmp_path / "odd.gates.yaml"
    gates.write_text(text, "utf-8")
    fcs = tmp_path / "copy.fcs"
    fcs.write_bytes((fixture_dir / "basic_31.fcs").read_bytes())
    run_slice(fcs, gates, tmp_path / "o", "conventional", 0)
    report = json.loads((tmp_path / "o" / "report.json").read_text("utf-8"))
    assert "live/cells+" in report["event_counts"]
    for export, verdict in report["round_trip"].items():
        assert verdict == {"exact": True, "mismatched_gates": []}, export


def test_reimport_failure_is_recorded_and_report_still_written(
    tmp_path: Path, fixture_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quorum_flow.slice as slice_mod

    real = slice_mod.export_gatingml

    def corrupting(*args: object, **kwargs: object) -> Path:
        path = real(*args, **kwargs)  # type: ignore[arg-type]
        path.write_text("<not valid gating-ml", "utf-8")
        return path

    monkeypatch.setattr(slice_mod, "export_gatingml", corrupting)
    run_slice(
        fixture_dir / "basic_31.fcs",
        fixture_dir / "basic_31.gates.yaml",
        tmp_path,
        "conventional",
        0,
    )
    report = json.loads((tmp_path / "report.json").read_text("utf-8"))
    gml = report["round_trip"]["gatingml"]
    assert gml["exact"] is False
    assert gml["error"]
    assert ": " in gml["error"]
    assert report["round_trip"]["flowjo"]["exact"] is True
    assert report["round_trip"]["labeled_fcs"]["exact"] is True


def test_compensated_slice_round_trips_exactly(tmp_path: Path, fixture_dir: Path) -> None:
    scores = run_slice(
        fixture_dir / "spill_31.fcs",
        fixture_dir / "spill_31.gates.yaml",
        tmp_path,
        "conventional",
        0,
    )
    for pop in ("neg", "fitc", "pe"):
        assert scores[pop] >= 0.98, (pop, scores[pop])
    report = json.loads((tmp_path / "report.json").read_text("utf-8"))
    assert report["compensation"] == "compensated with the file's spillover matrix"
    for export, verdict in report["round_trip"].items():
        assert verdict == {"exact": True, "mismatched_gates": []}, export
