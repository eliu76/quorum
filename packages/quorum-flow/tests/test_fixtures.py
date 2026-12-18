from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import flowkit as fk
import numpy as np
import pytest
from flowio.exceptions import FCSParsingError
from make_fixtures import FIXTURE_NAMES, PopSpec, build_all, make_synthetic_fcs

VALID = [
    "basic_31.fcs",
    "spill_31.fcs",
    "saturated_31.fcs",
    "v30.fcs",
    "v20.fcs",
    "odd_names.fcs",
    "unicode name ü.fcs",
]


def load(path: Path) -> fk.Sample:
    return fk.Sample(path, preprocess=False, subsample=0)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("fixtures")
    build_all(out)
    return out


def test_fixture_truth_fractions(built: Path) -> None:
    truth = np.load(built / "basic_31.fcs.truth.npz")
    n = 100_000
    expected = {"T": 0.55, "B": 0.25, "Mono": 0.1995, "rare": 0.0005}
    assert set(truth.files) == set(expected)
    for name, frac in expected.items():
        mask = truth[name]
        assert mask.dtype == bool and mask.shape == (n,)
        assert abs(mask.mean() - frac) < 0.01
    assert truth["rare"].sum() == 50
    assert sum(int(truth[k].sum()) for k in expected) == n  # populations partition events


def test_generator_matches_checked_in(built: Path, fixture_dir: Path) -> None:
    for name in FIXTURE_NAMES:
        assert (built / name).read_bytes() == (fixture_dir / name).read_bytes(), name
    assert (built / "basic_31.fcs.truth.npz").exists()


def test_checked_in_sizes(fixture_dir: Path) -> None:
    assert (fixture_dir / "basic_31.fcs").stat().st_size < 5_000_000
    for name in FIXTURE_NAMES:
        if name != "basic_31.fcs":
            assert (fixture_dir / name).stat().st_size < 1_000_000, name


@pytest.mark.parametrize("name", VALID)
def test_valid_fixtures_load(fixture_dir: Path, name: str) -> None:
    sample = load(fixture_dir / name)
    assert sample.event_count > 0


def test_basic_layout(fixture_dir: Path) -> None:
    s = load(fixture_dir / "basic_31.fcs")
    assert s.event_count == 100_000
    assert s.version == "3.1"
    assert s.pnn_labels[:4] == ["FSC-A", "SSC-A", "FSC-H", "Time"]
    assert len(s.pnn_labels) == 10


@pytest.mark.parametrize(
    ("name", "exc"),
    [
        ("truncated.fcs", FCSParsingError),
        ("not_fcs.fcs", ValueError),
        ("missing_keywords.fcs", KeyError),
    ],
)
def test_corrupt_fixtures_fail(fixture_dir: Path, name: str, exc: type[Exception]) -> None:
    # The Task 7 loader maps these raw exceptions to named errors.
    with pytest.raises(exc):
        load(fixture_dir / name)


def test_gitattributes_marks_fixtures_non_text(fixture_dir: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git unavailable")
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        cwd=fixture_dir,
        check=False,
    )
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        pytest.skip("not inside a git work tree")
    for name in ("not_fcs.fcs", "basic_31.fcs.truth.npz"):
        out = subprocess.run(
            ["git", "check-attr", "text", "--", str(fixture_dir / name)],
            capture_output=True,
            text=True,
            cwd=fixture_dir,
            check=True,
        ).stdout
        assert out.strip().endswith(": text: unset"), out


def test_empty_loads_with_zero_events(fixture_dir: Path) -> None:
    assert load(fixture_dir / "empty.fcs").event_count == 0


def test_versions(fixture_dir: Path) -> None:
    assert load(fixture_dir / "v30.fcs").version == "3.0"
    assert load(fixture_dir / "v20.fcs").version == "2.0"
    assert (fixture_dir / "v40.fcs").read_bytes()[:6] == b"FCS4.0"


def test_spillover_keyword_parses(fixture_dir: Path) -> None:
    s = load(fixture_dir / "spill_31.fcs")
    raw = s.get_metadata()["spillover"]
    parts = raw.split(",")
    n = int(parts[0])
    assert n == 3 and len(parts) == 1 + n + n * n
    assert set(parts[1 : 1 + n]) <= set(s.pnn_labels)


def test_saturated_exceeds_range(fixture_dir: Path) -> None:
    s = load(fixture_dir / "saturated_31.fcs")
    ev = s.get_events(source="raw")
    rng = float(s.get_metadata()["p5r"])
    assert (ev[:, 4] > rng).mean() > 0.01


def test_odd_names(fixture_dir: Path) -> None:
    s = load(fixture_dir / "odd_names.fcs")
    assert {"CD4-FITC", "CD8 PE", "FITC-A"} <= set(s.pnn_labels)
    assert all(not x for x in s.pns_labels)  # markers only in $PnN
    assert "Ch6" in s.pnn_labels


def test_missing_keywords_fixture_lacks_required_range(fixture_dir: Path) -> None:
    # $P1R is renamed by a same-length byte edit; FlowIO surfaces a raw KeyError that
    # the Task 7 loader must map to a named error.
    with pytest.raises(KeyError):
        load(fixture_dir / "missing_keywords.fcs")
    assert load(fixture_dir / "odd_names.fcs").get_metadata()["p1r"]


def test_unicode_name_loads(fixture_dir: Path) -> None:
    assert load(fixture_dir / "unicode name ü.fcs").event_count > 0


def test_exact_allocation_and_determinism(tmp_path: Path) -> None:
    ch: list[tuple[str, str | None]] = [("A-A", "A"), ("B-A", "B")]
    pops = [
        PopSpec("x", 0.5, {"A-A": 1000.0}, 50.0),
        PopSpec("y", 0.5, {"B-A": 1000.0}, 50.0),
    ]
    t1 = make_synthetic_fcs(tmp_path / "a.fcs", ch, pops, 1001, seed=3)
    t2 = make_synthetic_fcs(tmp_path / "b.fcs", ch, pops, 1001, seed=3)
    assert t1["x"].sum() + t1["y"].sum() == 1001
    assert (tmp_path / "a.fcs").read_bytes() == (tmp_path / "b.fcs").read_bytes()
    assert np.array_equal(t1["x"], t2["x"])
