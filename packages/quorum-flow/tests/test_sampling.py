"""Stratified subsampling: seeded, exact-size, and rare populations survive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from quorum_flow.channels import normalize_channels
from quorum_flow.errors import InvalidArgumentError
from quorum_flow.io.load import load_sample
from quorum_flow.sampling import stratified_subsample
from quorum_flow.transforms import apply_transform, default_transforms

MARKERS = [4, 5, 6, 7, 8, 9]


@pytest.fixture(scope="module")
def basic(fixture_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Transformed events of basic_31 and the boolean mask of the rare population."""
    sample = load_sample(fixture_dir / "basic_31.fcs")
    chans = normalize_channels(sample.pnn, sample.pns)
    specs = default_transforms(sample, chans, "conventional")
    transformed = np.column_stack(
        [apply_transform(sample.events[:, i], specs[i]) for i in range(sample.events.shape[1])]
    )
    rare = np.load(fixture_dir / "basic_31.fcs.truth.npz")["rare"].astype(bool)
    assert int(rare.sum()) == 50
    return transformed, rare


def test_rare_population_survives(basic: tuple[np.ndarray, np.ndarray]) -> None:
    events, rare = basic
    idx = stratified_subsample(events, n=5000, seed=1, channels=MARKERS)
    kept = int(rare[idx].sum())
    assert kept >= min(int(rare.sum()), 20)


def test_seeded(basic: tuple[np.ndarray, np.ndarray]) -> None:
    events, _ = basic
    a = stratified_subsample(events, 5000, 7, MARKERS)
    b = stratified_subsample(events, 5000, 7, MARKERS)
    c = stratified_subsample(events, 5000, 8, MARKERS)
    assert a.tobytes() == b.tobytes()
    assert not np.array_equal(a, c)


def test_explicit_bins_tradeoff(basic: tuple[np.ndarray, np.ndarray]) -> None:
    """Trade-off: a fine grid on many channels is all singletons and loses the rare pop."""
    events, rare = basic
    fine = stratified_subsample(events, 5000, 1, MARKERS, bins=32)
    coarse = stratified_subsample(events, 5000, 1, MARKERS, bins=4)
    assert len(fine) == len(coarse) == 5000
    assert int(rare[fine].sum()) < 20
    assert int(rare[coarse].sum()) >= 20


def test_auto_bins_rule() -> None:
    events = np.random.default_rng(0).random((4000, 2))
    auto = stratified_subsample(events, 400, 5, [0, 1])  # round(2 * (400/20)**0.5) = 9
    explicit = stratified_subsample(events, 400, 5, [0, 1], bins=9)
    assert np.array_equal(auto, explicit)


def test_n_larger_than_events(basic: tuple[np.ndarray, np.ndarray]) -> None:
    events, _ = basic
    small = events[:100]
    assert np.array_equal(stratified_subsample(small, 100, 0, MARKERS), np.arange(100))
    assert np.array_equal(stratified_subsample(small, 500, 0, MARKERS), np.arange(100))


def test_size_exact(basic: tuple[np.ndarray, np.ndarray]) -> None:
    events, _ = basic
    for n in (1, 37, 5000, 99_999):
        idx = stratified_subsample(events, n, 3, MARKERS)
        assert len(idx) == n
        assert len(np.unique(idx)) == n
        assert np.all(np.diff(idx) > 0)  # sorted ascending, unique
        assert idx.min() >= 0 and idx.max() < len(events)


def test_small_n_prefers_smallest_bins() -> None:
    # bin A: 1000 events near 0; bin B: 5 events near 1; n=10, floor=20
    events = np.concatenate([np.zeros(1000), np.ones(5)])[:, None]
    idx = stratified_subsample(events, 10, 0, [0], bins=2, floor=20)
    assert len(idx) == 10
    assert set(range(1000, 1005)) <= set(idx.tolist())


def test_constant_channel_single_bin() -> None:
    events = np.full((200, 1), 3.0)
    idx = stratified_subsample(events, 50, 0, [0])
    assert len(idx) == 50


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 0},
        {"bins": 0},
        {"floor": -1},
        {"channels": []},
        {"channels": [99]},
        {"channels": [-1]},
    ],
)
def test_invalid_arguments(kwargs: dict[str, object]) -> None:
    args: dict[str, object] = {"n": 5, "seed": 0, "channels": [0], "bins": 4, "floor": 2}
    args.update(kwargs)
    with pytest.raises(InvalidArgumentError):
        stratified_subsample(np.zeros((20, 2)), **args)  # type: ignore[arg-type]


def test_events_must_be_2d() -> None:
    with pytest.raises(InvalidArgumentError):
        stratified_subsample(np.zeros(20), 5, 0, [0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_selected_channel_rejected(bad: float) -> None:
    events = np.zeros((20, 2))
    events[3, 1] = bad
    with pytest.raises(InvalidArgumentError):
        stratified_subsample(events, 5, 0, [1])
    # a non-finite value in an unselected channel is irrelevant
    assert len(stratified_subsample(events, 5, 0, [0])) == 5
