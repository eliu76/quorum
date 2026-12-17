"""Stratified subsampling: a seeded downsample for gate fitting that keeps rare populations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from quorum_flow.errors import InvalidArgumentError


def _bin_ids(column: np.ndarray, bins: int) -> np.ndarray:
    """Integer bin ids on ``[min, max]`` with ``np.histogramdd`` edge semantics."""
    lo, hi = float(column.min()), float(column.max())
    if not hi > lo:
        return np.zeros(len(column), dtype=np.int64)
    edges = np.linspace(lo, hi, bins + 1)
    ids = np.searchsorted(edges, column, side="right") - 1
    return np.minimum(ids, bins - 1).astype(np.int64)  # the maximum falls in the last bin


def stratified_subsample(
    events: np.ndarray,
    n: int,
    seed: int,
    channels: Sequence[int],
    bins: int | None = None,
    floor: int = 20,
) -> np.ndarray:
    """Choose exactly ``n`` event indices, over-representing rare regions of marker space.

    ``events`` must be a 2-D array, already in transformed space; the selected channels
    must be finite. Events are binned on the given ``channels`` (``bins`` equal-width bins
    per channel over its [min, max]; a constant channel is one bin). With ``bins=None``
    the count is chosen from the dimensionality d so the grid is not mostly singletons:
    ``clamp(round(2 * (n / max(floor, 1)) ** (1 / d)), 2, 32)``. A fine explicit grid on
    many channels (e.g. ``bins=32`` on 6 channels) makes nearly every bin a singleton and
    can lose rare populations.

    The factor of 2 was tuned on one synthetic fixture (basic_31, d=6, n=5000): bins 4-6
    keep the rare population, 3 and >=7 do not. It is unvalidated on real data and should
    be revisited at the Task 17 real-data check; if that check fails, the alternative is an
    occupancy-targeted search for the bin count.

    Per-bin quota is ``min(floor, bin_size)``. Bins are served smallest first (ties broken
    at random) until ``n`` is exhausted, so ``floor`` is a
    best-effort guarantee that yields to the requested size: when the quotas sum to more
    than ``n``, the largest bins get less than ``floor`` (or nothing). When they sum to
    less, the remainder is drawn uniformly at random from the unselected events. The
    result is always exactly ``n`` sorted, unique indices (all indices when
    ``n >= len(events)``). Deterministic for a given seed via ``np.random.default_rng``.
    """
    if n < 1:
        raise InvalidArgumentError(f"n must be >= 1, got {n}")
    if bins is not None and bins < 1:
        raise InvalidArgumentError(f"bins must be >= 1, got {bins}")
    if floor < 0:
        raise InvalidArgumentError(f"floor must be >= 0, got {floor}")
    if len(channels) == 0:
        raise InvalidArgumentError("channels must not be empty")
    if events.ndim != 2:
        raise InvalidArgumentError(f"events must be 2-D, got {events.ndim}-D")
    n_cols = events.shape[1]
    for c in channels:
        if not 0 <= c < n_cols:
            raise InvalidArgumentError(f"channel index {c} out of range for {n_cols} columns")
    if not np.isfinite(events[:, list(channels)]).all():
        raise InvalidArgumentError("selected channels contain non-finite values (NaN or inf)")
    total = events.shape[0]
    if bins is None:
        auto = round(2 * (n / max(floor, 1)) ** (1 / len(channels)))
        bins = min(max(auto, 2), 32)
    if n >= total:
        return np.arange(total, dtype=np.int64)

    ids = np.column_stack([_bin_ids(events[:, c], bins) for c in channels])
    _, inverse, sizes = np.unique(ids, axis=0, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).reshape(-1)  # bin index order == sorted bin-key order

    rng = np.random.default_rng(seed)
    keys = rng.random((total,))

    # Quotas: smallest bins first until n is exhausted.
    quota = np.minimum(sizes, floor)
    tie = rng.random((len(sizes),))
    by_size = np.lexsort((tie, sizes))
    cum = np.cumsum(quota[by_size])
    prior = cum - quota[by_size]
    granted = np.clip(n - prior, 0, quota[by_size])
    quota = np.empty_like(quota)
    quota[by_size] = granted

    # Within each bin keep the events with the lowest random keys.
    order = np.lexsort((keys, inverse))
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    rank = np.arange(total) - starts[inverse[order]]
    chosen = np.zeros(total, dtype=bool)
    chosen[order[rank < quota[inverse[order]]]] = True

    # Fill the remainder uniformly at random.
    missing = n - int(chosen.sum())
    if missing > 0:
        rest = np.flatnonzero(~chosen)
        extra = rest[np.argsort(keys[rest], kind="stable")[:missing]]
        chosen[extra] = True
    return np.flatnonzero(chosen)
