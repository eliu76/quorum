"""Spillover compensation: undo ``observed = true @ S`` with ``events @ inv(S)``."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd

from quorum_flow.errors import CompensationError
from quorum_flow.io.load import LoadedSample


def _validated_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Check the matrix is square, labelled consistently, finite and invertible."""
    if matrix.shape[0] != matrix.shape[1]:
        raise CompensationError(f"spillover matrix must be square, got shape {matrix.shape}")
    if set(matrix.index) != set(matrix.columns) or len(set(matrix.columns)) != len(matrix.columns):
        raise CompensationError(
            "spillover matrix rows and columns must name the same unique channels, got "
            f"rows {list(matrix.index)} and columns {list(matrix.columns)}"
        )
    matrix = matrix.loc[list(matrix.columns), :]
    values = matrix.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise CompensationError("spillover matrix contains non-finite values")
    if np.linalg.matrix_rank(values) < values.shape[0]:
        raise CompensationError("spillover matrix is singular and cannot be inverted")
    return matrix


def compensate(
    sample: LoadedSample,
    override: pd.DataFrame | None = None,
    already_compensated: bool = False,
) -> LoadedSample:
    """Return a new sample with spillover removed and ``compensated=True``.

    The matrix is ``override`` when given, else the file's ``$SPILLOVER``. With neither, the
    sample is returned unchanged after one warning. ``already_compensated=True`` is an
    explicit statement that the events carry no spillover (for example spectral unmixing):
    the sample is only marked compensated. It is never auto-detected.

    The returned sample's ``spillover`` is the matrix actually applied (``None`` when
    none was), so exports of a compensated tree use the matrix the events were corrected with.
    """
    if sample.compensated:
        raise CompensationError(
            f"{sample.path} is already compensated; refusing to compensate it twice"
        )
    if already_compensated:
        return dataclasses.replace(sample, compensated=True, spillover=None)
    matrix = override if override is not None else sample.spillover
    if matrix is None:
        warnings.warn(
            f"{sample.path} has no spillover matrix and no override was given; "
            "events are returned uncompensated",
            UserWarning,
            stacklevel=2,
        )
        return sample
    matrix = _validated_matrix(matrix)
    names = list(matrix.columns)
    missing = [n for n in names if n not in sample.pnn]
    if missing:
        raise CompensationError(
            f"spillover matrix names channels not in the sample: {', '.join(missing)}"
        )
    idx = [sample.pnn.index(n) for n in names]
    events = sample.events.copy()
    events[:, idx] = events[:, idx] @ np.linalg.inv(matrix.to_numpy(dtype=float))
    return dataclasses.replace(sample, events=events, compensated=True, spillover=matrix)
