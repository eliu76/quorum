"""Load an FCS file into a plain, immutable :class:`LoadedSample`."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path

import flowkit as fk
import numpy as np
import pandas as pd
from flowio.exceptions import FCSParsingError

from quorum_flow.errors import (
    EmptySampleError,
    FCSReadError,
    InvalidArgumentError,
    MissingKeywordError,
    NotFCSError,
    TruncatedFCSError,
    UnsupportedFCSVersionError,
)

_SUPPORTED_VERSIONS = (b"FCS2.0", b"FCS3.0", b"FCS3.1")


@dataclass(frozen=True)
class LoadedSample:
    """Raw events (float64, n_events x n_channels) plus channel names and metadata."""

    path: Path
    events: np.ndarray
    pnn: list[str]
    pns: list[str | None]
    metadata: dict[str, str]
    fcs_version: str
    spillover: pd.DataFrame | None
    compensated: bool = False


def _read_bytes(path: Path) -> bytes:
    """Read the whole file so no handle outlives this call, even if parsing fails."""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError as exc:
        raise FCSReadError(path, f"cannot read file: {exc}") from exc


def _check_header(path: Path, data: bytes) -> None:
    head = data[:6]
    if head in _SUPPORTED_VERSIONS:
        return
    if head.startswith(b"FCS"):
        raise UnsupportedFCSVersionError(
            path, f"unsupported FCS version {head[3:].decode('ascii', 'replace')!r}"
        )
    raise NotFCSError(path, "file does not start with an FCS header")


def _parse_spillover(raw: str | None) -> pd.DataFrame | None:
    """Parse ``$SPILLOVER`` (``n,name1..nameN,v11,v12,...`` row-major) or return None."""
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    n = int(parts[0])
    names = parts[1 : 1 + n]
    values = np.array([float(v) for v in parts[1 + n :]], dtype=np.float64)
    return pd.DataFrame(values.reshape(n, n), index=names, columns=names)


def load_sample(path: str | Path, max_events: int | None = None, seed: int = 0) -> LoadedSample:
    """Load an FCS 2.0/3.0/3.1 file; raise a named :class:`FCSReadError` if malformed.

    ``max_events`` keeps a seeded random subset (original event order preserved).
    """
    if max_events is not None and max_events < 1:
        raise InvalidArgumentError(f"max_events must be >= 1, got {max_events}")
    path = Path(path)
    data = _read_bytes(path)
    _check_header(path, data)
    try:
        sample = fk.Sample(io.BytesIO(data), preprocess=False, subsample=0)
    except (FCSParsingError, EOFError) as exc:
        raise TruncatedFCSError(path, str(exc)) from exc
    except KeyError as exc:
        key = str(exc.args[0]) if exc.args else "?"
        raise MissingKeywordError(path, f"${key.upper()}") from exc
    except (ValueError, OSError, IndexError, struct.error) as exc:
        raise FCSReadError(path, f"cannot parse FCS file: {exc}") from exc

    if sample.event_count == 0:
        raise EmptySampleError(path, "file contains zero events")

    events = np.asarray(sample.get_events(source="raw"), dtype=np.float64)
    if max_events is not None and max_events < events.shape[0]:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(events.shape[0], size=max_events, replace=False))
        events = events[keep]

    metadata = dict(sample.get_metadata())
    try:
        spillover = _parse_spillover(metadata.get("spillover") or metadata.get("spill"))
    except ValueError as exc:
        raise FCSReadError(path, f"malformed $SPILLOVER keyword: {exc}") from exc

    return LoadedSample(
        path=path,
        events=events,
        pnn=list(sample.pnn_labels),
        pns=[s or None for s in sample.pns_labels],
        metadata=metadata,
        fcs_version=str(sample.version),
        spillover=spillover,
    )
