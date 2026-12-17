"""Labeled FCS export: original channels plus one 0/1 label channel per gate.

The output opens in any cytometry tool. Original events are written as stored in the
input (raw: neither compensated nor transformed); the labels carry the analysis. The
input's ``$SPILLOVER`` is kept so other tools can compensate.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import flowio
import numpy as np

from quorum_flow.errors import ExportError
from quorum_flow.io.load import LoadedSample

_PREFIX = "Q_"
_INVALID = re.compile(r"[^A-Za-z0-9_]")


def _default_file_mode(status_path: str = "/proc/self/status") -> int:
    """``0o666 & ~umask``, read without touching the process-wide umask (not thread-safe).

    Falls back to ``0o644`` where the umask cannot be read (no ``/proc``).
    """
    try:
        with open(status_path, encoding="ascii") as fh:
            for line in fh:
                if line.startswith("Umask:"):
                    return 0o666 & ~int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    return 0o644


def _channel_names(gate_ids: list[str], taken: list[str]) -> list[str]:
    """Sanitized, unique ``Q_<id>`` names that also avoid the original channel names."""
    used = set(taken)
    names = []
    for gid in gate_ids:
        base = _PREFIX + _INVALID.sub("_", gid)
        name, k = base, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        names.append(name)
    return names


def export_labeled_fcs(sample: LoadedSample, membership: dict[str, np.ndarray], path: Path) -> Path:
    """Write ``sample`` plus one 0/1 channel per gate (``$PnS`` = gate id) to ``path``.

    The file is written to a temporary sibling and renamed, so a failure leaves no file.
    Raises :class:`ExportError` if a mask is malformed or float32 would alter an original
    value.
    """
    path = Path(path)
    n_events, n_orig = sample.events.shape
    gate_ids = list(membership)
    for gid, mask in membership.items():
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (n_events,):
            raise ExportError(
                f"membership for gate {gid!r} must be a boolean array of length {n_events}"
            )
    events32 = sample.events.astype(np.float32)
    if not np.array_equal(events32.astype(np.float64), sample.events, equal_nan=True):
        raise ExportError(
            "original events cannot be stored exactly as float32 (FCS float export); "
            "refusing to alter them silently"
        )

    names = _channel_names(gate_ids, sample.pnn)
    labels = (
        np.stack([membership[g] for g in gate_ids], axis=1).astype(np.float32)
        if gate_ids
        else np.empty((n_events, 0), dtype=np.float32)
    )
    flat = np.concatenate([events32, labels], axis=1).ravel().tolist()
    metadata = dict(sample.metadata)
    # The output is always float32; the exactness check above guards fidelity.
    metadata.pop("datatype", None)
    metadata.pop("byteord", None)
    for i in range(n_orig, n_orig + len(gate_ids)):
        metadata[f"p{i + 1}r"] = "2"
        metadata.pop(f"p{i + 1}g", None)

    out_dir = path.parent
    try:
        fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=".quorum-", suffix=".tmp")
    except OSError as exc:
        raise ExportError(f"cannot write to {out_dir}: {exc}") from exc
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            flowio.create_fcs(
                fh,
                flat,
                list(sample.pnn) + names,
                opt_channel_names=list(sample.pns) + gate_ids,
                metadata_dict=metadata,
            )
        if os.name != "nt":
            os.chmod(tmp, _default_file_mode())  # mkstemp creates 0o600
        os.replace(tmp, path)
    except BaseException as exc:
        tmp.unlink(missing_ok=True)
        if isinstance(exc, Exception) and not isinstance(exc, ExportError):
            raise ExportError(f"labeled FCS export to {path} failed: {exc}") from exc
        raise
    return path


def read_labels(path: Path) -> dict[str, np.ndarray]:
    """Read label channels (``$PnN`` starting ``Q_``, ``$PnR`` = 2) keyed by gate id (``$PnS``)."""
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            fd = flowio.FlowData(fh)
    except (OSError, ValueError) as exc:
        raise ExportError(f"cannot read labels from {path}: {exc}") from exc
    events = np.asarray(fd.events, dtype=np.float64).reshape(-1, fd.channel_count)
    out: dict[str, np.ndarray] = {}
    for i, (pnn, pns, pnr) in enumerate(
        zip(fd.pnn_labels, fd.pns_labels, fd.pnr_values, strict=True)
    ):
        if pnn.startswith(_PREFIX) and pns and pnr == 2:
            out[pns] = events[:, i] == 1.0
    return out
