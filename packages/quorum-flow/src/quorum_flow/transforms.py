"""Display transforms (logicle, asinh, linear) via FlowKit, with exact inverses.

Every gate is drawn and stored in transformed space. Logicle and asinh output is
FlowKit's normalized scale (top of scale ``t`` maps to 1.0; values above ``t`` map
slightly above 1). ``linear`` is the identity on raw values.

Parameter keys follow GatingML/FlowKit: logicle ``t, w, m, a``; asinh ``t, m, a``.
Mass-cytometry asinh with cofactor 5 is expressed as ``t = 5 * sinh(m * ln 10)``, so
that FlowKit's ``asinh(x * sinh(m ln10) / t) = asinh(x / 5)``.

Channel-role policy: ``scatter`` and ``time`` are linear; ``marker``, ``viability`` and
``unknown`` channels get the marker transform (logicle for conventional/spectral, asinh
for mass), so an unrecognised channel stays usable. Logicle ``t`` is the channel's
``$PnR`` when present and positive, else the data maximum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from flowkit import transforms as fk

from quorum_flow.channels import ChannelInfo
from quorum_flow.errors import TransformError
from quorum_flow.io.load import LoadedSample

Kind = Literal["logicle", "asinh", "linear"]
Instrument = Literal["conventional", "spectral", "mass"]

LOGICLE_M = 4.5
ASINH_COFACTOR = 5.0
_REQUIRED: dict[str, tuple[str, ...]] = {
    "logicle": ("t", "w", "m", "a"),
    "asinh": ("t", "m", "a"),
    "linear": (),
}


@dataclass(frozen=True)
class TransformSpec:
    kind: Kind
    params: tuple[tuple[str, float], ...]


def _check_finite(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise TransformError("non-finite values (NaN or inf) cannot be transformed")
    return arr


def to_flowkit_transform(spec: TransformSpec) -> fk.Transform | None:
    """FlowKit transform for ``spec`` (``None`` for linear); raises :class:`TransformError`."""
    if spec.kind not in _REQUIRED:
        raise TransformError(f"unknown transform kind {spec.kind!r}")
    p = dict(spec.params)
    missing = [k for k in _REQUIRED[spec.kind] if k not in p]
    if missing:
        raise TransformError(f"{spec.kind} transform is missing parameters {missing}")
    if spec.kind == "linear":
        return None
    if not p["t"] > 0:
        raise TransformError(f"transform top of scale t must be positive, got {p['t']}")
    try:
        if spec.kind == "logicle":
            return fk.LogicleTransform(p["t"], p["w"], p["m"], p["a"])
        return fk.AsinhTransform(p["t"], p["m"], p["a"])
    except Exception as exc:  # FlowKit raises assorted errors on invalid parameters
        raise TransformError(f"invalid {spec.kind} parameters {dict(p)}: {exc}") from exc


def apply_transform(values: np.ndarray, spec: TransformSpec) -> np.ndarray:
    """Transform raw values into the space gates are drawn in."""
    arr = _check_finite(values)
    tr = to_flowkit_transform(spec)
    if tr is None:
        return np.array(arr, dtype=np.float64)
    result: np.ndarray = np.asarray(tr.apply(arr), dtype=np.float64)
    return result


def invert_transform(values: np.ndarray, spec: TransformSpec) -> np.ndarray:
    """Map transformed values back to raw units."""
    arr = _check_finite(values)
    tr = to_flowkit_transform(spec)
    if tr is None:
        return np.array(arr, dtype=np.float64)
    result: np.ndarray = np.asarray(tr.inverse(arr), dtype=np.float64)
    return result


def estimate_logicle(values: np.ndarray, t: float) -> TransformSpec:
    """Logicle spec with m=4.5, a=0 and w from the 5th percentile of the negative values."""
    arr = _check_finite(values)
    if not t > 0:
        raise TransformError(f"logicle top of scale t must be positive, got {t}")
    neg = arr[arr < 0]
    w = 0.0
    if neg.size:
        r = abs(float(np.percentile(neg, 5)))
        w = (LOGICLE_M - math.log10(t / r)) / 2
    w = min(max(w, 0.0), LOGICLE_M / 2)
    return TransformSpec("logicle", (("t", float(t)), ("w", w), ("m", LOGICLE_M), ("a", 0.0)))


def _asinh_spec() -> TransformSpec:
    t = ASINH_COFACTOR * math.sinh(LOGICLE_M * math.log(10))
    return TransformSpec("asinh", (("t", t), ("m", LOGICLE_M), ("a", 0.0)))


def default_transforms(
    sample: LoadedSample, channels: list[ChannelInfo], instrument: Instrument
) -> dict[int, TransformSpec]:
    """Per-channel default transforms, keyed by channel index."""
    if sample.events.shape[0] == 0:
        raise TransformError("cannot choose transforms for a sample with zero events")
    linear = TransformSpec("linear", ())
    out: dict[int, TransformSpec] = {}
    for ch in channels:
        if ch.role in ("scatter", "time"):
            out[ch.index] = linear
        elif instrument == "mass":
            out[ch.index] = _asinh_spec()
        else:
            col = sample.events[:, ch.index]
            out[ch.index] = estimate_logicle(col, _top_of_scale(sample, ch.index, col))
    return out


def _top_of_scale(sample: LoadedSample, index: int, col: np.ndarray) -> float:
    raw = sample.metadata.get(f"p{index + 1}r")
    try:
        t = float(raw) if raw is not None else 0.0
    except ValueError:
        t = 0.0
    if not (math.isfinite(t) and t > 0):
        t = float(np.max(col))
    if not t > 0:
        raise TransformError(f"channel {index} has no positive top of scale for a logicle")
    return t
