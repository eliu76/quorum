"""Generate the synthetic FCS fixtures used by every flow-cytometry test.

Run ``python make_fixtures.py [out_dir]`` to regenerate. Only the files listed in
``FIXTURE_NAMES`` (plus the ``basic_31`` and ``spill_31`` truth files) are written;
nothing else in the output directory is touched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

import flowio
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
RANGE = 262144
SCATTER = ("FSC", "SSC")

FIXTURE_NAMES = [
    "basic_31.fcs",
    "spill_31.fcs",
    "saturated_31.fcs",
    "v30.fcs",
    "v20.fcs",
    "v40.fcs",
    "truncated.fcs",
    "not_fcs.fcs",
    "empty.fcs",
    "odd_names.fcs",
    "missing_keywords.fcs",
    "unicode name ü.fcs",
]


class PopSpec(NamedTuple):
    """A Gaussian population. ``means`` is keyed by $PnN; other channels are background (0)."""

    name: str
    fraction: float
    means: dict[str, float]
    sd: float


def _allocate(fractions: list[float], n: int) -> list[int]:
    """Exact integer counts summing to n (largest-remainder), so rare pops are not random."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("population fractions must sum to 1")
    raw = [f * n for f in fractions]
    counts = [round(r) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i])
    diff = n - sum(counts)
    while diff != 0:
        i = order.pop() if diff > 0 else order.pop(0)
        counts[i] += 1 if diff > 0 else -1
        diff += -1 if diff > 0 else 1
    return counts


def _write(
    path: Path, events: np.ndarray, channels: list[tuple[str, str | None]], meta: dict[str, str]
) -> None:
    pnn = [c[0] for c in channels]
    pns = [c[1] or "" for c in channels]
    with open(path, "wb") as fh:
        flowio.create_fcs(
            fh,
            events.astype(np.float32).ravel().tolist(),
            pnn,
            opt_channel_names=pns if any(pns) else None,
            metadata_dict=meta,
        )


def make_synthetic_fcs(
    path: Path,
    channels: list[tuple[str, str | None]],
    pops: list[PopSpec],
    n_events: int,
    seed: int,
    spillover: np.ndarray | None = None,
    saturate_frac: float = 0.0,
) -> dict[str, np.ndarray]:
    """Write a float32 FCS 3.1 file and ``<path>.truth.npz``; return boolean truth masks.

    ``channels`` are ``(pnn, pns)`` pairs. A channel named ``Time`` is a monotonic ramp.
    ``spillover`` (k x k, convention: observed = true @ S) applies to the last k channels
    and is written as a FCS 3.1 ``$SPILLOVER`` keyword. ``saturate_frac`` of events get
    their first non-scatter, non-time channel pushed above ``$PnR``. Counts per
    population are allocated exactly; events are shuffled with ``seed``.
    """
    rng = np.random.default_rng(seed)
    names = [c[0] for c in channels]
    counts = _allocate([p.fraction for p in pops], n_events)
    labels = np.repeat(np.arange(len(pops)), counts)
    rng.shuffle(labels)
    events = np.zeros((n_events, len(names)))
    for j, name in enumerate(names):
        if name == "Time":
            events[:, j] = np.sort(rng.uniform(0, 1000, n_events))
            continue
        for k, p in enumerate(pops):
            sel = labels == k
            events[sel, j] = rng.normal(p.means.get(name, 0.0), p.sd, int(sel.sum()))
    meta = {f"p{j + 1}r": str(RANGE) for j in range(len(names))}
    if spillover is not None:
        k = spillover.shape[0]
        # einsum (not @) keeps results independent of the BLAS build, so bytes are reproducible.
        events[:, -k:] = np.einsum("nj,jk->nk", events[:, -k:], spillover)
        vals = ",".join(repr(float(v)) for v in spillover.ravel())
        meta["spillover"] = f"{k},{','.join(names[-k:])},{vals}"
    if saturate_frac > 0:
        col = next(j for j, n in enumerate(names) if n != "Time" and not n.startswith(SCATTER))
        hit = rng.permutation(n_events)[: int(round(saturate_frac * n_events))]
        events[hit, col] = RANGE * 1.5
    path = Path(path)
    _write(path, events, channels, meta)
    truth = {p.name: labels == k for k, p in enumerate(pops)}
    np.savez(path.with_name(path.name + ".truth.npz"), **truth)
    return truth


MARKERS = ["CD3", "CD4", "CD8", "CD19", "CD14", "CD45"]
BASIC_CHANNELS: list[tuple[str, str | None]] = [
    ("FSC-A", None),
    ("SSC-A", None),
    ("FSC-H", None),
    ("Time", None),
    *[(f"{m}-A", m) for m in MARKERS],
]
HI, SD = 20000.0, 1500.0


def _means(scatter: tuple[float, float], hi: list[str]) -> dict[str, float]:
    m = {"FSC-A": scatter[0], "FSC-H": scatter[0] * 0.9, "SSC-A": scatter[1]}
    m.update({f"{x}-A": HI for x in hi})
    return m


BASIC_POPS = [
    PopSpec("T", 0.55, _means((60000, 30000), ["CD3", "CD4", "CD45"]), SD),
    PopSpec("B", 0.25, _means((60000, 25000), ["CD19", "CD45"]), SD),
    PopSpec("Mono", 0.1995, _means((120000, 70000), ["CD14", "CD45"]), SD),
    PopSpec("rare", 0.0005, _means((60000, 30000), ["CD3", "CD4", "CD8", "CD45"]), SD),
]

SPILL = np.array([[1.0, 0.12, 0.01], [0.05, 1.0, 0.08], [0.0, 0.03, 1.0]])
SPILL_CHANNELS: list[tuple[str, str | None]] = [
    ("FSC-A", None),
    ("SSC-A", None),
    ("Time", None),
    ("FITC-A", "CD3"),
    ("PE-A", "CD4"),
    ("APC-A", "CD8"),
]
SPILL_POPS = [
    PopSpec("neg", 0.5, _means((60000, 30000), []), SD),
    PopSpec("fitc", 0.3, {"FITC-A": HI, "FSC-A": 60000, "SSC-A": 30000}, SD),
    PopSpec("pe", 0.2, {"PE-A": HI, "FSC-A": 60000, "SSC-A": 30000}, SD),
]


def _rewrite_header(src: Path, dst: Path, version: bytes) -> None:
    data = bytearray(src.read_bytes())
    data[:6] = version
    dst.write_bytes(bytes(data))


def _rename_keyword(src: Path, dst: Path, old: bytes, new: bytes) -> None:
    """Same-length keyword rename so segment offsets stay valid."""
    assert len(old) == len(new)
    data = src.read_bytes()
    assert old in data
    dst.write_bytes(data.replace(old, new, 1))


def build_all(out: Path) -> None:
    """Write every fixture in FIXTURE_NAMES (and the basic truth file) into ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    small_pops = BASIC_POPS[:3]
    small = [
        (PopSpec(p.name, f, p.means, p.sd))
        for p, f in zip(small_pops, (0.55, 0.25, 0.2), strict=True)
    ]

    make_synthetic_fcs(out / "basic_31.fcs", BASIC_CHANNELS, BASIC_POPS, 100_000, seed=1)
    make_synthetic_fcs(
        out / "spill_31.fcs", SPILL_CHANNELS, SPILL_POPS, 20_000, seed=2, spillover=SPILL
    )
    make_synthetic_fcs(
        out / "saturated_31.fcs", BASIC_CHANNELS, small, 20_000, seed=3, saturate_frac=0.02
    )
    # Header-version variants share one small base file.
    base = out / "_base.fcs"
    make_synthetic_fcs(base, BASIC_CHANNELS, small, 2_000, seed=4)
    for name, ver in (("v30", b"FCS3.0"), ("v20", b"FCS2.0"), ("v40", b"FCS4.0")):
        _rewrite_header(base, out / f"{name}.fcs", ver)
    base.unlink()
    base.with_name(base.name + ".truth.npz").unlink()

    make_synthetic_fcs(out / "unicode name ü.fcs", BASIC_CHANNELS, small, 2_000, seed=5)
    for extra in ("unicode name ü.fcs.truth.npz", "saturated_31.fcs.truth.npz"):
        (out / extra).unlink()

    # Corrupt variants.
    (out / "truncated.fcs").write_bytes((out / "basic_31.fcs").read_bytes()[:100_000])
    (out / "not_fcs.fcs").write_bytes(b"this is definitely not an FCS file\n" * 20)
    _write(out / "empty.fcs", np.zeros((0, len(BASIC_CHANNELS))), BASIC_CHANNELS, {})

    # Markers only in $PnN, odd spellings, one unlabeled channel.
    odd: list[tuple[str, str | None]] = [
        ("FSC-A", None),
        ("SSC-A", None),
        ("CD4-FITC", None),
        ("CD8 PE", None),
        ("FITC-A", None),
        ("Ch6", None),
    ]
    odd_pops = [PopSpec("a", 0.5, {"CD4-FITC": HI}, SD), PopSpec("b", 0.5, {"CD8 PE": HI}, SD)]
    make_synthetic_fcs(out / "odd_names.fcs", odd, odd_pops, 2_000, seed=6)
    (out / "odd_names.fcs.truth.npz").unlink()
    _rename_keyword(out / "odd_names.fcs", out / "missing_keywords.fcs", b"$P1R", b"$P1Q")


if __name__ == "__main__":
    build_all(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR)
