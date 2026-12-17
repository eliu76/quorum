"""Shared builders for the GatingML / FlowJo export tests."""

from __future__ import annotations

import numpy as np

from quorum_flow.channels import ChannelInfo
from quorum_flow.gates import (
    BooleanGate,
    EllipseGate,
    GatingTree,
    PolygonGate,
    QuadrantGate,
    RectangleGate,
)
from quorum_flow.io.load import LoadedSample
from quorum_flow.transforms import TransformSpec, apply_transform, default_transforms


def markers(channels: list[ChannelInfo]) -> list[int]:
    return [c.index for c in channels if c.role == "marker"]


def scatter(channels: list[ChannelInfo]) -> list[int]:
    return [c.index for c in channels if c.role == "scatter"]


class Picker:
    """Chooses coordinates from transformed data.

    ``on_event=True`` returns values that are exactly an event's transformed value (the
    hardest boundary case); otherwise the midpoint between two adjacent events.
    """

    def __init__(self, sample: LoadedSample, specs: dict[int, TransformSpec], on_event: bool):
        self.on_event = on_event
        self.cols = {i: apply_transform(sample.events[:, i], s) for i, s in specs.items()}

    def __call__(self, ch: int, p: float) -> float:
        col = np.sort(self.cols[ch])
        k = int(p * (len(col) - 1))
        if self.on_event:
            return float(col[k])
        return float((col[k] + col[k + 1]) / 2)

    def median(self, ch: int) -> float:
        return float(np.median(self.cols[ch]))

    def std(self, ch: int) -> float:
        return float(np.std(self.cols[ch]))


def simple_gates(
    sample: LoadedSample, channels: list[ChannelInfo], instrument: str = "conventional"
) -> tuple[list[RectangleGate | PolygonGate], Picker, tuple[int, int, int, int, int]]:
    """Rectangle + polygon gates (the types FlowJo can represent), a child chain."""
    specs = default_transforms(sample, channels, instrument)  # type: ignore[arg-type]
    pick = Picker(sample, specs, on_event=False)
    fsc, ssc = scatter(channels)[:2]
    a, b, c = markers(channels)[:3]
    sp = lambda i: (specs[i],)  # noqa: E731
    gates: list[RectangleGate | PolygonGate] = [
        RectangleGate(
            id="lymph/scatter",
            channels=(fsc, ssc),
            transforms=(specs[fsc], specs[ssc]),
            bounds=[(pick(fsc, 0.05), pick(fsc, 0.95)), (None, pick(ssc, 0.9))],
        ),
        RectangleGate(
            id="CD3+",
            parent="lymph/scatter",
            channels=(a,),
            transforms=sp(a),
            bounds=[(pick(a, 0.3), None)],
        ),
        PolygonGate(
            id="poly CD4 CD8",
            parent="CD3+",
            channels=(b, c),
            transforms=(specs[b], specs[c]),
            vertices=[
                (pick(b, 0.1), pick(c, 0.1)),
                (pick(b, 0.9), pick(c, 0.15)),
                (pick(b, 0.95), pick(c, 0.8)),
                (pick(b, 0.5), pick(c, 0.95)),
                (pick(b, 0.05), pick(c, 0.7)),
            ],
        ),
    ]
    return gates, pick, (fsc, ssc, a, b, c)


def full_tree(
    sample: LoadedSample,
    channels: list[ChannelInfo],
    compensated: bool,
    on_event: bool = True,
) -> GatingTree:
    """Every gate type: rectangle, polygon, ellipse, four quadrants, three booleans."""
    gates, _, (fsc, ssc, a, b, c) = simple_gates(sample, channels)
    specs = default_transforms(sample, channels, "conventional")
    pick = Picker(sample, specs, on_event=on_event)
    # rebuild the simple gates with the requested boundary style
    gates, _, _ = simple_gates(sample, channels)
    if on_event:
        gates = [g.model_copy(update=_on_event_update(g, pick, (fsc, ssc, a, b, c))) for g in gates]
    div = (pick(b, 0.5), pick(c, 0.5))
    quads = [
        QuadrantGate(
            id=f"CD4{q[0]}CD8{q[1]}",
            parent="CD3+",
            channels=(b, c),
            transforms=(specs[b], specs[c]),
            dividers=div,
            quadrant=q,
        )
        for q in ("++", "+-", "-+", "--")
    ]
    extra = [
        EllipseGate(
            id="ellipse",
            parent="lymph/scatter",
            channels=(b, c),
            transforms=(specs[b], specs[c]),
            center=(pick.median(b), pick.median(c)),
            covariance=(
                (pick.std(b) ** 2, 0.3 * pick.std(b) * pick.std(c)),
                (0.3 * pick.std(b) * pick.std(c), pick.std(c) ** 2),
            ),
            distance=1.5,
        ),
        RectangleGate(
            id="CD4+CD8- sub",
            parent="CD4+CD8-",
            channels=(a,),
            transforms=(specs[a],),
            bounds=[(None, pick(a, 0.9))],
        ),
        BooleanGate(id="and", op="and", operands=["CD3+", "ellipse"]),
        BooleanGate(id="or", parent="lymph/scatter", op="or", operands=["CD4+CD8+", "CD4+CD8-"]),
        BooleanGate(id="not", parent="lymph/scatter", op="not", operands=["CD3+"]),
    ]
    # boolean first and reversed quadrants: exporters must not depend on list order
    return GatingTree([*extra[2:], *gates, *reversed(quads), *extra[:2]], compensated=compensated)


def _on_event_update(g, pick: Picker, idx: tuple[int, int, int, int, int]) -> dict:
    fsc, ssc, a, b, c = idx
    if g.id == "lymph/scatter":
        return {"bounds": [(pick(fsc, 0.05), pick(fsc, 0.95)), (None, pick(ssc, 0.9))]}
    if g.id == "CD3+":
        return {"bounds": [(pick(a, 0.3), None)]}
    return {
        "vertices": [
            (pick(b, 0.1), pick(c, 0.1)),
            (pick(b, 0.9), pick(c, 0.15)),
            (pick(b, 0.95), pick(c, 0.8)),
            (pick(b, 0.5), pick(c, 0.95)),
            (pick(b, 0.05), pick(c, 0.7)),
        ]
    }
