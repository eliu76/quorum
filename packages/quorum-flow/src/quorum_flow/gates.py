"""Typed gates drawn in transformed space and a gating tree that computes membership.

Every gate stores the channels it is drawn on and the transform of each channel;
coordinates live in that transformed space. Membership is evaluated on the
compensated-or-not state the tree declares (``GatingTree.compensated``), so a gate set
is never silently applied to events in a different compensation space.

Boundary semantics match FlowKit/GatingML so exports round-trip with exact membership:
rectangles are half-open ``[min, max)``; ellipses include the boundary
(squared Mahalanobis distance ``<= distance**2``); polygons use FlowKit's own
``flowutils.gating.points_in_polygon``; for quadrant gates ``+`` means ``>=`` the divider
and ``-`` means ``<``, so the four quadrants of a parent partition it exactly.

A parent restricts a gate: every mask is AND-ed with its parent's mask. A boolean gate
combines the masks of its operands (any gates in the tree, each already restricted by
its own parent) and is then restricted by its own parent. Evaluation order follows the
parent and operand dependencies, so gates may be listed in any order.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
import yaml
from flowutils.gating import points_in_ellipsoid, points_in_polygon
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from quorum_flow.errors import GateTreeError
from quorum_flow.io.load import LoadedSample
from quorum_flow.transforms import TransformSpec, apply_transform


class _GateBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    parent: str | None = None
    channels: tuple[int, ...] = ()
    transforms: tuple[TransformSpec, ...] = ()

    def _expected_dims(self) -> int | None:
        return None

    @model_validator(mode="after")
    def _check_dims(self) -> _GateBase:
        if len(self.transforms) != len(self.channels):
            raise ValueError(
                f"gate {self.id!r}: {len(self.channels)} channels but "
                f"{len(self.transforms)} transforms"
            )
        want = self._expected_dims()
        if want is not None and len(self.channels) != want:
            raise ValueError(f"gate {self.id!r}: needs {want} channels, got {len(self.channels)}")
        return self

    def mask(self, data: np.ndarray) -> np.ndarray:
        """Boolean mask over the rows of ``data`` (events x len(channels), transformed)."""
        raise NotImplementedError


class RectangleGate(_GateBase):
    """Axis-aligned box; ``None`` leaves a side open. Half-open: ``min <= x < max``."""

    kind: Literal["rectangle"] = "rectangle"
    bounds: list[tuple[float | None, float | None]]

    def _expected_dims(self) -> int:
        return len(self.bounds)

    @model_validator(mode="after")
    def _check_bounds(self) -> RectangleGate:
        if not self.bounds:
            raise ValueError("rectangle gate needs at least one dimension")
        for lo, hi in self.bounds:
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"gate {self.id!r}: lower bound {lo} exceeds upper bound {hi}")
        return self

    def mask(self, data: np.ndarray) -> np.ndarray:
        out = np.ones(data.shape[0], dtype=bool)
        for j, (lo, hi) in enumerate(self.bounds):
            if lo is not None:
                out &= data[:, j] >= lo
            if hi is not None:
                out &= data[:, j] < hi
        return out


class PolygonGate(_GateBase):
    kind: Literal["polygon"] = "polygon"
    vertices: list[tuple[float, float]]

    def _expected_dims(self) -> int:
        return 2

    @model_validator(mode="after")
    def _check_vertices(self) -> PolygonGate:
        if len(self.vertices) < 3:
            raise ValueError(f"polygon gate {self.id!r} needs at least 3 vertices")
        return self

    def mask(self, data: np.ndarray) -> np.ndarray:
        result: np.ndarray = points_in_polygon(np.array(self.vertices, dtype=np.float64), data)
        return np.asarray(result, dtype=bool)


class EllipseGate(_GateBase):
    """Points within Mahalanobis ``distance`` of ``center`` (boundary included)."""

    kind: Literal["ellipse"] = "ellipse"
    center: tuple[float, float]
    covariance: tuple[tuple[float, float], tuple[float, float]]
    distance: float

    def _expected_dims(self) -> int:
        return 2

    @model_validator(mode="after")
    def _check_ellipse(self) -> EllipseGate:
        cov = np.array(self.covariance, dtype=np.float64)
        if not np.allclose(cov, cov.T) or not np.all(np.linalg.eigvalsh(cov) > 0):
            raise ValueError(f"ellipse gate {self.id!r}: covariance must be positive definite")
        if not self.distance > 0:
            raise ValueError(f"ellipse gate {self.id!r}: distance must be positive")
        return self

    def mask(self, data: np.ndarray) -> np.ndarray:
        result: np.ndarray = points_in_ellipsoid(
            np.array(self.covariance, dtype=np.float64),
            np.array(self.center, dtype=np.float64),
            self.distance**2,
            data,
        )
        return np.asarray(result, dtype=bool)


class QuadrantGate(_GateBase):
    """One quadrant of a divider pair; ``+`` is ``>=`` the divider, ``-`` is ``<``."""

    kind: Literal["quadrant"] = "quadrant"
    dividers: tuple[float, float]
    quadrant: Literal["++", "+-", "-+", "--"]

    def _expected_dims(self) -> int:
        return 2

    def mask(self, data: np.ndarray) -> np.ndarray:
        out = np.ones(data.shape[0], dtype=bool)
        for j in range(2):
            pos = data[:, j] >= self.dividers[j]
            out &= pos if self.quadrant[j] == "+" else ~pos
        return out


class BooleanGate(_GateBase):
    kind: Literal["boolean"] = "boolean"
    op: Literal["and", "or", "not"]
    operands: list[str]

    def _expected_dims(self) -> int:
        return 0

    @model_validator(mode="after")
    def _check_operands(self) -> BooleanGate:
        if self.op == "not" and len(self.operands) != 1:
            raise ValueError(f"boolean 'not' gate {self.id!r} needs exactly 1 operand")
        if self.op != "not" and len(self.operands) < 2:
            raise ValueError(f"boolean {self.op!r} gate {self.id!r} needs at least 2 operands")
        return self


Gate = Annotated[
    RectangleGate | PolygonGate | EllipseGate | QuadrantGate | BooleanGate,
    Field(discriminator="kind"),
]
_GATE_ADAPTER: TypeAdapter[Any] = TypeAdapter(Gate)


class GatingTree:
    """Validated set of gates; ``compensated`` is the compensation state they are drawn in."""

    def __init__(self, gates: list[Any], compensated: bool = False) -> None:
        self.gates: list[Any] = list(gates)
        self.compensated = compensated
        self._order = self._validate()

    def _validate(self) -> list[Any]:
        by_id: dict[str, Any] = {}
        for g in self.gates:
            if g.id in by_id:
                raise GateTreeError(f"duplicate gate id {g.id!r}")
            by_id[g.id] = g
        deps: dict[str, list[str]] = {}
        for g in self.gates:
            d: list[str] = []
            if g.parent is not None:
                if g.parent not in by_id:
                    raise GateTreeError(f"gate {g.id!r} has unknown parent {g.parent!r}")
                d.append(g.parent)
            if isinstance(g, BooleanGate):
                for o in g.operands:
                    if o not in by_id:
                        raise GateTreeError(
                            f"boolean gate {g.id!r} references missing operand {o!r}"
                        )
                d.extend(g.operands)
            deps[g.id] = d
        order: list[Any] = []
        state: dict[str, int] = {}  # 1 = visiting, 2 = done

        def visit(gid: str, trail: list[str]) -> None:
            if state.get(gid) == 2:
                return
            if state.get(gid) == 1:
                raise GateTreeError("gate cycle: " + " -> ".join([*trail, gid]))
            state[gid] = 1
            for dep in deps[gid]:
                visit(dep, [*trail, gid])
            state[gid] = 2
            order.append(by_id[gid])

        for g in self.gates:
            visit(g.id, [])
        return order

    def membership(self, sample: LoadedSample) -> dict[str, np.ndarray]:
        """Per-gate boolean masks over the sample's events (each also within its parent)."""
        if sample.compensated != self.compensated:
            raise GateTreeError(
                f"gating tree is drawn on {'compensated' if self.compensated else 'uncompensated'}"
                f" events but the sample is "
                f"{'compensated' if sample.compensated else 'uncompensated'}"
            )
        n, n_ch = sample.events.shape
        cache: dict[tuple[int, TransformSpec], np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        for g in self._order:
            if isinstance(g, BooleanGate):
                ops = [masks[o] for o in g.operands]
                if g.op == "not":
                    m = ~ops[0]
                elif g.op == "and":
                    m = np.all(np.stack(ops), axis=0)
                else:
                    m = np.any(np.stack(ops), axis=0)
            else:
                cols = []
                for ch, spec in zip(g.channels, g.transforms, strict=True):
                    if not 0 <= ch < n_ch:
                        raise GateTreeError(
                            f"gate {g.id!r} uses channel {ch}, sample has {n_ch} channels"
                        )
                    if (ch, spec) not in cache:
                        cache[(ch, spec)] = apply_transform(sample.events[:, ch], spec)
                    cols.append(cache[(ch, spec)])
                m = g.mask(np.column_stack(cols))
            if g.parent is not None:
                m = m & masks[g.parent]
            masks[g.id] = np.asarray(m, dtype=bool)
        return {g.id: masks[g.id] for g in self.gates}

    def to_yaml(self) -> str:
        doc = {
            "compensated": self.compensated,
            "gates": [g.model_dump(mode="json") for g in self.gates],
        }
        return yaml.safe_dump(doc, sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> GatingTree:
        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise GateTreeError(f"invalid YAML: {exc}") from exc
        if not isinstance(doc, dict) or not isinstance(doc.get("gates"), list):
            raise GateTreeError("gate YAML must be a mapping with a 'gates' list")
        compensated = doc.get("compensated", False)
        if not isinstance(compensated, bool):
            raise GateTreeError("'compensated' must be true or false")
        try:
            gates = [_GATE_ADAPTER.validate_python(g) for g in doc["gates"]]
        except ValidationError as exc:
            raise GateTreeError(f"invalid gate definition: {exc}") from exc
        return cls(gates, compensated=compensated)
