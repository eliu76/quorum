"""GatingML 2.0 export through FlowKit, plus the tree-to-FlowKit conversion FlowJo reuses.

Coordinates are written in the space the gates were drawn in: every dimension references
the transform of its channel, so FlowKit applies the same transform before comparing.
``linear`` is the identity on raw values and therefore needs no transform reference
(FlowKit's own ``LinearTransform`` rescales to 0..1, which would change the space).

Compensation follows ``GatingTree.compensated``: a compensated tree references the sample's
spillover matrix (FlowKit compensates the whole event table with it); an uncompensated
tree references ``uncompensated``. The matrix is ``spillover=`` if given, else
``sample.spillover`` (which
``compensate`` sets to the matrix it applied); a compensated tree with neither raises
``ExportError`` rather than guessing.

Gate ids become valid ``xs:ID`` names (letters, digits and underscores, not starting with
a digit); :func:`gate_name_map` gives the mapping back to the tree's ids. Our four
single-quadrant gates that share parent, channels, transforms and dividers become one
FlowKit ``QuadrantGate`` whose quadrant ids are the sanitized gate ids.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import flowkit as fk
import numpy as np
import pandas as pd

from quorum_flow.channels import ChannelInfo
from quorum_flow.errors import ExportError, TransformError
from quorum_flow.gates import GatingTree
from quorum_flow.io.load import LoadedSample
from quorum_flow.transforms import TransformSpec, to_flowkit_transform

_INVALID = re.compile(r"[^A-Za-z0-9_]")
_RESERVED = frozenset({"root"})


class _Names:
    """Allocates unique, valid xs:ID names."""

    def __init__(self) -> None:
        self._used: set[str] = set(_RESERVED)

    def alloc(self, raw: str) -> str:
        base = _INVALID.sub("_", raw)
        if not base or not (base[0].isalpha() or base[0] == "_"):
            base = "_" + base
        name, n = base, 1
        while name in self._used:
            n += 1
            name = f"{base}_{n}"
        self._used.add(name)
        return name


def _gate_names(tree: GatingTree, names: _Names) -> dict[str, str]:
    return {g.id: names.alloc(g.id) for g in tree.gates}


def gate_name_map(tree: GatingTree) -> dict[str, str]:
    """Map each of the tree's gate ids to the valid name used in the exported documents."""
    return _gate_names(tree, _Names())


def resolve_spillover(
    tree: GatingTree, sample: LoadedSample, spillover: pd.DataFrame | None
) -> pd.DataFrame | None:
    """The matrix a compensated tree is exported with, or None for ``uncompensated``."""
    if not tree.compensated:
        return None
    if spillover is None and not sample.compensated:
        raise ExportError(
            "the gating tree is compensated but the sample is not, so it is ambiguous which "
            f"matrix the tree was drawn with ({sample.path}); pass the compensated sample "
            "(compensate() records the matrix it applied) or the matrix as spillover="
        )
    matrix = spillover if spillover is not None else sample.spillover
    if matrix is None:
        raise ExportError(
            "the gating tree is compensated but no spillover matrix is known for "
            f"{sample.path} (for example already_compensated=True without a matrix); "
            "pass the matrix the events were compensated with as spillover="
        )
    return matrix


def flowkit_sample(sample: LoadedSample) -> fk.Sample:
    """FlowKit sample over the original file; rejects samples that were subsampled."""
    try:
        fk_sample = fk.Sample(sample.path, preprocess=False, subsample=0)
    except Exception as exc:  # FlowKit raises assorted errors on unreadable files
        raise ExportError(f"cannot read {sample.path} with FlowKit: {exc}") from exc
    if fk_sample.event_count != sample.events.shape[0]:
        raise ExportError(
            f"sample {sample.path} was subsampled ({sample.events.shape[0]} of "
            f"{fk_sample.event_count} events); exports reference the whole file, "
            "so load it without max_events"
        )
    return fk_sample


def _matrix(spillover: pd.DataFrame) -> fk.Matrix:
    cols = list(spillover.columns)
    if set(spillover.index) != set(cols):
        raise ExportError("spillover matrix rows and columns must name the same channels")
    # the GatingML spectrum matrix needs a non-empty fluorochrome id per row: use the channel
    return fk.Matrix(spillover.loc[cols, cols].to_numpy(dtype=np.float64), cols, cols)


class _Builder:
    def __init__(
        self,
        tree: GatingTree,
        channels: list[ChannelInfo],
        spillover: pd.DataFrame | None,
    ) -> None:
        self.tree = tree
        self.channels = channels
        self.by_id = {g.id: g for g in tree.gates}
        self.names = _Names()
        self.gate_names = _gate_names(tree, self.names)
        self.strategy = fk.GatingStrategy()
        self.xform_ids: dict[TransformSpec, str | None] = {}
        self.comp_ref = "uncompensated"
        if spillover is not None:
            self.comp_ref = self.names.alloc("spillover")  # after gate ids: gates keep theirs
            self.strategy.add_comp_matrix(self.comp_ref, _matrix(spillover))
        # quadrant gate id -> (FlowKit quadrant gate name, quadrant id)
        self.quad_of: dict[str, tuple[str, str]] = {}
        self.groups: list[list[Any]] = self._group_quadrants()
        self._paths: dict[str, tuple[str, ...]] = {}

    # --- naming and paths -------------------------------------------------------------
    def _group_quadrants(self) -> list[list[Any]]:
        groups: dict[Any, list[Any]] = {}
        for g in self.tree.gates:
            if g.kind == "quadrant":
                key = (g.parent, g.channels, g.transforms, g.dividers)
                groups.setdefault(key, []).append(g)
        out = []
        for members in groups.values():
            labels = [m.quadrant for m in members]
            if len(set(labels)) != len(labels):
                raise ExportError(
                    "cannot group quadrant gates "
                    f"{[m.id for m in members]}: the same quadrant appears twice for one "
                    "set of dividers"
                )
            qname = self.names.alloc("quadrants_" + self.gate_names[members[0].id])
            for m in members:
                self.quad_of[m.id] = (qname, self.gate_names[m.id])
            out.append(members)
        return out

    def parent_path(self, parent: str | None) -> tuple[str, ...]:
        return ("root",) if parent is None else self.node_path(parent)

    def node_path(self, gid: str) -> tuple[str, ...]:
        """Full FlowKit path of the node for our gate ``gid`` (including itself)."""
        if gid not in self._paths:
            g = self.by_id[gid]
            base = self.parent_path(g.parent)
            if gid in self.quad_of:
                self._paths[gid] = (*base, *self.quad_of[gid])
            else:
                self._paths[gid] = (*base, self.gate_names[gid])
        return self._paths[gid]

    # --- pieces -----------------------------------------------------------------------
    def _channel_name(self, gate: Any, idx: int) -> str:
        if not 0 <= idx < len(self.channels):
            raise ExportError(
                f"{gate.kind} gate {gate.id!r} uses channel {idx}, "
                f"but only {len(self.channels)} channels were given"
            )
        return self.channels[idx].pnn

    def _xform_ref(self, gate: Any, spec: TransformSpec) -> str | None:
        if spec not in self.xform_ids:
            try:
                transform = to_flowkit_transform(spec)
            except TransformError as exc:
                raise ExportError(f"{gate.kind} gate {gate.id!r}: {exc}") from exc
            if transform is None:
                self.xform_ids[spec] = None
            else:
                xid = self.names.alloc(f"xform_{spec.kind}")
                self.strategy.add_transform(xid, transform)
                self.xform_ids[spec] = xid
        return self.xform_ids[spec]

    def _dims(self, gate: Any) -> list[tuple[str, str | None]]:
        return [
            (self._channel_name(gate, ch), self._xform_ref(gate, spec))
            for ch, spec in zip(gate.channels, gate.transforms, strict=True)
        ]

    def _dimension(self, name: str, xref: str | None, lo: Any = None, hi: Any = None) -> Any:
        return fk.Dimension(name, self.comp_ref, xref, range_min=lo, range_max=hi)

    # --- gate conversion --------------------------------------------------------------
    def _convert(self, g: Any) -> Any:
        name = self.gate_names[g.id]
        if g.kind == "rectangle":
            dims = [
                self._dimension(n, x, lo, hi)
                for (n, x), (lo, hi) in zip(self._dims(g), g.bounds, strict=True)
                if lo is not None or hi is not None
            ]
            if not dims:
                raise ExportError(f"rectangle gate {g.id!r} has no bounded dimension")
            return fk.gates.RectangleGate(name, dims)
        if g.kind == "polygon":
            dims = [self._dimension(n, x) for n, x in self._dims(g)]
            return fk.gates.PolygonGate(name, dims, [list(v) for v in g.vertices])
        if g.kind == "ellipse":
            dims = [self._dimension(n, x) for n, x in self._dims(g)]
            return fk.gates.EllipsoidGate(
                name,
                dims,
                coordinates=np.array(g.center, dtype=np.float64),
                covariance_matrix=np.array(g.covariance, dtype=np.float64),
                distance_square=g.distance**2,
            )
        if g.kind == "boolean":
            # FlowKit's (and GatingML's) "not" gate already negates its single reference;
            # complement=True on top of it would cancel out, so complement stays False.
            refs = []
            for op in g.operands:
                path = self.node_path(op)
                refs.append({"ref": path[-1], "path": path[:-1], "complement": False})
            return fk.gates.BooleanGate(name, g.op, refs)
        raise ExportError(f"unsupported gate type {g.kind!r} (gate {g.id!r})")

    def _convert_quadrants(self, members: list[Any]) -> Any:
        first = members[0]
        qname = self.quad_of[first.id][0]
        dividers, div_ids = [], []
        for (n, x), value in zip(self._dims(first), first.dividers, strict=True):
            did = self.names.alloc(f"divider_{n}")
            div_ids.append(did)
            dividers.append(fk.QuadrantDivider(did, n, self.comp_ref, [value], x))
        quadrants = []
        for m in members:
            ranges = [
                (value, None) if sign == "+" else (None, value)
                for sign, value in zip(m.quadrant, m.dividers, strict=True)
            ]
            quadrants.append(fk.gates.Quadrant(self.quad_of[m.id][1], div_ids, ranges))
        return fk.gates.QuadrantGate(qname, dividers, quadrants)

    # --- assembly ---------------------------------------------------------------------
    def build(self) -> fk.GatingStrategy:
        items: list[tuple[int, tuple[str, ...], Any, str, str]] = []
        for g in self.tree.gates:
            if g.kind == "quadrant":
                continue
            items.append((len(self.node_path(g.id)), self.node_path(g.id)[:-1], g, g.kind, g.id))
        for members in self.groups:
            first = members[0]
            where = self.parent_path(first.parent)
            items.append((len(where) + 1, where, members, "quadrant", first.id))
        for _, path, obj, kind, gid in sorted(items, key=lambda i: i[0]):
            try:
                gate = self._convert_quadrants(obj) if kind == "quadrant" else self._convert(obj)
                self.strategy.add_gate(gate, gate_path=path)
            except ExportError:
                raise
            except (NotImplementedError, ValueError, TypeError, KeyError) as exc:
                raise ExportError(f"cannot export {kind} gate {gid!r}: {exc}") from exc
        return self.strategy


def to_flowkit_strategy(
    tree: GatingTree,
    channels: list[ChannelInfo],
    spillover: pd.DataFrame | None = None,
) -> fk.GatingStrategy:
    """Convert a gating tree to a FlowKit strategy.

    ``spillover`` is the matrix a compensated tree references (its rows and columns are
    channel names); omit it for an uncompensated tree.
    """
    return _Builder(tree, channels, spillover if tree.compensated else None).build()


def export_gatingml(
    tree: GatingTree,
    sample: LoadedSample,
    channels: list[ChannelInfo],
    path: Path,
    spillover: pd.DataFrame | None = None,
) -> Path:
    """Write ``tree`` as a GatingML 2.0 document and verify it parses again.

    A compensated tree is exported with ``spillover`` if given, else the sample's own
    ``$SPILLOVER``; see the module docstring for the no-matrix case.
    """
    path = Path(path)
    strategy = to_flowkit_strategy(tree, channels, resolve_spillover(tree, sample, spillover))
    kinds = sorted({g.kind for g in tree.gates})
    try:
        with open(path, "wb") as fh:
            fk.export_gatingml(strategy, fh)
        fk.parse_gating_xml(str(path))  # FlowKit writes invalid documents silently
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise ExportError(f"GatingML export failed for gate types {kinds}: {exc}") from exc
    return path
