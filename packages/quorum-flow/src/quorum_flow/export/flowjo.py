"""FlowJo workspace (.wsp) export through FlowKit.

FlowKit's workspace writer represents rectangle and polygon gates only, and only linear
and logicle transforms (written with their parameters; FlowJo's own biexponential is not
produced, so no gate coordinates pass through a different transform family). Anything
else raises :class:`ExportError` naming the gate type. A channel must use one transform
across all gates, as FlowJo keeps transforms per parameter.
"""

from __future__ import annotations

import copy
from pathlib import Path

import flowkit as fk
import pandas as pd
from lxml import etree  # type: ignore[import-untyped]

from quorum_flow.channels import ChannelInfo
from quorum_flow.errors import ExportError
from quorum_flow.export.gatingml import (
    flowkit_sample,
    gate_name_map,
    resolve_spillover,
    to_flowkit_strategy,
)
from quorum_flow.gates import GatingTree
from quorum_flow.io.load import LoadedSample

_SUPPORTED = ("rectangle", "polygon")
_UNPREFIXED = ("FSC-", "SSC-", "Time")
GROUP_NAME = "quorum"


def _check_representable(
    tree: GatingTree, channels: list[ChannelInfo], matrix: pd.DataFrame | None
) -> None:
    per_channel: dict[int, object] = {}
    for g in tree.gates:
        if g.kind not in _SUPPORTED:
            raise ExportError(
                f"FlowJo export does not support {g.kind} gates (gate {g.id!r}); "
                "use GatingML export for this tree"
            )
        for ch, spec in zip(g.channels, g.transforms, strict=True):
            if spec.kind == "asinh":
                raise ExportError(
                    f"FlowJo export does not support asinh transforms ({g.kind} gate {g.id!r})"
                )
            if per_channel.setdefault(ch, spec) != spec:
                raise ExportError(
                    f"channel {ch} has different transforms across gates "
                    f"(at {g.kind} gate {g.id!r}); FlowJo keeps one transform per parameter"
                )
            if matrix is not None and 0 <= ch < len(channels):
                name = channels[ch].pnn
                if name not in matrix.columns and not name.startswith(_UNPREFIXED):
                    raise ExportError(
                        f"{g.kind} gate {g.id!r} uses channel {name!r}, which is not in the "
                        "compensation matrix; FlowJo would not find its compensated parameter"
                    )


_XFORM_NS = "http://www.isac-net.org/std/Gating-ML/v2.0/transformations"


def population_name(gate_id: str, names: dict[str, str]) -> str:
    """Population name in the workspace: the gate id with ``/`` replaced by ``_``.

    FlowKit's reader joins gate names into ``/``-separated paths, so ``/`` cannot be kept;
    other characters (``+``, spaces) survive. If that collides with another gate's name
    the sanitized id is used instead.
    """
    name = gate_id.replace("/", "_")
    clashes = sum(1 for other in names if other.replace("/", "_") == name)
    return name if clashes == 1 else names[gate_id]


def _finish_workspace(path: Path, names: dict[str, str]) -> None:
    """Post-process FlowKit's workspace so it matches FlowJo's layout and our gate ids.

    - Spillover matrices are copied into each ``Sample`` right after ``DataSet`` (FlowKit
      writes them at workspace level only, but reads and FlowJo files carry them per sample).
    - Each ``Population`` is named with the tree's gate id (see :func:`population_name`);
      the sanitized ids stay in the ``gating:id`` attributes.
    """
    tree = etree.parse(str(path))
    root = tree.getroot()
    original = {sanitized: population_name(ours, names) for ours, sanitized in names.items()}
    for pop in root.iter("Population"):
        pop.set("name", original.get(pop.get("name"), pop.get("name")))
    matrices = root.findall(f"Matrices/{{{_XFORM_NS}}}spilloverMatrix")
    for sample_el in root.iterfind("SampleList/Sample"):
        for m in reversed(matrices):
            sample_el.insert(1, copy.deepcopy(m))
    tree.write(str(path), encoding="utf-8", xml_declaration=True, pretty_print=True)


def export_flowjo(
    tree: GatingTree,
    sample: LoadedSample,
    channels: list[ChannelInfo],
    path: Path,
    spillover: pd.DataFrame | None = None,
) -> Path:
    """Write ``tree`` as a FlowJo workspace referencing ``sample``'s FCS file."""
    path = Path(path)
    matrix = resolve_spillover(tree, sample, spillover)
    _check_representable(tree, channels, matrix)
    fk_sample = flowkit_sample(sample)
    strategy = to_flowkit_strategy(tree, channels, matrix)
    session = fk.Session(gating_strategy=strategy, fcs_samples=[fk_sample])
    kinds = sorted({g.kind for g in tree.gates})
    try:
        with open(path, "wb") as fh:
            session.export_wsp(fh, group_name=GROUP_NAME)
        _finish_workspace(path, gate_name_map(tree))
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise ExportError(f"FlowJo export failed for gate types {kinds}: {exc}") from exc
    return path
