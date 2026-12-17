"""Shared data model for the Phase 0 spike: panels and gating hierarchies."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

MarkerState = Literal["+", "-", "lo", "hi"]


def normalize_antigen(name: str) -> str:
    """Upper-case, strip spaces and hyphens, spell gamma-delta as GD, lone delta as D.

    ``HLA-DR`` -> ``HLADR``; ``TCRgd`` and ``TCRγδ`` -> ``TCRGD``;
    ``Vδ2``, ``Vdelta2`` and ``Vd2`` -> ``VD2``.

    Copied into ``quorum_flow.channels``; ``test_schema.py`` checks the two stay in parity.
    """
    s = name.replace("γδ", "gd").replace("ΓΔ", "gd").replace("δ", "d").replace("Δ", "D")
    s = s.upper().replace(" ", "").replace("-", "")
    return re.sub(r"(?<=V)DELTA(?=\d)", "D", s)


class Channel(BaseModel):
    antigen: str | None
    fluorochrome: str | None
    role: Literal["marker", "viability", "scatter", "time"]


class Panel(BaseModel):
    panel_id: str
    species: str
    tissue: str
    instrument: Literal["conventional", "spectral", "mass"]
    channels: list[Channel]

    def markers(self) -> set[str]:
        """Normalized antigens of marker channels."""
        return {
            normalize_antigen(c.antigen)
            for c in self.channels
            if c.role == "marker" and c.antigen is not None
        }


class Population(BaseModel):
    name: str
    parent: str | None
    markers: dict[str, MarkerState]
    kind: Literal["cells", "scatter", "singlets", "viability"] = "cells"


class Hierarchy(BaseModel):
    panel_id: str
    source: str
    populations: list[Population]

    def _by_name(self) -> dict[str, Population]:
        return {p.name: p for p in self.populations}

    def _ancestry(self, name: str) -> list[Population]:
        """Root-first chain ending at ``name``; stops at unknown parents and cycles."""
        by_name = self._by_name()
        chain: list[Population] = []
        seen: set[str] = set()
        cur = by_name.get(name)
        while cur is not None and cur.name not in seen:
            seen.add(cur.name)
            chain.append(cur)
            cur = by_name.get(cur.parent) if cur.parent is not None else None
        return chain[::-1]

    def cumulative_markers(self, name: str, cells_only: bool = True) -> dict[str, MarkerState]:
        """Markers merged along ancestry (child overrides parent).

        With ``cells_only`` the markers of non-``cells`` ancestors (scatter, singlets,
        viability) are skipped; the named population itself is always included.
        """
        chain = self._ancestry(name)
        merged: dict[str, MarkerState] = {}
        for i, pop in enumerate(chain):
            if cells_only and pop.kind != "cells" and i != len(chain) - 1:
                continue
            merged.update(pop.markers)
        return merged

    def structural_problems(self, panel: Panel) -> list[str]:
        """Problems that make a hierarchy unusable (duplicate names, unknown parents, cycles).

        Markers outside the panel are not structural; see ``off_panel_markers``.
        """
        del panel  # structure does not depend on the panel; kept for a uniform signature
        problems: list[str] = []
        names: set[str] = set()
        for p in self.populations:
            if p.name in names:
                problems.append(f"duplicate population name: {p.name!r}")
            names.add(p.name)
        for p in self.populations:
            if p.parent is not None and p.parent not in names:
                problems.append(f"population {p.name!r} has unknown parent {p.parent!r}")
        by_name = self._by_name()
        for p in self.populations:
            seen = {p.name}
            cur = by_name.get(p.parent) if p.parent is not None else None
            while cur is not None:
                if cur.name in seen:
                    problems.append(f"cycle in ancestry of population {p.name!r}")
                    break
                seen.add(cur.name)
                cur = by_name.get(cur.parent) if cur.parent is not None else None
        return problems

    def off_panel_markers(self, panel: Panel) -> list[str]:
        """Sorted distinct marker names used by any population that are not in the panel."""
        known = panel.markers()
        return sorted(
            {m for p in self.populations for m in p.markers if normalize_antigen(m) not in known}
        )

    def validate_against(self, panel: Panel) -> list[str]:
        """Return human-readable problems; empty list means valid."""
        problems = self.structural_problems(panel)
        known = panel.markers()
        for p in self.populations:
            for m in p.markers:
                if normalize_antigen(m) not in known:
                    problems.append(f"population {p.name!r} uses marker {m!r} not in panel")
        return problems
