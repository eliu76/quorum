"""Score a planned gating hierarchy against a published expert hierarchy."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from pydantic import BaseModel

from quorum_spike.schema import Hierarchy, Panel, normalize_antigen

Signature = frozenset[tuple[str, str]]


class Score(BaseModel):
    panel_id: str
    source: str
    recovered: float
    edge_agreement: float
    invented_markers: list[str]
    n_truth: int
    n_pred_unmatched: int


def _signature(h: Hierarchy, name: str) -> Signature:
    cum = h.cumulative_markers(name, cells_only=True)
    return frozenset((normalize_antigen(m), s) for m, s in cum.items())


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _name_key(a), _name_key(b)).ratio()


def _cell_names(h: Hierarchy) -> list[str]:
    return [p.name for p in h.populations if p.kind == "cells"]


def match_populations(pred: Hierarchy, truth: Hierarchy) -> dict[str, str | None]:
    """Map each truth ``cells`` population name to a pred name (or None).

    Populations match when their cumulative marker signatures are equal (non-cell
    ancestors ignored). Matching is one-to-one; among equal signatures, the pairs
    with the highest normalized-name similarity are assigned first.
    """
    pred_sig = {n: _signature(pred, n) for n in _cell_names(pred)}
    candidates: list[tuple[float, int, int, str, str]] = []
    pred_order = {n: i for i, n in enumerate(pred_sig)}
    for ti, tname in enumerate(_cell_names(truth)):
        tsig = _signature(truth, tname)
        for pname, psig in pred_sig.items():
            if psig == tsig:
                candidates.append((-_similarity(tname, pname), ti, pred_order[pname], tname, pname))
    candidates.sort()
    result: dict[str, str | None] = {n: None for n in _cell_names(truth)}
    used_pred: set[str] = set()
    for _, _, _, tname, pname in candidates:
        if result[tname] is None and pname not in used_pred:
            result[tname] = pname
            used_pred.add(pname)
    return result


def _cell_parent(h: Hierarchy, name: str, among: set[str] | None = None) -> str | None:
    """Nearest ``cells``-kind proper ancestor of ``name`` (None if there is none).

    With ``among``, only ancestors whose name is in that set qualify.
    """
    by_name = {p.name: p for p in h.populations}
    seen = {name}
    cur = by_name.get(name)
    cur = by_name.get(cur.parent) if cur is not None and cur.parent is not None else None
    while cur is not None and cur.name not in seen:
        if cur.kind == "cells" and (among is None or cur.name in among):
            return cur.name
        seen.add(cur.name)
        cur = by_name.get(cur.parent) if cur.parent is not None else None
    return None


def score(pred: Hierarchy, truth: Hierarchy, panel: Panel) -> Score:
    matches = match_populations(pred, truth)
    n_truth = len(matches)
    matched = {t: p for t, p in matches.items() if p is not None}
    recovered = len(matched) / n_truth if n_truth else 0.0

    matched_preds = set(matched.values())
    n_edges = 0
    n_agree = 0
    for tname in matches:
        tparent = _cell_parent(truth, tname)
        if tparent is None:
            continue
        n_edges += 1
        pchild, pparent = matched.get(tname), matched.get(tparent)
        if (
            pchild is not None
            and pparent is not None
            and _cell_parent(pred, pchild, matched_preds) == pparent
        ):
            n_agree += 1
    edge_agreement = n_agree / n_edges if n_edges else 0.0

    known = panel.markers()
    invented = sorted(
        {m for p in pred.populations for m in p.markers if normalize_antigen(m) not in known}
    )
    n_pred_unmatched = sum(1 for n in _cell_names(pred) if n not in matched_preds)
    return Score(
        panel_id=pred.panel_id,
        source=pred.source,
        recovered=recovered,
        edge_agreement=edge_agreement,
        invented_markers=invented,
        n_truth=n_truth,
        n_pred_unmatched=n_pred_unmatched,
    )
