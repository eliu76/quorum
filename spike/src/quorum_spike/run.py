"""Spike runner: ``python -m quorum_spike.run {prompts,local,score}``."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from pydantic import ValidationError

from quorum_spike.llama import (
    DEFAULT_TEMPERATURE,
    InvalidPlanError,
    LlamaUnavailableError,
    load_pasted,
    plan_with_llama,
)
from quorum_spike.prompt import render_prompt
from quorum_spike.schema import Hierarchy, Panel
from quorum_spike.score import Score, score
from quorum_spike.template import template_hierarchy

DEFAULT_PLANNING = Path(__file__).resolve().parents[2] / "planning"
SHUFFLE_SEED = 20261216
LABELS = ("sensible", "partly", "not")
PLANNERS = ("template", "local", "frontier")


@dataclass
class Outcome:
    panel_id: str
    seed: int
    ok: bool
    messages: list[str] = field(default_factory=list)


def load_panels(planning: Path, ids: list[str] | None = None) -> dict[str, Panel]:
    panels: dict[str, Panel] = {}
    for f in sorted((planning / "panels").glob("S*.json")):
        if ids is None or f.stem in ids:
            panels[f.stem] = Panel.model_validate_json(f.read_text("utf-8"))
    return panels


def cmd_prompts(planning: Path) -> int:
    out = planning / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    for pid, panel in load_panels(planning).items():
        (out / f"{pid}.txt").write_text(render_prompt(panel), "utf-8")
        print(f"wrote {out / f'{pid}.txt'}")
    return 0


def run_local(
    planning: Path,
    base_url: str,
    model: str,
    seeds: int,
    panel_ids: list[str] | None = None,
    client: httpx.Client | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> list[Outcome]:
    """Plan every panel for seeds 1..``seeds``. Raises ``LlamaUnavailableError`` to stop."""
    out = planning / "runs" / "local"
    out.mkdir(parents=True, exist_ok=True)
    outcomes: list[Outcome] = []
    for pid, panel in load_panels(planning, panel_ids).items():
        for seed in range(1, seeds + 1):
            ok_file = out / f"{pid}_seed{seed}.json"
            fail_file = out / f"{pid}_seed{seed}.failed.json"
            ok_file.unlink(missing_ok=True)
            fail_file.unlink(missing_ok=True)
            try:
                h = plan_with_llama(
                    panel,
                    base_url,
                    model,
                    seed,
                    planning / "cache",
                    client=client,
                    temperature=temperature,
                )
            except InvalidPlanError as e:
                fail_file.write_text(json.dumps({"messages": e.messages}, indent=2), "utf-8")
                outcomes.append(Outcome(pid, seed, False, e.messages))
                print(f"{pid} seed {seed}: invalid plan, skipped ({e.messages[0]})")
                continue
            ok_file.write_text(h.model_dump_json(indent=2), "utf-8")
            outcomes.append(Outcome(pid, seed, True))
            print(f"{pid} seed {seed}: ok")
    return outcomes


# ---------------------------------------------------------------- scoring


@dataclass
class Run:
    panel_id: str
    planner: str
    seed: int
    hierarchy: Hierarchy | None
    messages: list[str]
    score: Score | None = None

    item_id: str = ""


def _load_json_hierarchy(path: Path, panel: Panel, source: str) -> Hierarchy:
    try:
        h = Hierarchy.model_validate_json(path.read_text("utf-8"))
    except ValidationError as e:
        raise InvalidPlanError([str(e)]) from e
    h = h.model_copy(update={"panel_id": panel.panel_id, "source": source})
    problems = h.structural_problems(panel)
    if problems:
        raise InvalidPlanError(problems)
    return h


def collect_runs(planning: Path, panels: dict[str, Panel]) -> list[Run]:
    runs: list[Run] = []
    for pid, panel in panels.items():
        runs.append(Run(pid, "template", 0, template_hierarchy(panel), []))
        local_dir = planning / "runs" / "local"
        for f in sorted(local_dir.glob(f"{pid}_seed*.json")):
            m = re.fullmatch(rf"{pid}_seed(\d+)(\.failed)?\.json", f.name)
            if not m:
                continue
            seed = int(m.group(1))
            if m.group(2):
                msgs = json.loads(f.read_text("utf-8"))["messages"]
                runs.append(Run(pid, "local", seed, None, msgs))
                continue
            try:
                h = _load_json_hierarchy(f, panel, "local")
                runs.append(Run(pid, "local", seed, h, []))
            except InvalidPlanError as e:
                runs.append(Run(pid, "local", seed, None, e.messages))
        pasted = planning / "pasted" / f"{pid}.json"
        if pasted.exists():
            try:
                runs.append(Run(pid, "frontier", 0, load_pasted(pasted, panel), []))
            except InvalidPlanError as e:
                runs.append(Run(pid, "frontier", 0, None, e.messages))
    for r in runs:
        if r.hierarchy is not None:
            truth = Hierarchy.model_validate_json(
                (planning / "answers" / f"{r.panel_id}.json").read_text("utf-8")
            )
            r.score = score(r.hierarchy, truth, panels[r.panel_id])
    return runs


def _tree_lines(h: Hierarchy) -> list[str]:
    children: dict[str | None, list[str]] = {}
    by_name = {p.name: p for p in h.populations}
    for p in h.populations:
        children.setdefault(p.parent, []).append(p.name)
    lines: list[str] = []

    def walk(name: str, depth: int) -> None:
        p = by_name[name]
        marks = ", ".join(f"{m}{s}" for m, s in p.markers.items()) or "no markers"
        lines.append(f"{'  ' * depth}- {p.name} [{p.kind}] ({marks})")
        for c in children.get(name, []):
            walk(c, depth + 1)

    for root in children.get(None, []):
        walk(root, 0)
    return lines


def parse_ratings(sheet: str) -> dict[str, str]:
    ratings: dict[str, str] = {}
    current: str | None = None
    for ln in sheet.splitlines():
        if ln.startswith("### Item "):
            current = ln.split()[-1]
        elif ln.startswith("Rating:") and current is not None:
            label = ln.split(":", 1)[1].strip().lower()
            if label in LABELS:
                ratings[current] = label
    return ratings


def assign_item_ids(planning: Path, runs: list[Run]) -> None:
    """Give each rateable run an opaque id. Ids already in ``rating_key.json`` are kept (so
    ratings survive re-runs); new ones are drawn from the seeded RNG."""
    known: dict[tuple[str, str, int], str] = {}
    key_file = planning / "rating_key.json"
    if key_file.exists():
        for item_id, v in json.loads(key_file.read_text("utf-8"))["items"].items():
            known[(v["panel"], v["planner"], v["seed"])] = item_id
    rng = random.Random(SHUFFLE_SEED)
    used = set(known.values())
    for r in sorted(runs, key=lambda r: (r.panel_id, r.planner, r.seed)):
        ident = (r.panel_id, r.planner, r.seed)
        if ident in known:
            r.item_id = known[ident]
            continue
        item_id = f"{rng.getrandbits(32):08x}"
        while item_id in used:
            item_id = f"{rng.getrandbits(32):08x}"
        used.add(item_id)
        r.item_id = item_id


def write_rating_sheet(
    planning: Path, runs: list[Run], panels: dict[str, Panel], ratings: dict[str, str]
) -> None:
    rated = sorted(
        (r for r in runs if r.hierarchy is not None),
        key=lambda r: (r.panel_id, r.planner, r.seed),
    )
    random.Random(SHUFFLE_SEED).shuffle(rated)
    items = {r.item_id: {"panel": r.panel_id, "planner": r.planner, "seed": r.seed} for r in rated}
    key = {"shuffle_seed": SHUFFLE_SEED, "items": items}
    parts = [
        "# Blind rating sheet\n",
        "Write one of `sensible`, `partly`, `not` after each `Rating:`. See RUBRIC.md.",
        "Do not open `rating_key.json` until every item is rated.\n",
    ]
    for r in rated:
        assert r.hierarchy is not None
        markers = ", ".join(sorted(panels[r.panel_id].markers()))
        parts.append(f"### Item {r.item_id}\n")
        parts.append(f"Panel {r.panel_id}; markers: {markers}\n")
        parts.extend(_tree_lines(r.hierarchy))
        parts.append(f"\nRating: {ratings.get(r.item_id, '')}".rstrip() + "\n")
    (planning / "rating_sheet.md").write_text("\n".join(parts), "utf-8")
    (planning / "rating_key.json").write_text(json.dumps(key, indent=2), "utf-8")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _recovered_by_panel(runs: list[Run], planner: str) -> dict[str, float]:
    """Mean recovered per panel over all attempted runs (a failed run counts as 0)."""
    out: dict[str, list[float]] = {}
    for r in runs:
        if r.planner == planner:
            out.setdefault(r.panel_id, []).append(r.score.recovered if r.score else 0.0)
    return {pid: _mean(v) for pid, v in out.items()}


def beats_count(runs: list[Run], planner: str, baseline: str = "template") -> int:
    """Panels where ``planner`` recovers strictly more than ``baseline`` (ties excluded)."""
    a, b = _recovered_by_panel(runs, planner), _recovered_by_panel(runs, baseline)
    return sum(1 for pid, v in a.items() if v > b.get(pid, 0.0))


def sensible_panels(runs: list[Run], planner: str, ratings: dict[str, str]) -> tuple[int, int]:
    """(panels rated sensible, unrated runs). A failed run counts as 'not'; a panel is
    sensible when a strict majority of its attempted runs are rated sensible."""
    by_panel: dict[str, list[Run]] = {}
    for r in runs:
        if r.planner == planner:
            by_panel.setdefault(r.panel_id, []).append(r)
    n_sensible = 0
    unrated = 0
    for rs in by_panel.values():
        good = sum(1 for r in rs if ratings.get(r.item_id) == "sensible")
        unrated += sum(1 for r in rs if r.hierarchy is not None and r.item_id not in ratings)
        if good * 2 > len(rs):
            n_sensible += 1
    return n_sensible, unrated


def write_results(
    planning: Path, runs: list[Run], panels: dict[str, Panel], ratings: dict[str, str]
) -> str:
    n_panels = len(panels)
    waiting = sum(1 for r in runs if r.hierarchy is not None and r.item_id not in ratings)
    if waiting:
        total = sum(1 for r in runs if r.hierarchy is not None)
        text = (
            "# Phase 0 results\n\n"
            f"Decision: pending ({total - waiting} of {total} items rated). The scores table "
            "and decision rule appear after rating, so ratings stay blind to planner "
            "identity. Rate `rating_sheet.md`, then run `pixi run spike-score` again.\n"
        )
        (planning / "results.md").write_text(text, "utf-8")
        return text
    lines = [
        "# Phase 0 results",
        "",
        "A failed run (invalid plan, unreadable paste) counts as 0 recovered. "
        "Sensible = strict majority of a panel's runs rated sensible blind (failed runs count "
        "as not).",
        "",
        "| Panel | Planner | Valid/attempted | Recovered | Edge agreement | "
        "Invented markers (names) | Unmatched populations | Rated sensible |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pid in panels:
        for planner in PLANNERS:
            rs = [r for r in runs if r.panel_id == pid and r.planner == planner]
            if not rs:
                continue
            ok = [r for r in rs if r.score is not None]
            scores = [r.score for r in ok if r.score is not None]
            rec = _mean([s.recovered for s in scores] + [0.0] * (len(rs) - len(ok)))
            edge = _mean([s.edge_agreement for s in scores] + [0.0] * (len(rs) - len(ok)))
            names = sorted({m for s in scores for m in s.invented_markers})
            inv = ", ".join(names) if names else "0"
            unm = _mean([float(s.n_pred_unmatched) for s in scores])
            good = sum(1 for r in rs if ratings.get(r.item_id) == "sensible")
            n_rated = sum(1 for r in rs if r.item_id in ratings)
            lines.append(
                f"| {pid} | {planner} | {len(ok)}/{len(rs)} | {rec:.2f} | {edge:.2f} | "
                f"{inv} | {unm:.2f} | {good}/{n_rated} rated |"
            )
    failures = [r for r in runs if r.hierarchy is None]
    if failures:
        lines += ["", "## Failed runs", ""]
        for r in failures:
            lines.append(f"- {r.panel_id} {r.planner} seed {r.seed}: invalid, {r.messages[0]}")

    lines += ["", "## Decision rule", ""]
    summary: dict[str, tuple[int, int, int]] = {}
    for planner in ("local", "frontier"):
        if any(r.planner == planner for r in runs):
            b = beats_count(runs, planner)
            s, unrated = sensible_panels(runs, planner, ratings)
            summary[planner] = (b, s, unrated)
            name = planner.capitalize()
            lines.append(
                f"- {name}: Beats template on {b} of {n_panels} panels "
                f"(needs at least 3; ties excluded)."
            )
            lines.append(
                f"- {name} sensible on {s} of {n_panels} panels (needs at least 3); "
                f"{unrated} runs unrated."
            )
    lines.append("")
    if "local" not in summary:
        lines.append("Decision: pending (no local runs; run `pixi run spike-local`).")
    else:
        b, s, unrated = summary["local"]
        if unrated:
            lines.append(f"Decision: pending ({unrated} local runs still need a blind rating).")
        elif s >= 3 and b >= 3:
            lines.append("Decision: GO (full planner).")
        else:
            lines.append(
                "Decision: RESHAPE per Approach A, bring the coding pack forward per Approach B."
            )
            fb = summary.get("frontier")
            if fb and fb[2] == 0 and fb[0] >= 3 and fb[1] >= 3:
                lines.append("Frontier passes and local does not: escalate per Model escalation.")
    text = "\n".join(lines) + "\n"
    (planning / "results.md").write_text(text, "utf-8")
    return text


def cmd_score(planning: Path) -> int:
    panels = load_panels(planning)
    runs = collect_runs(planning, panels)
    assign_item_ids(planning, runs)
    sheet = planning / "rating_sheet.md"
    ratings = parse_ratings(sheet.read_text("utf-8")) if sheet.exists() else {}
    write_rating_sheet(planning, runs, panels, ratings)
    write_results(planning, runs, panels, ratings)
    print(f"wrote {planning / 'results.md'}, {sheet}, {planning / 'rating_key.json'}")
    return 0


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quorum_spike.run")
    parser.add_argument("--planning-dir", type=Path, default=DEFAULT_PLANNING)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prompts", help="write prompts/S*.txt")
    local = sub.add_parser("local", help="run the local llama.cpp planner")
    local.add_argument("--model", default="qwen3.5-9b")
    local.add_argument("--seeds", type=int, default=3)
    local.add_argument("--base-url", default="http://localhost:8080")
    local.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    sub.add_parser("score", help="write results.md and the blind rating sheet")
    # --planning-dir may also follow the subcommand.
    for p in sub.choices.values():
        p.add_argument("--planning-dir", type=Path, default=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    planning: Path = args.planning_dir
    if args.command == "prompts":
        return cmd_prompts(planning)
    if args.command == "score":
        return cmd_score(planning)
    try:
        run_local(
            planning,
            args.base_url,
            args.model,
            args.seeds,
            client=client,
            temperature=args.temperature,
        )
    except LlamaUnavailableError as e:
        print(
            f"error: {e}\nStart llama-server first (see spike/planning/README.md).", file=sys.stderr
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
