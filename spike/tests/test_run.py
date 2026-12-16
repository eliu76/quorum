from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path

import httpx
import pytest

from quorum_spike.run import SHUFFLE_SEED, main, run_local
from quorum_spike.schema import Hierarchy, Panel
from quorum_spike.template import template_hierarchy

SPIKE = Path(__file__).resolve().parents[1]
BASE = "http://llama.test:8080"


@pytest.fixture
def planning(tmp_path: Path) -> Path:
    dest = tmp_path / "planning"
    for sub in ("panels", "answers"):
        shutil.copytree(SPIKE / "planning" / sub, dest / sub)
    return dest


def load_panel(planning: Path, pid: str) -> Panel:
    return Panel.model_validate_json((planning / "panels" / f"{pid}.json").read_text("utf-8"))


def chat(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_prompts_command_writes_one_file_per_panel(planning: Path) -> None:
    assert main(["prompts", "--planning-dir", str(planning)]) == 0
    files = sorted(p.name for p in (planning / "prompts").glob("S*.txt"))
    assert files == [f"S{i}.txt" for i in range(1, 6)]


def test_invalid_seed_is_recorded_and_next_seed_runs(planning: Path) -> None:
    panel = load_panel(planning, "S1")
    bad = {
        "panel_id": "S1",
        "source": "x",
        "populations": [{"name": "A", "parent": "Z", "markers": {}}],
    }
    replies = [json.dumps(bad), template_hierarchy(panel).model_dump_json()]
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        return chat(replies[n - 1])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        outcomes = run_local(
            planning, BASE, "m", seeds=2, panel_ids=["S1"], client=client, temperature=0.7
        )
    assert n == 2
    assert [o.ok for o in outcomes] == [False, True]
    failed = json.loads((planning / "runs" / "local" / "S1_seed1.failed.json").read_text("utf-8"))
    assert any("unknown parent" in m for m in failed["messages"])
    ok = Hierarchy.model_validate_json(
        (planning / "runs" / "local" / "S1_seed2.json").read_text("utf-8")
    )
    assert ok.panel_id == "S1"


def test_server_down_stops_runner_after_one_request(
    planning: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        code = main(
            ["local", "--planning-dir", str(planning), "--base-url", BASE, "--model", "m"],
            client=client,
        )
    assert code == 2
    assert n == 1
    err = capsys.readouterr().err
    assert err.count(BASE) == 1
    assert "Traceback" not in err


def _write_perfect_local_runs(planning: Path, seeds: int = 2) -> None:
    out = planning / "runs" / "local"
    out.mkdir(parents=True)
    for i in range(1, 6):
        pid = f"S{i}"
        key = json.loads((planning / "answers" / f"{pid}.json").read_text("utf-8"))
        key["source"] = "local:m:seed1"
        for s in range(1, seeds + 1):
            (out / f"{pid}_seed{s}.json").write_text(json.dumps(key), "utf-8")


def _key(planning: Path) -> dict[str, dict[str, object]]:
    data = json.loads((planning / "rating_key.json").read_text("utf-8"))
    items: dict[str, dict[str, object]] = data["items"]
    return items


def _item_ids(sheet: str) -> list[str]:
    return [ln.split()[-1] for ln in sheet.splitlines() if ln.startswith("### Item ")]


def _rate_all(planning: Path, local_label: str = "sensible", other_label: str = "not") -> None:
    key = _key(planning)
    sheet_path = planning / "rating_sheet.md"
    out: list[str] = []
    current = ""
    for ln in sheet_path.read_text("utf-8").splitlines():
        if ln.startswith("### Item "):
            current = ln.split()[-1]
        if ln.startswith("Rating:"):
            label = local_label if key[current]["planner"] == "local" else other_label
            ln = f"Rating: {label}"
        out.append(ln)
    sheet_path.write_text("\n".join(out) + "\n", "utf-8")


def score_rated(planning: Path, local_label: str = "sensible") -> str:
    """Score, rate every item blind-style via the key, score again; return results.md."""
    assert main(["score", "--planning-dir", str(planning)]) == 0
    _rate_all(planning, local_label)
    assert main(["score", "--planning-dir", str(planning)]) == 0
    return (planning / "results.md").read_text("utf-8")


def test_results_hold_back_labelled_table_until_all_rated(planning: Path) -> None:
    _write_perfect_local_runs(planning)
    assert main(["score", "--planning-dir", str(planning)]) == 0
    results = (planning / "results.md").read_text("utf-8")
    assert "Decision: pending" in results
    assert "after rating" in results
    for leak in ("| S1 |", "local", "template", "Recovered", "Beats"):
        assert leak not in results.replace("`spike-local`", "")
    # Partial rating still withholds the table.
    sheet_path = planning / "rating_sheet.md"
    sheet = sheet_path.read_text("utf-8")
    sheet_path.write_text(sheet.replace("Rating: \n", "Rating: sensible\n", 1), "utf-8")
    main(["score", "--planning-dir", str(planning)])
    assert "| S1 |" not in (planning / "results.md").read_text("utf-8")


def test_score_writes_results_blind_sheet_and_decision(planning: Path) -> None:
    _write_perfect_local_runs(planning)
    results = score_rated(planning)
    assert "beats template" in results.lower()
    assert "| S1 | local |" in results
    assert "| S1 | template |" in results
    assert "Beats template on 5 of 5" in results
    assert "Local sensible on 5 of 5" in results
    assert "Decision: GO" in results

    sheet = (planning / "rating_sheet.md").read_text("utf-8")
    key = _key(planning)
    assert len(key) == 15  # 5 panels x (template + 2 local seeds)
    assert {v["planner"] for v in key.values()} == {"template", "local"}
    for word in ("template", "local", "frontier", "qwen"):
        assert word not in sheet.lower()
    for item_id in key:
        assert f"### Item {item_id}" in sheet


def test_item_ids_are_opaque_not_identity_hashes(planning: Path) -> None:
    _write_perfect_local_runs(planning)
    main(["score", "--planning-dir", str(planning)])
    for item_id, v in _key(planning).items():
        raw = f"{v['panel']}|{v['planner']}|{v['seed']}".encode()
        assert item_id != hashlib.sha256(raw).hexdigest()[:8]
        assert len(item_id) == 8 and int(item_id, 16) >= 0


def test_order_reproduces_from_recorded_seed(planning: Path) -> None:
    _write_perfect_local_runs(planning)
    main(["score", "--planning-dir", str(planning)])
    data = json.loads((planning / "rating_key.json").read_text("utf-8"))
    assert data["shuffle_seed"] == SHUFFLE_SEED
    items = data["items"]
    canonical = sorted(
        items, key=lambda i: (items[i]["panel"], items[i]["planner"], items[i]["seed"])
    )
    random.Random(data["shuffle_seed"]).shuffle(canonical)
    sheet = (planning / "rating_sheet.md").read_text("utf-8")
    assert _item_ids(sheet) == canonical


def test_ids_and_ratings_survive_rerun(planning: Path) -> None:
    _write_perfect_local_runs(planning)
    main(["score", "--planning-dir", str(planning)])
    before = _key(planning)
    _rate_all(planning)
    main(["score", "--planning-dir", str(planning)])
    assert _key(planning) == before
    assert "Rating: sensible" in (planning / "rating_sheet.md").read_text("utf-8")


def test_missing_ratings_leave_decision_pending(planning: Path) -> None:
    _write_perfect_local_runs(planning)
    main(["score", "--planning-dir", str(planning)])
    assert "Decision: pending" in (planning / "results.md").read_text("utf-8")


def test_beats_excludes_ties(planning: Path) -> None:
    # Local runs that are exactly the template output tie on every panel.
    out = planning / "runs" / "local"
    out.mkdir(parents=True)
    for i in range(1, 6):
        pid = f"S{i}"
        h = template_hierarchy(load_panel(planning, pid))
        (out / f"{pid}_seed1.json").write_text(h.model_dump_json(), "utf-8")
    assert "Beats template on 0 of 5" in score_rated(planning)


def test_failed_pasted_response_is_reported_not_fatal(planning: Path) -> None:
    pasted = planning / "pasted"
    pasted.mkdir()
    (pasted / "S1.json").write_text("not json", "utf-8")
    results = score_rated(planning)
    assert "S1" in results and "invalid" in results.lower()


def test_off_panel_marker_is_scored_and_reported(planning: Path) -> None:
    panel = load_panel(planning, "S1")
    h = template_hierarchy(panel)
    pops = list(h.populations)
    victim = next(p for p in pops if p.kind == "cells")
    pops[pops.index(victim)] = victim.model_copy(
        update={"markers": {**victim.markers, "NOTAMARKER": "+"}}
    )
    out = planning / "runs" / "local"
    out.mkdir(parents=True)
    (out / "S1_seed1.json").write_text(
        h.model_copy(update={"populations": pops}).model_dump_json(), "utf-8"
    )
    results = score_rated(planning)
    row = next(ln for ln in results.splitlines() if ln.startswith("| S1 | local |"))
    assert "1/1" in row  # valid, not a failed seed
    assert "NOTAMARKER" in results
    assert "Failed runs" not in results


def test_unknown_parent_in_saved_run_is_still_failed(planning: Path) -> None:
    panel = load_panel(planning, "S1")
    h = template_hierarchy(panel)
    pops = list(h.populations)
    pops[1] = pops[1].model_copy(update={"parent": "Nowhere"})
    out = planning / "runs" / "local"
    out.mkdir(parents=True)
    (out / "S1_seed1.json").write_text(
        h.model_copy(update={"populations": pops}).model_dump_json(), "utf-8"
    )
    results = score_rated(planning)
    assert "Failed runs" in results and "unknown parent" in results
