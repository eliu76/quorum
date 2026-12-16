from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from quorum_spike.llama import (
    InvalidPlanError,
    LlamaUnavailableError,
    load_pasted,
    plan_with_llama,
)
from quorum_spike.prompt import render_prompt
from quorum_spike.schema import Hierarchy, Panel, normalize_antigen
from quorum_spike.template import template_hierarchy

PLANNING = Path(__file__).resolve().parents[1] / "planning"
PANEL_IDS = ["S1", "S2", "S3", "S4", "S5"]
BASE = "http://llama.test:8080"


def load_panel(pid: str) -> Panel:
    return Panel.model_validate_json((PLANNING / "panels" / f"{pid}.json").read_text("utf-8"))


def chat_body(content: str) -> dict[str, object]:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def valid_content(panel: Panel) -> str:
    # The model's panel_id/source are deliberately wrong: they must never be trusted.
    h = template_hierarchy(panel).model_copy(update={"panel_id": "WRONG", "source": "evil"})
    return h.model_dump_json()


def client_for(handler: object) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]


def test_plan_parses_valid_response(tmp_path: Path) -> None:
    panel = load_panel("S1")
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL(f"{BASE}/v1/chat/completions")
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=chat_body(valid_content(panel)))

    with client_for(handler) as client:
        h = plan_with_llama(panel, BASE, "qwen3.5-9b", 7, tmp_path, client=client)
    assert h.panel_id == "S1"
    assert h.source == "local:qwen3.5-9b:seed7"
    assert h.validate_against(panel) == []
    body = seen[0]
    assert body["seed"] == 7
    assert body["temperature"] == 0.7
    assert body["model"] == "qwen3.5-9b"
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "hierarchy", "schema": Hierarchy.model_json_schema()},
    }


def test_cache_hit_makes_no_request(tmp_path: Path) -> None:
    panel = load_panel("S1")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=chat_body(valid_content(panel)))

    with client_for(handler) as client:
        first = plan_with_llama(panel, BASE, "m", 1, tmp_path, client=client)
        second = plan_with_llama(panel, BASE, "m", 1, tmp_path, client=client)
        assert calls == 1
        assert first == second
        plan_with_llama(panel, BASE, "m", 2, tmp_path, client=client)  # other seed
        plan_with_llama(panel, BASE, "m", 1, tmp_path, client=client, temperature=0.2)
        assert calls == 3


def test_server_down_raises_named_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with client_for(handler) as client, pytest.raises(LlamaUnavailableError) as exc:
        plan_with_llama(load_panel("S1"), BASE, "m", 1, tmp_path, client=client)
    assert BASE in str(exc.value)


def test_http_error_status_is_unavailable(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="loading model")

    with client_for(handler) as client, pytest.raises(LlamaUnavailableError, match="503"):
        plan_with_llama(load_panel("S1"), BASE, "m", 1, tmp_path, client=client)


def test_invalid_hierarchy_raises_with_messages(tmp_path: Path) -> None:
    panel = load_panel("S1")
    bad = {
        "panel_id": "S1",
        "source": "x",
        "populations": [
            {"name": "A", "parent": "Nowhere", "markers": {"CD3": "+"}},
            {"name": "B", "parent": None, "markers": {"NOTAMARKER": "+"}},
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_body(json.dumps(bad)))

    with client_for(handler) as client, pytest.raises(InvalidPlanError) as exc:
        plan_with_llama(panel, BASE, "m", 1, tmp_path, client=client)
    joined = " ".join(exc.value.messages)
    assert "unknown parent 'Nowhere'" in joined
    assert "NOTAMARKER" not in joined  # off-panel markers are scored, not structural


def test_cyclic_hierarchy_is_rejected_not_looped(tmp_path: Path) -> None:
    panel = load_panel("S1")
    cyc = {
        "panel_id": "S1",
        "source": "x",
        "populations": [
            {"name": "A", "parent": "B", "markers": {}},
            {"name": "B", "parent": "A", "markers": {}},
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_body(json.dumps(cyc)))

    with client_for(handler) as client, pytest.raises(InvalidPlanError, match="cycle"):
        plan_with_llama(panel, BASE, "m", 1, tmp_path, client=client)


def test_non_json_content_is_invalid_plan(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_body("sorry, I cannot"))

    with client_for(handler) as client, pytest.raises(InvalidPlanError):
        plan_with_llama(load_panel("S1"), BASE, "m", 1, tmp_path, client=client)


def test_load_pasted_accepts_fenced_json_and_overwrites_identity(tmp_path: Path) -> None:
    panel = load_panel("S1")
    f = tmp_path / "S1.json"
    f.write_text("Here you go:\n```json\n" + valid_content(panel) + "\n```\n", "utf-8")
    h = load_pasted(f, panel)
    assert (h.panel_id, h.source) == ("S1", "frontier")


def test_load_pasted_rejects_invalid(tmp_path: Path) -> None:
    f = tmp_path / "S1.json"
    f.write_text(
        json.dumps({"populations": [{"name": "A", "parent": "Z", "markers": {}}]}), "utf-8"
    )
    with pytest.raises(InvalidPlanError, match="unknown parent"):
        load_pasted(f, load_panel("S1"))


def _contains_word(text: str, word: str) -> bool:
    pattern = r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text, re.IGNORECASE) is not None


@pytest.mark.parametrize("pid", PANEL_IDS)
def test_prompt_contains_no_answers(pid: str) -> None:
    panel = load_panel(pid)
    prompt = render_prompt(panel)
    answer = json.loads((PLANNING / "answers" / f"{pid}.json").read_text("utf-8"))
    # Words that are part of the output vocabulary (Population.kind values) are not answers.
    vocabulary = {"cells", "scatter", "singlets", "viability"}
    allowed = panel.markers() | vocabulary
    leaked = [
        p["name"]
        for p in answer["populations"]
        if len(p["name"]) >= 3
        and normalize_antigen(p["name"]) not in allowed
        and p["name"].lower() not in vocabulary
        and _contains_word(prompt, p["name"])
    ]
    assert leaked == []
    assert answer["source"] not in prompt
    for url in re.findall(r"https?://\S+", answer["source"]):
        assert url not in prompt
    assert "pmc.ncbi" not in prompt


@pytest.mark.parametrize("pid", PANEL_IDS)
def test_prompt_lists_panel_and_schema(pid: str) -> None:
    panel = load_panel(pid)
    prompt = render_prompt(panel)
    for c in panel.channels:
        if c.antigen:
            assert c.antigen in prompt
    assert json.dumps(Hierarchy.model_json_schema(), indent=2) in prompt
    assert f'"{pid}"' in prompt


def test_off_panel_marker_is_returned_not_rejected(tmp_path: Path) -> None:
    panel = load_panel("S1")
    h = template_hierarchy(panel)
    pops = [p.model_copy() for p in h.populations]
    pops[-1] = pops[-1].model_copy(update={"markers": {**pops[-1].markers, "NOTAMARKER": "+"}})
    content = h.model_copy(update={"populations": pops}).model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_body(content))

    with client_for(handler) as client:
        got = plan_with_llama(panel, BASE, "m", 1, tmp_path, client=client)
    assert "NOTAMARKER" in got.populations[-1].markers
