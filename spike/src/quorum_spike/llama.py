"""Planners: a local llama.cpp server and hand-pasted frontier responses."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from quorum_spike.prompt import render_prompt
from quorum_spike.schema import Hierarchy, Panel

DEFAULT_TEMPERATURE = 0.7
REQUEST_TIMEOUT_S = 900.0
MAX_TOKENS = 4096


class LlamaUnavailableError(Exception):
    """The llama.cpp server could not be used; the message names its URL."""

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(f"llama.cpp server at {url} is unavailable: {reason}")
        self.url = url


class InvalidPlanError(Exception):
    """A planner's output is not a valid hierarchy for the panel."""

    def __init__(self, messages: list[str]) -> None:
        super().__init__("; ".join(messages))
        self.messages = messages


def _schema_hash() -> str:
    schema = json.dumps(Hierarchy.model_json_schema(), sort_keys=True)
    return hashlib.sha256(schema.encode("utf-8")).hexdigest()


def _cache_key(prompt: str, model: str, seed: int, temperature: float) -> str:
    parts = [prompt, model, str(seed), repr(temperature), _schema_hash()]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def structural_problems(h: Hierarchy, panel: Panel) -> list[str]:
    """Problems that make a plan unusable. Off-panel markers are not among them: they are
    scored as invented markers (and cannot match any expert population)."""
    return [m for m in h.validate_against(panel) if not m.endswith("not in panel")]


def parse_plan(text: str, panel: Panel, source: str) -> Hierarchy:
    """Parse and validate model output. ``panel_id`` and ``source`` are overwritten."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise InvalidPlanError([f"response is not valid JSON: {e}"]) from e
    if not isinstance(data, dict):
        raise InvalidPlanError(["response JSON is not an object"])
    data["panel_id"] = panel.panel_id
    data["source"] = source
    try:
        h = Hierarchy.model_validate(data)
    except ValidationError as e:
        raise InvalidPlanError(
            [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]
        ) from e
    problems = structural_problems(h, panel)
    if problems:
        raise InvalidPlanError(problems)
    return h


def _request(
    client: httpx.Client, base_url: str, model: str, prompt: str, seed: int, temperature: float
) -> str:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "hierarchy", "schema": Hierarchy.model_json_schema()},
        },
    }
    try:
        resp = client.post(url, json=payload, timeout=REQUEST_TIMEOUT_S)
    except httpx.TransportError as e:
        raise LlamaUnavailableError(base_url, f"{type(e).__name__}: {e}") from e
    if resp.status_code != 200:
        raise LlamaUnavailableError(base_url, f"HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        return str(resp.json()["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise LlamaUnavailableError(base_url, f"unexpected response shape: {e!r}") from e


def plan_with_llama(
    panel: Panel,
    base_url: str,
    model: str,
    seed: int,
    cache_dir: Path,
    client: httpx.Client | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Hierarchy:
    prompt = render_prompt(panel)
    cache_file = cache_dir / f"{_cache_key(prompt, model, seed, temperature)}.txt"
    if cache_file.exists():
        content = cache_file.read_text("utf-8")
    else:
        if client is None:
            with httpx.Client() as own:
                content = _request(own, base_url, model, prompt, seed, temperature)
        else:
            content = _request(client, base_url, model, prompt, seed, temperature)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(content, "utf-8")
    return parse_plan(content, panel, f"local:{model}:seed{seed}")


def load_pasted(path: Path, panel: Panel) -> Hierarchy:
    """Load a hand-pasted frontier response (raw JSON or a fenced block)."""
    return parse_plan(path.read_text("utf-8"), panel, "frontier")
