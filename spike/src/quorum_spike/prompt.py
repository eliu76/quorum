"""Prompt for the planners. Carries panel facts and the output schema, never an answer."""

from __future__ import annotations

import json

from quorum_spike.schema import Hierarchy, Panel


def schema_json() -> str:
    return json.dumps(Hierarchy.model_json_schema(), indent=2)


def render_prompt(panel: Panel) -> str:
    channels = "\n".join(
        f"- {c.antigen or '(no antigen)'} | {c.fluorochrome or 'n/a'} | {c.role}"
        for c in panel.channels
    )
    return f"""You are an expert flow cytometrist. Design the gating hierarchy an expert would \
use to identify the immune cell populations that this panel can resolve.

## Panel {panel.panel_id}

- Species: {panel.species}
- Sample: {panel.tissue}
- Instrument type: {panel.instrument}

Channels (antigen | fluorochrome | role):
{channels}

## Task

Return one JSON object that follows the schema below. Rules:

- Set "panel_id" to "{panel.panel_id}". Set "source" to any short label.
- "populations" lists every gate. Each has a unique "name", a "parent" (null for a root, \
otherwise the exact name of an earlier population) and "markers".
- "markers" maps an antigen from the channel list above to one state: "+", "-", "lo" or "hi". \
Only the markers that define this gate relative to its parent go in it; the parent's markers \
are inherited. Never use an antigen that is not in the channel list.
- "kind" is "cells" for a gate defined by marker expression. Use "scatter", "singlets" or \
"viability" for gates that use no marker, with an empty "markers" object.
- Go as deep as the panel supports and no deeper.

## Output schema

{schema_json()}

Reply with the JSON object only.
"""
