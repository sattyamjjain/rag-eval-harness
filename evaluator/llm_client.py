"""Provider abstraction for the single LLM review call.

The live path uses the Anthropic SDK with tool-use to enforce the output schema:
a forced ``tool_choice`` makes the model emit exactly the structured object we
asked for. Thinking is omitted so that forcing a tool is permitted on Opus 4.8.
When no API key is present, the caller falls back to a deterministic stub so the
pipeline always runs end-to-end.
"""
from __future__ import annotations

import os
import time
from typing import Optional

import config


def get_client():
    """Return an Anthropic client if a key is configured, else None."""
    key = os.getenv(config.API_KEY_ENV)
    if not key:
        return None
    try:
        import anthropic
    except ImportError:
        return None
    return anthropic.Anthropic(api_key=key)


def call_judge(
    client, system: str, user: str, tool_schema: dict
) -> tuple[Optional[dict], dict]:
    """Make one tool-use call; return (parsed_tool_input, meta).

    No sampling params are sent (removed on Opus 4.8). Reproducibility of the
    pipeline comes from caching this validated output, not from the call itself.
    """
    started = time.time()
    resp = client.messages.create(
        model=config.LLM_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        tools=[
            {
                "name": "submit_review",
                "description": "Return the structured comparative review for every query.",
                "input_schema": tool_schema,
            }
        ],
        tool_choice={"type": "tool", "name": "submit_review"},
    )
    latency_ms = int((time.time() - started) * 1000)
    data: Optional[dict] = None
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", "") == "submit_review":
            data = dict(block.input)
            break
    meta = {
        "model": config.LLM_MODEL,
        "latency_ms": latency_ms,
        "stop_reason": getattr(resp, "stop_reason", None),
        "usage": {
            "input_tokens": getattr(getattr(resp, "usage", None), "input_tokens", None),
            "output_tokens": getattr(getattr(resp, "usage", None), "output_tokens", None),
        },
    }
    return data, meta
