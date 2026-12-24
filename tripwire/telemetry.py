"""Sentry setup and gen_ai span helpers.

The agent loop uses no framework, so the spans are made here. They follow
Sentry's manual instrumentation guide for AI agents: one invoke_agent
span per episode, one chat span per model request and one execute_tool
span per tool call. The SDK also instruments the Anthropic and OpenAI
clients on its own. With both on, every request showed up as two chat
spans and all token totals doubled, so the automatic ones are off.
"""

import json
import os

import sentry_sdk
from sentry_sdk.integrations.anthropic import AnthropicIntegration
from sentry_sdk.integrations.httpx2 import Httpx2Integration
from sentry_sdk.integrations.openai import OpenAIIntegration
from sentry_sdk.integrations.stdlib import StdlibIntegration

MAX_PART_CHARS = 4000
MAX_MESSAGES = 40


def init(release, environment=None, dsn=None, transport=None):
    kwargs = {}
    if transport is not None:
        kwargs["transport"] = transport
    sentry_sdk.init(
        dsn=dsn or os.environ.get("SENTRY_DSN"),
        release=release,
        environment=environment or os.environ.get("TRIPWIRE_ENV", "experiment"),
        traces_sample_rate=1.0,
        disabled_integrations=[AnthropicIntegration(), Httpx2Integration(),
                               OpenAIIntegration(), StdlibIntegration()],
        _experiments={"agent_setup_complete": True},
        **kwargs,
    )


def start_span(name, attributes):
    return sentry_sdk.traces.start_span(name=name, attributes=_clean(attributes))


def _clean(attrs):
    out = {}
    for k, v in attrs.items():
        if v is None:
            continue
        if isinstance(v, (dict, list, tuple)) and not (
            isinstance(v, list) and all(isinstance(x, str) for x in v)
        ):
            v = json.dumps(v, ensure_ascii=False)
        out[k] = v
    return out


def _clip(text):
    if text is None:
        return ""
    text = str(text)
    if len(text) <= MAX_PART_CHARS:
        return text
    return text[:MAX_PART_CHARS] + f"... [{len(text) - MAX_PART_CHARS} more chars]"


def to_sentry_messages(messages):
    """OpenAI chat messages -> Sentry gen_ai message format (system excluded)."""
    out = []
    for m in messages[-MAX_MESSAGES:]:
        role = m.get("role")
        if role == "system":
            continue
        parts = []
        if m.get("reasoning"):
            parts.append({"type": "reasoning", "content": _clip(m["reasoning"])})
        if role == "tool":
            parts.append({"type": "tool_call_response", "id": m.get("tool_call_id"),
                          "response": _clip(m.get("content"))})
        elif m.get("content"):
            parts.append({"type": "text", "content": _clip(m["content"])})
        for tc in m.get("tool_calls") or []:
            parts.append({"type": "tool_call", "id": tc.get("id"),
                          "name": tc["function"]["name"],
                          "arguments": _clip(tc["function"].get("arguments"))})
        out.append({"role": role if role in ("user", "assistant", "tool") else "user", "parts": parts})
    return out


def mark_error(span, exc_type, message):
    span.status = "error"
    span.set_attribute("error.type", exc_type)
    span.set_attribute("sentry.status.message", _clip(message)[:500])
