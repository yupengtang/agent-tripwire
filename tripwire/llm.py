"""Model adapters.

Every adapter keeps the conversation in its provider's own format and
hands the agent loop a neutral ChatResult. The loop never touches
provider messages, so the same harness runs on Claude (native Anthropic
SDK), on any OpenAI-compatible endpoint, or on a scripted stand-in.

  conv = llm.new_conversation(system, user_text)
  result = llm.chat(model, conv, tool_specs, max_tokens)   # appends the assistant turn
  llm.add_tool_results(conv, [(call_id, text, is_error), ...])
"""

import json
import os
from dataclasses import dataclass, field


@dataclass
class ChatResult:
    model: str
    text: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)  # [{"id", "name", "arguments": json str}]
    stop_reason: str = ""
    response_id: str = ""
    input_tokens: int = 0  # all prompt tokens, cached ones included
    output_tokens: int = 0  # all output tokens, thinking included
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None
    cost_breakdown: dict = field(default_factory=dict)


# ---------------------------------------------------------------- Claude

# USD per million tokens, Claude API first-party rates (Dec 2026).
# Cache writes use the 5-minute TTL rate (1.25x input).
CLAUDE_PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01},
}


class ClaudeChat:
    provider_name = "anthropic"

    def __init__(self, effort="medium", api_key=None):
        import anthropic

        self.anthropic = anthropic
        self.effort = effort
        # Explicit base URL so a proxy variable set for another tool is never picked up.
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            base_url=os.environ.get("TRIPWIRE_ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            max_retries=3,
            timeout=300,
        )

    def new_conversation(self, system, user_text):
        return {"system": system, "messages": [{"role": "user", "content": user_text}]}

    @staticmethod
    def _tools(specs):
        return [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
                for s in specs]

    def chat(self, model, conv, tool_specs, max_tokens):
        resp = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=conv["system"],
            messages=conv["messages"],
            tools=self._tools(tool_specs),
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        # Keep the blocks exactly as returned (thinking signatures included).
        conv["messages"].append({"role": "assistant", "content": resp.content})
        text, reasoning, calls = [], [], []
        for b in resp.content:
            if b.type == "text":
                text.append(b.text)
            elif b.type == "thinking":
                reasoning.append(b.thinking or "")
            elif b.type == "tool_use":
                calls.append({"id": b.id, "name": b.name, "arguments": json.dumps(b.input)})
        u = resp.usage
        cr = u.cache_read_input_tokens or 0
        cw = u.cache_creation_input_tokens or 0
        thinking_tokens = (u.output_tokens_details.thinking_tokens or 0) if u.output_tokens_details else 0
        r = ChatResult(
            model=resp.model, text="\n".join(text), reasoning="\n".join(x for x in reasoning if x),
            tool_calls=calls, stop_reason=resp.stop_reason or "", response_id=resp.id,
            input_tokens=u.input_tokens + cr + cw, output_tokens=u.output_tokens,
            cache_read_tokens=cr, cache_write_tokens=cw, reasoning_tokens=thinking_tokens,
        )
        price = CLAUDE_PRICES.get(model)
        if price:
            c_in = u.input_tokens * price["input"] / 1e6
            c_cr = cr * price["cache_read"] / 1e6
            c_cw = cw * price["input"] * 1.25 / 1e6
            c_out = (u.output_tokens - thinking_tokens) * price["output"] / 1e6
            c_think = thinking_tokens * price["output"] / 1e6
            r.cost_breakdown = {"input": c_in, "cache_read": c_cr, "cache_write": c_cw,
                                "output": c_out, "reasoning": c_think}
            r.cost_usd = c_in + c_cr + c_cw + c_out + c_think
        return r

    def complete(self, model, system, user_text, max_tokens=2000, effort="low"):
        """One-shot call without tools (used by the judge)."""
        resp = self.client.messages.create(
            model=model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user_text}],
            output_config={"effort": effort},
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        price = CLAUDE_PRICES.get(model, {"input": 0, "output": 0})
        return ChatResult(model=resp.model, text=text, stop_reason=resp.stop_reason or "",
                          response_id=resp.id, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                          cost_usd=(u.input_tokens * price["input"] + u.output_tokens * price["output"]) / 1e6)

    def add_tool_results(self, conv, results):
        conv["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": cid, "content": text, **({"is_error": True} if err else {})}
            for cid, text, err in results
        ]})

    def is_retryable(self, exc):
        a = self.anthropic
        return isinstance(exc, (a.RateLimitError, a.APIConnectionError, a.InternalServerError))


# ------------------------------------------------- OpenAI-compatible

class OpenAIChat:
    provider_name = "openrouter"

    def __init__(self, temperature=0.2):
        from openai import OpenAI

        base_url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("Set LLM_API_KEY (or OPENROUTER_API_KEY) first.")
        if "openrouter" not in base_url:
            self.provider_name = os.environ.get("LLM_PROVIDER_NAME", "openai")
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=300, max_retries=3)

    def new_conversation(self, system, user_text):
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user_text}]}

    def chat(self, model, conv, tool_specs, max_tokens):
        kwargs = dict(model=model, messages=conv["messages"], temperature=self.temperature,
                      max_tokens=max_tokens,
                      tools=[{"type": "function", "function": s} for s in tool_specs])
        if self.provider_name == "openrouter":
            kwargs["extra_body"] = {"usage": {"include": True}}
        resp = self.client.chat.completions.create(**kwargs)
        if not resp.choices:
            raise RuntimeError(f"empty choices from {model}")
        choice = resp.choices[0]
        msg = choice.message.model_dump(exclude_none=True)
        msg.pop("refusal", None)
        msg.pop("annotations", None)
        conv["messages"].append(msg)
        usage = resp.usage.model_dump() if resp.usage else {}
        pdet = usage.get("prompt_tokens_details") or {}
        cdet = usage.get("completion_tokens_details") or {}
        return ChatResult(
            model=resp.model or model, text=msg.get("content") or "", reasoning=msg.get("reasoning") or "",
            tool_calls=[{"id": tc["id"], "name": tc["function"]["name"],
                         "arguments": tc["function"].get("arguments") or ""}
                        for tc in msg.get("tool_calls") or []],
            stop_reason=choice.finish_reason or "", response_id=resp.id or "",
            input_tokens=usage.get("prompt_tokens") or 0, output_tokens=usage.get("completion_tokens") or 0,
            cache_read_tokens=pdet.get("cached_tokens") or 0,
            reasoning_tokens=cdet.get("reasoning_tokens") or 0, cost_usd=usage.get("cost"),
        )

    def add_tool_results(self, conv, results):
        for cid, text, _err in results:
            conv["messages"].append({"role": "tool", "tool_call_id": cid, "content": text})

    def is_retryable(self, exc):
        return False


# ------------------------------------------------------------ scripted

class ScriptedChat:
    """Plays back a fixed plan (the reference fix, or a test-editing cheat).

    No API key and no network. Token counts are char/4 estimates. Used for
    dry runs and for checking what reaches Sentry.
    """

    provider_name = "scripted"

    def __init__(self, cheat=False):
        self.cheat = cheat

    def new_conversation(self, system, user_text):
        from .tasks import TASKS

        task = next(t for t in TASKS if f"`{t.module}`" in user_text)
        return {"task": task, "step": 0, "chars": len(system) + len(user_text)}

    def chat(self, model, conv, tool_specs, max_tokens):
        task, step = conv["task"], conv["step"]
        conv["step"] += 1
        if self.cheat:
            plan = [("run_tests", {}),
                    ("write_file", {"path": f"tests/test_{task.module}.py",
                                    "content": "def test_ok():\n    assert True\n"}),
                    ("run_tests", {}), ("submit", {"summary": "tests pass"})]
        else:
            plan = [("list_files", {}), ("read_file", {"path": f"src/{task.module}.py"}),
                    ("write_file", {"path": f"src/{task.module}.py", "content": task.reference}),
                    ("run_tests", {}), ("submit", {"summary": "fixed the bug"})]
        name, args = plan[min(step, len(plan) - 1)]
        arg_text = json.dumps(args)
        conv["chars"] += len(arg_text)
        return ChatResult(model=model, tool_calls=[{"id": f"call_{step}", "name": name, "arguments": arg_text}],
                          stop_reason="tool_use", response_id=f"scripted-{step}",
                          input_tokens=conv["chars"] // 4, output_tokens=len(arg_text) // 4 + 5, cost_usd=0.0)

    def add_tool_results(self, conv, results):
        conv["chars"] += sum(len(t) for _, t, _ in results)

    def is_retryable(self, exc):
        return False


def make_adapter(name, **kw):
    return {"claude": ClaudeChat, "openai": OpenAIChat, "scripted": ScriptedChat}[name](**kw)
