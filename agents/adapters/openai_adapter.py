"""OpenAI adapter (Responses API tool calling) — GPT and o-series.

Responses API, not Chat Completions, because only it returns the model's reasoning as text: with
`reasoning={"summary": "auto"}` each turn carries reasoning summaries, recorded like Claude's thinking
summaries (provider-written, a reading aid, not the structured record).

Translates the neutral (Anthropic-shaped) history into Responses input items:
  - assistant text            -> {"role": "assistant", "content": text}
  - assistant tool_use        -> {"type": "function_call", "call_id", "name", "arguments"}
  - a user turn's tool_result -> {"type": "function_call_output", "call_id", "output"}
  - user text                 -> {"role": "user", "content": text}
  - Anthropic tool schema     -> {"type": "function", "name", "description", "parameters"}
Reasoning items ARE replayed (unlike the Anthropic adapter, which drops earlier thinking): OpenAI's
docs say to pass back the reasoning items returned with function calls, and that without them "the
model may ... repeat earlier work". A GPT-6.2 Sol shakedown that dropped them looped on
record_observation (92 checkpoints, 5 analyses). With store=False each reasoning item carries
`encrypted_content`; the raw output items (reasoning + function_call) travel in Block.signature and
are sent back verbatim, in their original order.

Effort: GPT-6.2 Sol rejects "none" and its default is undocumented (its siblings default to medium,
and OpenAI recommends medium for new integrations), so it is set explicitly and recorded
(`reasoning_config`). Summaries may need OpenAI organization verification; if the org is not
verified they are simply absent.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from .base import Adapter, Block, Response, iter_blocks

# Models that take a `reasoning` parameter (the others reject it).
_REASONING_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")
REASONING_EFFORT = "medium"


def _raw(item) -> dict:
    d = item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else dict(vars(item))
    d.pop("status", None)
    return d


class OpenAIAdapter(Adapter):
    provider = "openai"
    max_output_cap = 32768   # agent requests 32k -> uniform across the ladder

    reasoning_config = {"effort": REASONING_EFFORT, "summary": "auto"}

    def __init__(self, api_key: str | None = None, **kw):
        super().__init__(api_key=api_key, **kw)
        import openai
        self._client = openai.OpenAI(**({"api_key": api_key} if api_key else {}))

    @staticmethod
    def _tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                 "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                 "strict": False}
                for t in tools]

    @staticmethod
    def _input(messages: list[dict]) -> list[dict]:
        out = []
        for msg in messages:
            role, content = msg["role"], msg["content"]
            if role == "assistant":
                text = "\n".join(obj.text for kind, obj in iter_blocks(content) if kind == "text" and obj.text)
                if text:
                    out.append({"role": "assistant", "content": text})
                for kind, obj in iter_blocks(content):
                    raw = getattr(obj, "signature", None)
                    if kind == "thinking" and isinstance(raw, dict) and raw.get("type") == "reasoning":
                        out.append(raw)                       # replayed verbatim (encrypted_content)
                    elif kind == "tool_use":
                        if isinstance(raw, dict) and raw.get("type") == "function_call":
                            out.append(raw)
                        else:
                            out.append({"type": "function_call", "call_id": obj.id, "name": obj.name,
                                        "arguments": json.dumps(obj.input or {})})
            else:  # user turn: may hold tool_results and/or text
                pending = []
                for kind, obj in iter_blocks(content):
                    if kind == "tool_result":
                        c = obj.get("content", "")
                        if isinstance(c, list):
                            c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
                        out.append({"type": "function_call_output", "call_id": obj.get("tool_use_id"),
                                    "output": str(c)})
                    elif kind == "text" and obj.text:
                        pending.append(obj.text)
                if pending:
                    out.append({"role": "user", "content": "\n".join(pending)})
        return out

    def create(self, *, model, system, messages, tools, max_tokens, thinking=None,
               effort=None) -> Response:  # effort: Anthropic-only; GPT stays at its default effort
        kw = dict(model=model, instructions=system, input=self._input(messages),
                  tools=self._tools(tools), tool_choice="auto",
                  parallel_tool_calls=False,                 # protocol R4: one tool call per turn
                  max_output_tokens=min(max_tokens, self.max_output_cap), store=False)
        if (model or "").lower().startswith(_REASONING_PREFIXES):
            kw["reasoning"] = dict(self.reasoning_config)
        resp = self._client.responses.create(**kw)
        content = []
        for item in resp.output or []:
            t = getattr(item, "type", None)
            if t == "reasoning":
                summ = "\n".join(getattr(s, "text", "") for s in (getattr(item, "summary", None) or []))
                content.append(Block(type="thinking", thinking=summ, signature=_raw(item)))
            elif t == "message":
                text = "".join(getattr(p, "text", "") or "" for p in (getattr(item, "content", None) or [])
                               if getattr(p, "type", "") == "output_text")
                if text:
                    content.append(Block(type="text", text=text))
            elif t == "function_call":
                try:
                    args = json.loads(item.arguments or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {}
                content.append(Block(type="tool_use", id=item.call_id, name=item.name, input=args,
                                     signature=_raw(item)))
        if any(b.type == "tool_use" for b in content):
            stop = "tool_use"
        elif getattr(resp, "status", None) == "incomplete" and \
                getattr(getattr(resp, "incomplete_details", None), "reason", "") == "max_output_tokens":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        u = getattr(resp, "usage", None)
        usage = SimpleNamespace(input_tokens=getattr(u, "input_tokens", None),
                                output_tokens=getattr(u, "output_tokens", None),
                                reasoning_tokens=getattr(getattr(u, "output_tokens_details", None),
                                                         "reasoning_tokens", None))
        return Response(content=content, stop_reason=stop, usage=usage)
