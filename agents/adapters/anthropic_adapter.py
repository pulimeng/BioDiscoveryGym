"""Anthropic adapter — serves both Sonnet and Opus (differ only by model id).

Near pass-through: the neutral dialect IS Anthropic-shaped, so translation is trivial.
"""
from __future__ import annotations

from types import SimpleNamespace

from .base import Adapter, Block, Response, iter_blocks


class AnthropicAdapter(Adapter):
    provider = "anthropic"
    max_output_cap = 64000

    def __init__(self, api_key: str | None = None, **kw):
        super().__init__(api_key=api_key, **kw)
        import anthropic, httpx
        # max_retries: the SDK retries 429/5xx (including 529 overloaded_error) with exponential
        # backoff. The default of 2 is not enough for a sustained capacity window: on 2026-09-01
        # seven consecutive g3b episodes died on {'type': 'overloaded_error'} after the agent
        # loop's 3 attempts were exhausted, losing ~2h of a lane. The Gemini adapter already backs
        # off on 503/429 for exactly this reason; Anthropic had no equivalent, which made the two
        # providers fail differently under the same condition.
        # 8 retries of SDK backoff sits comfortably inside the 600s read timeout below.
        self._client = anthropic.Anthropic(
            timeout=httpx.Timeout(connect=30, read=600, write=30, pool=30),
            max_retries=8,
            **({"api_key": api_key} if api_key else {}))

    def _to_messages(self, messages: list[dict]) -> list[dict]:
        out = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, str):
                out.append({"role": msg["role"], "content": content})
                continue
            blocks = []
            for kind, obj in iter_blocks(content):
                if kind == "text":
                    blocks.append({"type": "text", "text": obj.text or ""})
                elif kind == "tool_use":
                    blocks.append({"type": "tool_use", "id": obj.id,
                                   "name": obj.name, "input": obj.input or {}})
                elif kind == "tool_result":
                    blocks.append(obj)  # already {"type":"tool_result","tool_use_id",...}
                # thinking blocks are dropped from the replayed history. Dropping ALL of them keeps
                # the preserved-thinking history check satisfied (removing every block is allowed);
                # it matches the ICLR ladder, where no provider saw its earlier reasoning.
            out.append({"role": msg["role"], "content": blocks})
        return out

    def create(self, *, model, system, messages, tools, max_tokens, thinking=None,
               effort=None) -> Response:
        kwargs = dict(model=model, system=system, tools=tools,
                      max_tokens=min(max_tokens, self.max_output_cap),
                      messages=self._to_messages(messages))
        # Current Claude models (Opus 5.5 / Sonnet 5.5 / Haiku 5.5) run adaptive thinking when
        # `thinking` is omitted, and reject `budget_tokens` and `{"type": "disabled"}` (Opus 5.5)
        # with a 400. Depth is set by effort instead.
        # display "summarized": current Claude models return EMPTY thinking text by default
        # ("omitted"); visibility only, the model thinks the same either way. Without it the trace
        # has no reasoning at all (found in the 2026-11-18 smoke run).
        kwargs["thinking"] = thinking or {"type": "adaptive", "display": "summarized"}
        # One tool call per turn (protocol R4): a delivery must be read before the next action.
        if tools:
            kwargs["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        if effort:
            kwargs["output_config"] = {"effort": effort}
        # No server-side `fallbacks`: a fallback silently answers with ANOTHER model mid-episode,
        # which would mix two models into one benchmark arm. Refusals stay visible instead.
        with self._client.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()

        content = []
        for b in msg.content:
            t = getattr(b, "type", None)
            if t == "text":
                content.append(Block(type="text", text=b.text))
            elif t == "tool_use":
                content.append(Block(type="tool_use", id=b.id, name=b.name, input=dict(b.input)))
            elif t in ("thinking", "redacted_thinking"):
                content.append(Block(type="thinking", thinking=getattr(b, "thinking", None)))
        u = getattr(msg, "usage", None)
        usage = SimpleNamespace(
            input_tokens=getattr(u, "input_tokens", None),
            output_tokens=getattr(u, "output_tokens", None))
        sd = getattr(msg, "stop_details", None)
        return Response(content=content, stop_reason=msg.stop_reason, usage=usage,
                        refusal_category=getattr(sd, "category", None) if sd else None)
