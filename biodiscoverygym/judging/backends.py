"""Judge backends: one method, `complete(system, user, schema) -> (text, meta)`.

Two backends cover nearly every model:
    openai_compatible   any OpenAI-style /chat/completions endpoint (institutional gateways, OpenAI,
                        DeepSeek, vLLM, Ollama, Together, ...)
    anthropic           Claude models via the Anthropic SDK

A judge is a small YAML file (configs/judges/*.yaml):

    name: qwen38-flash                 # optional; defaults to the file name
    backend: openai_compatible
    model: AI-Workstation/qwen3.8-flash
    base_url: https://...              # or base_url_env: SOME_ENV_VAR
    api_key_env: BIFROST_API_KEY       # keys only ever come from the environment
    structured_output: json_schema     # json_schema | json_object | none
    temperature: 0
    max_tokens: 16000
    timeout_s: 300

TLS verification is never disabled here (SSL_CERT_FILE / the system store apply).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class JudgeConfig:
    name: str
    backend: str
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    base_url_env: str | None = None
    structured_output: str = "json_schema"
    temperature: float | None = 0
    max_tokens: int = 8000
    timeout_s: float = 300
    extra: dict = field(default_factory=dict)      # passed through to the API call

    @classmethod
    def load(cls, path: str | Path) -> "JudgeConfig":
        d = yaml.safe_load(Path(path).read_text()) or {}
        d.setdefault("name", Path(path).stem)
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        cfg.extra.update(d)            # unknown keys are kept, not silently dropped
        if cfg.backend not in BACKENDS:
            raise ValueError(f"{path}: backend must be one of {sorted(BACKENDS)}")
        if cfg.structured_output not in ("json_schema", "json_object", "none"):
            raise ValueError(f"{path}: structured_output must be json_schema | json_object | none")
        return cfg

    def public(self) -> dict:
        """What goes into run manifests (never the key)."""
        return {k: v for k, v in self.__dict__.items() if k != "extra"} | {"extra": self.extra}


class Backend:
    def __init__(self, cfg: JudgeConfig):
        self.cfg = cfg

    def complete(self, system: str, user: str, schema: dict, schema_name: str) -> tuple[str, dict]:
        raise NotImplementedError


class OpenAICompatible(Backend):
    def __init__(self, cfg: JudgeConfig):
        super().__init__(cfg)
        import openai
        base_url = os.environ.get(cfg.base_url_env) if cfg.base_url_env else cfg.base_url
        key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
        if cfg.api_key_env and not key:
            raise RuntimeError(f"{cfg.name}: environment variable {cfg.api_key_env} is not set")
        self.client = openai.OpenAI(base_url=base_url, api_key=key or "none", timeout=cfg.timeout_s,
                                    max_retries=0)

    def complete(self, system, user, schema, schema_name):
        kw = dict(model=self.cfg.model, max_tokens=self.cfg.max_tokens,
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                  **self.cfg.extra)
        if self.cfg.temperature is not None:
            kw["temperature"] = self.cfg.temperature
        if self.cfg.structured_output == "json_schema":
            kw["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
        elif self.cfg.structured_output == "json_object":
            kw["response_format"] = {"type": "json_object"}
        t0 = time.time()
        r = self.client.chat.completions.create(**kw)
        ch = r.choices[0]
        u = getattr(r, "usage", None)
        meta = {"finish_reason": ch.finish_reason, "latency_s": round(time.time() - t0, 2),
                "input_tokens": getattr(u, "prompt_tokens", None),
                "output_tokens": getattr(u, "completion_tokens", None)}
        if ch.finish_reason == "length":
            raise RuntimeError("judge output truncated (finish_reason=length); raise max_tokens")
        return ch.message.content or "", meta


def _relax(schema, drop=("maxItems", "minItems")):
    """Copy of a JSON schema without keywords a provider's constrained decoder rejects. The runner
    still validates every answer against the FULL schema, so nothing is lost."""
    if isinstance(schema, dict):
        return {k: _relax(v, drop) for k, v in schema.items() if k not in drop}
    if isinstance(schema, list):
        return [_relax(v, drop) for v in schema]
    return schema


class Anthropic(Backend):
    def __init__(self, cfg: JudgeConfig):
        super().__init__(cfg)
        import anthropic
        key = os.environ.get(cfg.api_key_env or "ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=key, timeout=cfg.timeout_s, max_retries=0)

    def complete(self, system, user, schema, schema_name):
        kw = dict(model=self.cfg.model, max_tokens=self.cfg.max_tokens, system=system,
                  messages=[{"role": "user", "content": user}], **self.cfg.extra)
        if self.cfg.structured_output == "json_schema":
            # Anthropic structured outputs reject maxItems (tested 2026-11-18): send a relaxed copy.
            kw.setdefault("output_config", {})["format"] = {"type": "json_schema", "schema": _relax(schema)}
        t0 = time.time()
        with self.client.messages.stream(**kw) as s:
            msg = s.get_final_message()
        if msg.stop_reason == "refusal":
            raise RuntimeError(f"judge refused (stop_details={getattr(msg, 'stop_details', None)})")
        if msg.stop_reason == "max_tokens":
            raise RuntimeError("judge output truncated (max_tokens); raise max_tokens")
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        u = getattr(msg, "usage", None)
        return text, {"finish_reason": msg.stop_reason, "latency_s": round(time.time() - t0, 2),
                      "input_tokens": getattr(u, "input_tokens", None),
                      "output_tokens": getattr(u, "output_tokens", None)}


BACKENDS = {"openai_compatible": OpenAICompatible, "anthropic": Anthropic}


def make_backend(cfg: JudgeConfig) -> Backend:
    return BACKENDS[cfg.backend](cfg)
