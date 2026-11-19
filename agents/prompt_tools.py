"""Render the prompt's TOOLS section from the tool schemas the agent is actually given.

One source of truth: an experimental condition that changes a schema (e.g. the observer-effect
answer_block level) changes the prompt text only through this rendering, never through
hand-written prompt edits. Deterministic: same schemas, same text.
"""
from __future__ import annotations

_ORDER = ("run_code", "record_observation", "record_milestone", "submit_discovery")


def _type(s: dict) -> str:
    t = s.get("type", "")
    if t == "array":
        return f"list of {s.get('items', {}).get('type', 'items')}"
    return t


def _field(name: str, s: dict, required: bool, indent: str) -> list[str]:
    bits = [_type(s), "required" if required else "optional"]
    line = f"{indent}- {name} ({', '.join(b for b in bits if b)})"
    if s.get("enum"):
        line += ": one of " + " | ".join(s["enum"])
        if s.get("description"):
            line += f". {s['description']}"
    elif s.get("description"):
        line += f": {s['description']}"
    out = [line]
    if s.get("type") == "object":
        req = set(s.get("required", []))
        for k, sub in s.get("properties", {}).items():
            out += _field(k, sub, k in req, indent + "    ")
    return out


def render_tools(tools: list[dict]) -> str:
    rank = {n: i for i, n in enumerate(_ORDER)}
    lines = []
    for tool in sorted(tools, key=lambda x: (rank.get(x["name"], len(_ORDER)), x["name"])):
        schema = tool.get("input_schema") or {}
        req = set(schema.get("required", []))
        lines.append(tool["name"])
        if tool.get("description"):
            lines.append(f"    {tool['description']}")
        for k, s in schema.get("properties", {}).items():
            lines += _field(k, s, k in req, "    ")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
