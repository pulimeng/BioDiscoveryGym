"""Render the prompt's TOOLS section from the tool schemas the agent is actually given.

One source of truth: an experimental condition that changes a schema (e.g. the observer-effect
answer_block level) changes the prompt text only through this rendering, never through
hand-written prompt edits. Deterministic: same schemas, same text.
"""
from __future__ import annotations

_ORDER = ("run_code", "record_observation", "record_milestone", "submit_discovery")
CORE_PROMPT = "core/agent_core.txt"


FREE_PROMPT = "core/agent_free.txt"   # free-form comparator: same task text and data, no structure


def compose_prompt(task, core: str = CORE_PROMPT) -> tuple[str, str]:
    """(template, name): the core prompt with the task adapter's sections merged in. The template
    still carries {placeholders} (str.format) and <<TOOLS>> (render_tools)."""
    from pathlib import Path
    import re
    root = Path(__file__).resolve().parent.parent / "prompts"
    tpl = (root / core).read_text()
    sections = task.prompt_sections()
    used = set(re.findall(r"<<TASK:(\w+)>>", tpl))
    missing = used - set(sections)
    if missing:
        raise ValueError(f"task {task.name} lacks prompt sections {sorted(missing)}")
    for k in used:
        tpl = tpl.replace(f"<<TASK:{k}>>", sections[k])
    return tpl, f"{core} + {task.prompt_task_file}"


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
