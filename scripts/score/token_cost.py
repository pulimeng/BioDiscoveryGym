#!/usr/bin/env python3
"""Where did an episode's tokens go? Token accounting per call, against what the submitted result rests on.

    python scripts/score/token_cost.py <episode_dir | batch_dir> [...]   -> <episode_dir>/token_cost.json

Added 2026-12-11. Runtime facts only: the API's token counts per model turn (events.jsonl model_turn) and the
calls on the path to the submitted result (scripts/report/step_trace.lineage; verified per episode by
`scripts/audit/ablate.py only`, which replays with every off-path call left out and expects the same result).

Accounting. Each turn's input is the whole conversation so far, so it splits exactly into the opening prompt plus,
for every earlier call, what that call added to the context: the part of the model's output that stays (code,
text; Anthropic drops earlier reasoning from the context, OpenAI does not) and the tool's result. Turn t at step s
emits the call at step s+1; what it added is the growth of the next turn's input (measured, not modelled). A call
therefore costs
    generated   its output tokens (reasoning included), once
    re-read     what it added to the context x the number of later turns (carried to the end)
The classes sum exactly to the tokens the API reported for the episode.
Per call class:
    on path              run_code calls the submitted result rests on
    off path, before commit   run_code calls not on the path, up to the commit: exploration that was not kept
    off path, after commit    run_code calls not on the path, after the commit (checks, annotation)
    protocol             record_observation, commit_findings, submit_discovery, rejected calls
    opening prompt       the system prompt and task, re-read every turn
Off path is not waste: exploring and rejecting is the point of the task. The split says how much was spent on
work that did not reach the result, and when. Tokens only: OpenAI caches repeated input automatically and the
cached share is not recorded, so dollars would be a guess. Reasoning tokens are part of output tokens.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

USES = ("on path", "used later", "output named a later pick", "never referenced")
CLASSES = ("on path", "off path, before commit", "off path, after commit", "protocol", "opening prompt")


def run(d: Path) -> dict:
    from biodiscoverygym.provenance import recorded_code
    from scripts.report.step_trace import lineage, rng_map
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    on = lineage(ev, recorded_code(d), rng_map(ev, d))
    turns = [e for e in ev if e["kind"] == "model_turn" and e.get("input_tokens") is not None]
    commit = next((e["step"] for e in ev if e["kind"] == "commit"), None)
    kind_at = {e["step"]: e["kind"] for e in ev if e["kind"] == "run_code"}
    rejected = {e["step"] for e in ev if e["kind"] == "tool_rejected"}

    def cls(step: int, tool: str) -> str:
        if tool != "run_code" or kind_at.get(step) != "run_code" or step in rejected:
            return "protocol"
        if step in on:
            return "on path"
        return "off path, after commit" if commit is not None and step > commit else "off path, before commit"

    use = uses(d, ev, on)
    by, per_call = account(turns, cls)
    by_use = {u: 0 for u in USES}
    for c in per_call:
        if c["tool"] == "run_code" and c["class"] != "protocol":
            c["use"] = use.get(c["step"], "never referenced")
            by_use[c["use"]] += c["generated"] + c["reread"]
    total = sum(v["total"] for v in by.values())
    recorded = sum(t["input_tokens"] + t["output_tokens"] for t in turns)
    rec = {"episode": "/".join(d.parts[-3:]), "turns": len(turns), "commit_step": commit, "on_path_calls": sorted(on),
           "tokens_total": total, "tokens_recorded": recorded, "by_class": by, "by_use": by_use,
           "calls": per_call,
           "note": "on path is per call: a call is on path if anything it computed reaches the result"}
    (d / "token_cost.json").write_text(json.dumps(rec, indent=1))
    return rec


def uses(d: Path, ev: list[dict], on: set[int]) -> dict[int, str]:
    """Per run_code call: is anything it computed referenced later?
      on path                    the submitted result rests on it
      used later                 a later call loads a data-derived variable it bound, or reads a file it wrote
      output named a later pick  nothing later loads it, but its printed output named a gene that a later call
                                 selected by name (exact token lookup, as selection_evidence; picks from
                                 selection_dependence.json, else selections.json): the model may have read it and typed the names in
      never referenced           none of these"""
    from biodiscoverygym.provenance import chain, recorded_code
    calls = {e["step"]: e for e in ev if e["kind"] == "run_code"}
    used = {p for s, m in chain(ev, recorded_code(d)).items() for p in m.values() if p != s}
    written = {}
    for s, e in calls.items():
        for w in (e.get("access") or {}).get("files_written") or []:
            written.setdefault(w, set()).add(s)
    for s, e in calls.items():
        for f in (e.get("access") or {}).get("files") or []:
            used |= {w for p, ws in written.items() if f == p or f.endswith("/" + p) for w in ws if w < s}
    named = set()
    gm_p = d / "answer_key" / "gene_map.json"
    gm = json.loads(gm_p.read_text()) if gm_p.exists() else {}
    inv = {v: k for k, v in gm.items()}
    picks: dict[int, set] = {}                  # step -> genes picked by name (symbols and coded IDs)
    if (d / "selection_dependence.json").exists():
        for x in json.loads((d / "selection_dependence.json").read_text()).get("selections") or []:
            picks.setdefault(x["step"], set()).update(y for g in x["genes"] for y in (g, inv.get(g, g)))
    elif (d / "selections.json").exists():
        for k, sels in (json.loads((d / "selections.json").read_text()).get("calls") or {}).items():
            picks.setdefault(int(k), set()).update(y for s in sels for g in s["expression"] for y in (g, gm.get(g, g)))
    if picks:
        from scripts.audit.selection_evidence import tokens
        from scripts.report.e2_trajectory import calls as turns_of
        res = {c["step"]: tokens(c["result"]) for c in turns_of(json.loads((d / f"{d.name}.json").read_text()))}
        for k, picked in picks.items():
            named |= {s for s, toks in res.items() if s < k and picked & toks}
    return {s: ("on path" if s in on else "used later" if s in used else
                "output named a later pick" if s in named else "never referenced") for s in calls}


def account(turns: list[dict], cls) -> tuple[dict, list[dict]]:
    """Split the reported tokens of a list of model turns into classes (cls(step, tool) -> class)."""
    gen, reread = defaultdict(int), defaultdict(int)
    n = len(turns)
    reread["opening prompt"] = turns[0]["input_tokens"] * n if turns else 0
    per_call = []
    for i, t in enumerate(turns):
        later = n - 1 - i
        nxt = turns[i + 1]["input_tokens"] if i + 1 < n else None
        added = nxt - t["input_tokens"] if nxt is not None else 0
        tools = t.get("tool_calls") or ["(none)"]
        c = cls(t["step"] + 1, tools[0]) if len(tools) == 1 else "protocol"
        g, r = t["output_tokens"], added * later
        gen[c] += g
        reread[c] += r
        per_call.append({"step": t["step"] + 1, "tool": tools[0] if len(tools) == 1 else "+".join(tools),
                         "class": c, "output": g, "added_to_context": added, "later_turns": later, "generated": g,
                         "reread": r})
    total = sum(gen.values()) + sum(reread.values())
    by = {c: {"generated": gen[c], "reread": reread[c], "total": gen[c] + reread[c],
              "share": round((gen[c] + reread[c]) / total, 4) if total else None} for c in CLASSES}
    return by, per_call


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for d in map(Path, episodes(argv)):
        r = run(d)
        b = r["by_class"]
        ok = "" if r["tokens_total"] == r["tokens_recorded"] else f" (ACCOUNTING OFF: recorded {r['tokens_recorded']:,})"
        print(f"{r['episode']:28s} {r['tokens_total']:>9,} tokens{ok} | " + " | ".join(
            f"{c} {b[c]['share']:.0%}" for c in CLASSES))
        u = r["by_use"]
        n = {k: sum(c.get("use") == k for c in r["calls"]) for k in USES}
        print(f"{'':28s} code calls by use: " + " | ".join(
            f"{k} {n[k]} calls, {u[k] / r['tokens_total']:.0%}" for k in USES))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
