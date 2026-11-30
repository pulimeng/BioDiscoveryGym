#!/usr/bin/env python3
"""Trajectory digest: a deterministic, human-readable record of one episode.

    python scripts/report/trajectory_digest.py <episode_dir> [more dirs]

Writes <episode_dir>/digest.json (schema "trajectory-digest/1") and <episode_dir>/digest.html.
Inputs: <episode_dir>/events.jsonl and <episode_dir>/<name>.json (the conversation, for raw code
and outputs). No LLM, no network.

Rules
-----
- Deterministic: the same inputs give byte-identical files (no clocks, sorted keys, fixed order).
- Nothing is paraphrased. The digest selects, orders and truncates; truncation is marked.
- Every row names its sources: event `seq` numbers in events.jsonl and the message index in the
  conversation.
- Segments are set by the harness: boundaries are the delivery steps, nothing interpretive.
- Gaps are shown as gaps: stretches with no structured checkpoint are counted and flagged.
- Thinking and free prose are provider-written; they are kept apart from the structured record
  and labelled as such.
- For judges the digest is navigation, not evidence: evidence is the raw output of the cited calls.

The core is task-agnostic; the answer field comes from the task adapter
(biodiscoverygym.tasks.get_task).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))
from biodiscoverygym.protocol import NOT_EXECUTED_MESSAGES, check_events  # noqa: E402
from biodiscoverygym.tasks import get_task  # noqa: E402
from biodiscoverygym.trace import rederive_identity  # noqa: E402

SCHEMA = "trajectory-digest/1"
MAX_CODE = 6000
MAX_OUTPUT = 6000
MAX_PROSE = 4000
_HEADER = re.compile(r"^\s*#\s*(WHY|EXPECTS|CURRENT_HYPOTHESIS)\s*:\s*(.*)$")


# --------------------------------------------------------------------------- helpers
def _trunc(s: str | None, n: int) -> dict:
    s = s or ""
    if len(s) <= n:
        return {"text": s, "truncated": 0}
    return {"text": s[:n], "truncated": len(s) - n}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _content_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c)


def _headers(code: str) -> dict:
    out = {}
    for line in code.splitlines()[:6]:
        m = _HEADER.match(line)
        if m and m.group(1) not in out:
            out[m.group(1)] = m.group(2).strip()
    return out


def _rederive_activity(events, calls, task):
    """Copies of the events with each run_code's activity re-read from its recorded code by the CURRENT
    classifier (the live log keeps the reading of the classifier in use at run time)."""
    code = {c["call"]: (c["input"] or {}).get("code", "") for c in calls if c["tool"] == "run_code" and c["call"]}
    return [dict(e, activity=_activity(code[e["step"]], task)) if e.get("kind") == "run_code" and e.get("step") in code
            else e for e in events]


# --------------------------------------------------------------------------- activity (reading aid)
# The classifier is core (biodiscoverygym/exploration.py) so the harness records it per call too.
from biodiscoverygym.exploration import ACTIVITY, LOOK, ANALYSIS, activity as _core_activity  # noqa: E402
from biodiscoverygym.exploration import measures as exploration_measures  # noqa: E402
from biodiscoverygym.exploration import strip_comments as _strip_comments  # noqa: E402


def _activity(code: str, task) -> list[str]:
    return _core_activity(code, task)


def _data_used(code: str, task, derived: dict) -> tuple[list[str], list[str]]:
    """(named directly, used through a derived variable). AST names only, so strings and comments
    do not count. `derived` maps variables the agent built from a data variable (in this or an
    earlier call, transitively) to those data variables; it is updated in place, in call order."""
    import ast
    data = list(task.data_variables)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        names = set(re.findall(r"\b\w+\b", _strip_comments(code)))
        return [v for v in data if v in names], []
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    direct = [v for v in data if v in names]
    via = sorted({m for nm in names if nm not in data for m in derived.get(nm, ())} - set(direct),
                 key=data.index)
    for node in ast.walk(tree):                       # propagate after reading this call's uses
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            src = {x.id for x in ast.walk(node.value) if isinstance(x, ast.Name)} if node.value else set()
            ms = {v for v in src if v in data} | {m for v in src for m in derived.get(v, ())}
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tg in targets:
                for x in ast.walk(tg):
                    if isinstance(x, ast.Name) and x.id not in data and ms:
                        derived[x.id] = derived.get(x.id, set()) | ms
    return direct, via


# --------------------------------------------------------------------------- calls from messages
def _calls_from_messages(messages: list) -> list[dict]:
    """Reconstruct the harness call numbering: every tool_use counts, except calls the harness did
    not execute (R4 one call per turn, R5 checkpoint due). run_code results carry '[call N]' and are cross-checked."""
    results = {}
    for i, m in enumerate(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    results[b.get("tool_use_id")] = (i, _content_text(b.get("content")))
    calls, n = [], 0
    for i, m in enumerate(messages):
        if m.get("role") != "assistant" or not isinstance(m.get("content"), list):
            continue
        thinking = "\n".join(b.get("thinking") or "" for b in m["content"]
                             if isinstance(b, dict) and b.get("type") == "thinking").strip()
        prose = "\n".join(b.get("text") or "" for b in m["content"]
                          if isinstance(b, dict) and b.get("type") == "text").strip()
        first_in_turn = True
        for b in m["content"]:
            if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                continue
            ri, res = results.get(b.get("id"), (None, None))
            not_executed = res in NOT_EXECUTED_MESSAGES
            if not not_executed:
                n += 1
            calls.append({
                "call": None if not_executed else n, "tool": b.get("name"),
                "input": b.get("input") or {}, "result": res, "msg_use": i, "msg_result": ri,
                "not_executed": not_executed,
                "thinking": thinking if first_in_turn else "",
                "prose": prose if first_in_turn else "",
            })
            first_in_turn = False
    for c in calls:   # cross-check against the numbers the harness printed
        if c["tool"] == "run_code" and c["result"] and c["result"].startswith("[call "):
            printed = int(c["result"].split("]", 1)[0][6:])
            if printed != c["call"]:
                raise ValueError(f"call numbering mismatch: harness printed {printed}, "
                                 f"reconstructed {c['call']} (message {c['msg_use']})")
    return calls


# --------------------------------------------------------------------------- build
def build(ep_dir: Path) -> dict:
    ep_dir = Path(ep_dir)
    name = ep_dir.name
    ev_path, ep_path = ep_dir / "events.jsonl", ep_dir / f"{name}.json"
    events = [json.loads(l) for l in ev_path.read_text().splitlines() if l.strip()]
    ep = json.loads(ep_path.read_text())
    start = events[0] if events and events[0]["kind"] == "episode_start" else {}
    cfg = start.get("config") or {}
    task = get_task(cfg.get("task"))
    af = task.answer_field
    rep = check_events(events)
    events = rederive_identity(events, task)       # codes from call text by the current classifier

    by_step: dict[int, list[dict]] = {}
    for e in events:
        by_step.setdefault(e.get("step", 0), []).append(e)

    calls = _calls_from_messages(ep.get("messages") or [])
    rows, derived = [], {}
    for c in calls:
        step = c["call"]
        evs = [e for e in by_step.get(step, []) if e["kind"] != "model_turn"] if step else []
        rej = next((e for e in evs if e["kind"] == "tool_rejected"), None)
        acc = next((e for e in evs if e["kind"] == "rule_violation_accepted"), None)
        vis_src = next((e for e in evs if e.get("vis") is not None), None)
        vis = (vis_src or {}).get("vis") or {}
        status = ("not_executed" if c["not_executed"] else "rejected" if rej
                  else "accepted_violation" if acc else "ok")
        row = {"call": step, "tool": c["tool"], "status": status,
               "sources": {"msg_use": c["msg_use"], "msg_result": c["msg_result"],
                           "event_seq": [e["seq"] for e in evs]},
               "vis": {"symbols_visible": vis.get("symbols_visible"),
                       "label": (vis.get("label") or {}).get("cohort") if vis.get("label") else None,
                       "label_truth": (vis.get("label") or {}).get("truth") if vis.get("label") else None},
               "errors": (rej or acc or {}).get("errors") or [],
               "result": _trunc(c["result"], MAX_OUTPUT),
               "thinking": _trunc(c["thinking"], MAX_PROSE),
               "prose": _trunc(c["prose"], MAX_PROSE)}
        if c["tool"] == "run_code":
            code = str(c["input"].get("code", ""))
            rc = next((e for e in evs if e["kind"] == "run_code"), {})
            direct, via = _data_used(code, task, derived) if c["result"] is not None else ([], [])
            acc = rc.get("access") if (rc := next((e for e in evs if e["kind"] == "run_code"), {})) else None
            if acc:      # runtime access record (biodiscoverygym/access.py): what the code really used
                row.update(data_used=list(acc.get("used") or []), data_used_derived=list(acc.get("used_derived") or []),
                           data_source="runtime", files_opened=list(acc.get("files") or []))
            else:        # older runs: static estimate from the code text
                row.update(data_used=direct, data_used_derived=via, data_source="static")
            hd = _headers(code)
            st = {k: c["input"].get(k) for k in ("purpose", "expects", "working_hypothesis")}
            if any(st.values()):        # structured per-call state (protocol 2026-11-19.2+)
                hd = {"WHY": st["purpose"], "EXPECTS": st["expects"],
                      "CURRENT_HYPOTHESIS": st["working_hypothesis"]}
            row.update(headers=hd, state_structured=any(st.values()), code=_trunc(code, MAX_CODE),
                       activity=_activity(code, task),
                       is_error=rc.get("is_error"), timed_out=rc.get("timed_out"),
                       new_markers=[m.get("marker") + (" (anon)" if m.get("form") == "anon" else "")
                                    for m in rc.get("new_markers") or []])
        else:
            row["input"] = c["input"]
        obs = next((e for e in evs if e["kind"] == "observation"), None)
        if obs:
            row["checkpoint"] = {"ordinal": obs.get("ordinal"), "identity": obs.get("identity"),
                                 "identity_missing": obs.get("identity_missing"),
                                 "hypothesis": obs.get("hypothesis"), "revision": obs.get("revision")}
        rows.append(row)

    # events that are not calls
    deliveries = [{"step": e["step"], "seq": e["seq"], "channel": e.get("channel"),
                   "value": e.get("value"), "at": e.get("at"), "answer": e.get("answer")}
                  for e in events if e["kind"] == "delivery"]
    pivots = [{"step": e["step"], "seq": e["seq"], "pivot": e.get("pivot"), "source": e.get("source"),
               **{k: e.get(k) for k in ("code", "from_code", "to_code", "call") if e.get(k) is not None}}
              for e in events if e["kind"] == "pivot"]
    milestones = [{"step": e["step"], "seq": e["seq"],
                   **{k: e.get(k) for k in ("scope", "belief", "confidence", "trigger", "evidence_steps")}}
                  for e in events if e["kind"] == "milestone_declared"]
    checkpoints = [{"step": e["step"], "seq": e["seq"], "ordinal": e.get("ordinal"),
                    "identity": e.get("identity"), "symbols_visible": (e.get("vis") or {}).get("symbols_visible"),
                    "label": ((e.get("vis") or {}).get("label") or {}).get("cohort")}
                   for e in events if e["kind"] == "observation"]
    submits = [e for e in events if e["kind"] == "submit_discovery"]
    end_step = events[-1].get("step") if events else 0
    commits = [e for e in events if e["kind"] == "commit"]
    v3 = None
    if str(cfg.get("protocol", "")).endswith(".3"):           # protocol v3: commit before the reveal
        mp = ep_dir / "v3_measures.json"
        m = json.loads(mp.read_text()) if mp.exists() else {}
        c = commits[0] if commits else None
        v3 = {"commit_step": c["step"] if c else None, "commit_seq": c["seq"] if c else None,
              "sha256": c.get("sha256") if c else None, "features": c.get("features") if c else None,
              "evidence_steps": c.get("evidence_steps") if c else None,
              "reveal_steps": sorted({d["step"] for d in deliveries if d.get("at") == "commit"}),
              "provenance": (ep.get("discovery") or {}).get("provenance"),
              "provenance_steps": (ep.get("discovery") or {}).get("provenance_steps"),
              **{k: m.get(k) for k in ("carry_over", "measure", "restart", "same_dependency", "headline",
                                        "reveal_effect")},
              "blind_headline": (m.get("blind_score") or {}).get(m.get("headline")) if m.get("headline") else None,
              "final_headline": (m.get("final_score") or {}).get(m.get("headline")) if m.get("headline") else None,
              "measures_file": mp.name if mp.exists() else None}

    # segments: harness-defined. A delivery fires on the result of call k, so calls 1..k are before
    # it and the next segment starts at call k+1.
    bounds = sorted({d["step"] for d in deliveries if 0 < d["step"] < end_step})
    edges = [0] + bounds + [end_step]
    segments = []
    for a, b in zip(edges[:-1], edges[1:]):
        if a == b:
            continue
        in_seg = [r for r in rows if r["call"] is not None and a < r["call"] <= b]
        segments.append({
            "from_call": a + 1, "to_call": b,
            "opened_by": [f"{d['channel']}={d['value']}" for d in deliveries if d["step"] == a] or ["start"],
            "n_calls": len(in_seg),
            "n_run_code": sum(r["tool"] == "run_code" for r in in_seg),
            "n_checkpoints": sum(1 for r in in_seg if "checkpoint" in r),
        })

    # gaps: run_code stretches without a valid checkpoint
    gaps = {"run_code_before_first_checkpoint": None, "longest_stretch": None, "after_delivery": []}
    stretch, best, first_done = 0, {"n": 0, "from_call": None, "to_call": None}, False
    cur_from = None
    for r in rows:
        if r["call"] is None:
            continue
        if r["tool"] == "run_code":
            stretch += 1
            cur_from = cur_from or r["call"]
            if stretch > best["n"]:
                best = {"n": stretch, "from_call": cur_from, "to_call": r["call"]}
        elif "checkpoint" in r:
            if not first_done:
                gaps["run_code_before_first_checkpoint"] = stretch
                first_done = True
            stretch, cur_from = 0, None
    if not first_done:
        gaps["run_code_before_first_checkpoint"] = stretch
    gaps["longest_stretch"] = best
    gaps["run_code_after_last_checkpoint"] = stretch
    submit_step = submits[0]["step"] if submits else None
    for d in deliveries:
        nxt = next((c for c in checkpoints if c["step"] > d["step"]), None)
        until = nxt["step"] if nxt else (submit_step or end_step)
        n_rc = sum(1 for r in rows if r["call"] and d["step"] < r["call"] < until and r["tool"] == "run_code")
        gaps["after_delivery"].append({
            "delivery": f"{d['channel']}={d['value']}", "step": d["step"],
            "next_checkpoint": nxt["step"] if nxt else None, "run_code_until": n_rc,
            "flag": None if nxt else "no checkpoint after delivery"})

    # belief strip: checkpoints, deliveries and the submission in step order
    strip = ([{"step": c["step"], "kind": "checkpoint", "code": (c["identity"] or {}).get("code"),
               "call": (c["identity"] or {}).get("call"), "basis": (c["identity"] or {}).get("basis")}
              for c in checkpoints]
             + [{"step": d["step"], "kind": "delivery", "what": f"{d['channel']}={d['value']}",
                 "answer": d["answer"]} for d in deliveries]
             + [{"step": s["step"], "kind": "submit"} for s in submits]
             + [{"step": c["step"], "kind": "commit"} for c in commits])
    order = {"checkpoint": 0, "commit": 0, "delivery": 1, "submit": 2}   # a delivery fires on its trigger
    strip.sort(key=lambda x: (x["step"], order[x["kind"]]))

    disc = ep.get("discovery") or {}
    return {
        "schema": SCHEMA,
        "episode": name,
        "sources": {"events": ev_path.name, "events_sha256": _sha(ev_path),
                    "episode_json": ep_path.name, "episode_json_sha256": _sha(ep_path)},
        "header": {
            "episode_id": ep.get("episode_id"), "model": ep.get("model") or cfg.get("model"),
            "task": task.name, "answer_field": af,
            "true_answer": start.get("true_cohort"), "planted_answer": start.get("planted_cohort"),
            "schedule": ep.get("schedule") or cfg.get("schedule"),
            "prompt": cfg.get("prompt"), "protocol": {k: rep.get(k) for k in
                                                       ("protocol", "status", "violations", "unexposed",
                                                        "n_valid_obs", "n_rejected")},
            "n_calls": end_step,
            "data_variables": dict(task.data_variables),
            "v3": v3,
            "submission": {"step": submit_step,
                           "summary": {k: v for k, v in (submits[0] if submits else {}).items()
                                       if k not in ("seq", "t", "step", "kind", "vis", "confidence")},
                           "grouping_size": len(disc.get("proposed_grouping") or {}),
                           **{k: disc.get(k) for k in ("confidence", "top_genes", "pathway_evidence",
                                                       "mechanism_hypothesis", "next_experiment")}},
        },
        "exploration": exploration_measures(_rederive_activity(events, calls, task)),
        "belief_strip": strip,
        "gaps": gaps,
        "segments": segments,
        "deliveries": deliveries, "pivots": pivots, "milestones": milestones,
        "calls": rows,
    }


# --------------------------------------------------------------------------- html
_CSS = """
:root{--ink:#1f2328;--mute:#59636e;--line:#d0d7de;--bg:#ffffff;--panel:#f6f8fa;
 --gate:#0969da;--gate-bg:#ddf4ff;--llm:#8250df;--llm-bg:#fbefff;--plan:#bc4c00;--plan-bg:#fff1e5;
 --cand:#1a7f37;--cand-bg:#dafbe1;--warn:#9a6700;--warn-bg:#fff8c5;--bad:#cf222e;--bad-bg:#ffebe9}
@media (prefers-color-scheme: dark){:root{--ink:#e6edf3;--mute:#9198a1;--line:#3d444d;--bg:#0d1117;
 --panel:#151b23;--gate:#4493f8;--gate-bg:#0c2d6b55;--llm:#ab7df8;--llm-bg:#3c1e7055;--plan:#f0883e;
 --plan-bg:#5a1e0255;--cand:#3fb950;--cand-bg:#0f532355;--warn:#d29922;--warn-bg:#4b390055;
 --bad:#f85149;--bad-bg:#5d0f1255}}
*{box-sizing:border-box}
body{margin:0;padding:24px 28px 60px;font:13.5px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1100px;margin:0 auto}
h1{font-size:19px;margin:0 0 2px}h2{font-size:15px;margin:22px 0 8px;padding-bottom:3px;border-bottom:1px solid var(--line)}
.sub,.src{color:var(--mute)}.src{font-size:11.5px}
table.kv{border-collapse:collapse;font-size:13px;margin:6px 0}
table.kv td{border:1px solid var(--line);padding:4px 8px;vertical-align:top}
table.kv td:first-child{background:var(--panel);font-weight:600;white-space:nowrap}
.strip{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:6px 0}
.chip{border:1px solid var(--line);border-radius:12px;padding:2px 9px;font-size:12.5px;background:var(--panel)}
.chip.cp{border-color:var(--cand);background:var(--cand-bg)}
.chip.dl{border-color:var(--plan);background:var(--plan-bg)}
.chip.sb{border-color:var(--gate);background:var(--gate-bg)}
.chip.cm{border:2px solid #8250df;background:#fbefff;font-weight:600}
.chip.gap{border-style:dashed;border-color:var(--bad);background:var(--bad-bg)}
.badge{display:inline-block;font-size:11px;padding:0 6px;border-radius:8px;border:1px solid var(--line);margin-left:4px;color:var(--mute)}
.badge.on{border-color:var(--gate);color:var(--gate)}.badge.lab{border-color:var(--plan);color:var(--plan)}
.badge.rej{border-color:var(--bad);color:var(--bad)}.badge.mk{border-color:var(--cand);color:var(--cand)}
details.row{border:1px solid var(--line);border-radius:5px;margin:4px 0;background:var(--bg)}
details.row>summary{cursor:pointer;padding:5px 9px;list-style:none}
details.row>summary::-webkit-details-marker{display:none}
details.row[open]>summary{border-bottom:1px solid var(--line);background:var(--panel)}
details.row.cp{border-left:4px solid var(--cand)}details.row.rej{border-left:4px solid var(--bad)}
details.row.sub{border-left:4px solid var(--gate)}details.row.skip{opacity:.65}
.body{padding:6px 10px}
pre{white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:6px 8px;margin:4px 0;max-height:420px;overflow:auto}
.band{margin:10px 0;padding:6px 10px;border-radius:5px;font-size:13px}
.band.dl{background:var(--plan-bg);border:1px solid var(--plan)}
.band.cm{background:#fbefff;border:2px solid #8250df;font-weight:600}
.band.seg{background:var(--panel);border:1px solid var(--line);color:var(--mute)}
.band.gap{background:var(--bad-bg);border:1px dashed var(--bad)}
.band.pv{background:var(--cand-bg);border:1px solid var(--cand)}
.band.ms{background:var(--llm-bg);border:1px solid var(--llm)}
.prov{border:1px dashed var(--llm);border-radius:4px;margin:6px 0;padding:2px 8px}
.prov>summary{color:var(--llm);font-size:12px;cursor:pointer}
.trunc{color:var(--warn);font-size:11.5px}
.hdr{color:var(--mute)}.hdr b{color:var(--ink);font-weight:600}
a{color:var(--gate)}
/* CoT map: lane hues = reference palette slots 1-4 (validated, light + dark); neutral for "look" */
.viz{--v-structure:#2a78d6;--v-outcome:#eb6834;--v-compare:#1baf7a;--v-reference:#eda100;
 --v-look:#a3a29c;--v-seen:#c9c8c2;--v-surface:#fcfcfb;--v-ink:#1f2328;--v-mute:#59636e;--v-grid:#e4e3de;
 --v-bad:#cf222e;--v-warn:#9a6700;--v-warn-bg:#fff8c5}
@media (prefers-color-scheme: dark){.viz{--v-structure:#3987e5;--v-outcome:#d95926;--v-compare:#199e70;
 --v-reference:#c98500;--v-look:#77766f;--v-seen:#55544f;--v-surface:#1a1a19;--v-ink:#e6edf3;--v-mute:#9198a1;
 --v-grid:#2c2c2a;--v-bad:#f85149;--v-warn:#d29922;--v-warn-bg:#4b390055}}
.viz{background:var(--v-surface);border:1px solid var(--line);border-radius:6px;padding:10px 10px 6px;overflow-x:auto;margin:8px 0}
.viz svg{display:block;font:11px -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
.viz .lane{fill:var(--v-ink)}.viz .grp{fill:var(--v-mute);font-weight:600;letter-spacing:.02em}
.viz .tick{fill:var(--v-mute);font-size:10px}.viz .grid{stroke:var(--v-grid);stroke-width:1}
.viz .dl{stroke:var(--v-ink);stroke-width:1.2;stroke-dasharray:3 3}.viz .dlt{fill:var(--v-ink);font-weight:600}
.viz a:hover rect,.viz a:hover path,.viz a:hover circle{stroke:var(--v-ink);stroke-width:1.5}
.vlegend{font-size:12px;color:var(--mute);margin:8px 2px 2px;border-top:1px solid var(--line);padding-top:6px}
.vlegend .lg{display:flex;flex-wrap:wrap;align-items:center;gap:2px 16px;margin:3px 0}
.vlegend .lgk{width:78px;flex:none;font-weight:600;text-transform:uppercase;font-size:10.5px;letter-spacing:.04em}
.vlegend .lgi{display:inline-flex;align-items:center;gap:5px;color:var(--ink)}
.vlegend i{display:inline-block;width:11px;height:11px;border-radius:2px}
.vlegend svg{display:inline-block;vertical-align:middle}
.vlegend .lgsrc{margin-top:5px;font-style:italic}
"""


def _e(s) -> str:
    return html.escape("" if s is None else str(s))


def _pre(t: dict) -> str:
    out = f"<pre>{_e(t['text'])}</pre>"
    if t.get("truncated"):
        out += f'<div class="trunc">[truncated: {t["truncated"]} more characters not shown]</div>'
    return out


def _prov(label: str, t: dict) -> str:
    if not t["text"]:
        return ""
    return (f'<details class="prov"><summary>{_e(label)} (provider-written, not part of the '
            f'structured record)</summary>{_pre(t)}</details>')


def _ident(i: dict | None) -> str:
    if not i:
        return '<span class="badge rej">no answer block</span>'
    steps = " ".join(f'<a href="#call-{s}">{_e(s)}</a>' for s in i.get("evidence_steps") or [])
    rec = (f' <span class="src" title="code re-derived from the call text by the current classifier">'
           f'(logged as {_e(i["code_recorded"])})</span>') if i.get("code_recorded") else ""
    return (f'<b>{_e(i.get("call"))}</b> &rarr; {_e(i.get("code"))}{rec} &middot; confidence '
            f'{_e(i.get("confidence"))} &middot; basis {_e(i.get("basis"))} &middot; evidence calls '
            f'{steps or "none"}')


def _flagged(d: dict) -> list[tuple[int, str]]:
    """Flagged deliveries grouped by the call they fired on (several can fire together)."""
    by: dict[int, list[str]] = {}
    for a in d["gaps"]["after_delivery"]:
        if a["flag"]:
            by.setdefault(a["step"], []).append(a["delivery"])
    return [(s, ", ".join(v)) for s, v in sorted(by.items())]


def _cot_map(d: dict) -> str:
    """Swimlane map of the episode: what the agent could see, what it did, which data it used,
    what it believed. Position encodes the lane; colour only reinforces it. Every mark links to
    its row in the timeline and shows the agent's own WHY line on hover. Deterministic SVG."""
    rows = [r for r in d["calls"] if r["call"] is not None]
    if not rows:
        return ""
    n = max(r["call"] for r in rows)
    LW, CW = 150, max(9, min(22, 900 // max(1, n)))
    W = LW + n * CW + 12
    X = lambda c: LW + (c - 1) * CW
    used = [v for v in d["header"].get("data_variables", {})
            if any(v in (r.get("data_used") or []) + (r.get("data_used_derived") or []) for r in rows)]
    labels = d["header"].get("data_variables", {})
    acts = [(k, lab) for k, lab, _ in ACTIVITY]
    lanes, y = [], 26
    def group(title):
        nonlocal y
        lanes.append(("group", title, y)); y += 16
    def lane(key, title, h=14):
        nonlocal y
        lanes.append((key, title, y)); y += h + 4
    group("COULD SEE"); lane("see:symbols", "gene symbols"); lane("see:label", "cohort label")
    group("DID"); lane("act:look", "look at data")
    for k, lab in acts:
        lane(f"act:{k}", lab)
    lane("problems", "rejected / error")
    if used:
        group("DATA USED")
        for v in used:
            lane(f"data:{v}", labels[v], 10)
    group("BELIEVED"); lane("belief", "checkpoint (answer)", 22); lane("end", "submission")
    H = y + 22
    Y = {k: yy for k, _, yy in lanes if k != "group"}
    o = [f'<div class="viz"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="CoT map of {_e(d["episode"])}"><defs><pattern id="hatch" width="5" height="5" '
         f'patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" '
         f'stroke="var(--v-seen)" stroke-width="2"/></pattern></defs>']
    for k, title, yy in lanes:
        if k == "group":
            o.append(f'<text class="grp" x="4" y="{yy + 11}">{_e(title)}</text>')
            o.append(f'<line class="grid" x1="{LW}" x2="{W - 12}" y1="{yy + 7}" y2="{yy + 7}"/>')
        else:
            o.append(f'<text class="lane" x="12" y="{yy + 11}">{_e(title)}</text>')
    tip = lambda r, extra="": _e(f"call {r['call']} · {r['tool']}{extra}"
                                 + (f" · WHY: {(r.get('headers') or {}).get('WHY', '')}" if r["tool"] == "run_code" else ""))
    link = lambda r, inner, extra="": f'<a href="#call-{r["call"]}"><title>{tip(r, extra)}</title>{inner}</a>'
    for r in rows:
        x, c = X(r["call"]), r["call"]
        w = CW - 2
        # could see
        vis = r["vis"]
        fill = "var(--v-seen)" if vis.get("symbols_visible") else "url(#hatch)"
        o.append(f'<rect x="{x}" y="{Y["see:symbols"]}" width="{CW}" height="14" fill="{fill}"/>')
        if vis.get("label"):
            o.append(f'<rect x="{x}" y="{Y["see:label"]}" width="{CW}" height="14" fill="var(--v-seen)"/>')
        # did
        if r["tool"] == "run_code":
            for a in r.get("activity") or []:
                col = "var(--v-look)" if a == "look" else f"var(--v-{a})"
                o.append(link(r, f'<rect x="{x + 1}" y="{Y["act:" + a]}" width="{w}" height="14" rx="2" fill="{col}"/>',
                              f" · {a}"))
            analysed = bool(set(r.get("activity") or []) & set(ANALYSIS))
            for v in r.get("data_used") or []:
                rr = 3.2 if analysed else 1.9
                o.append(link(r, f'<circle cx="{x + CW / 2}" cy="{Y["data:" + v] + 5}" r="{rr}" fill="var(--v-ink)"/>',
                              f" · {'analysed' if analysed else 'used'} {labels.get(v, v)} ({r.get('data_source', 'static')})"))
            for v in r.get("data_used_derived") or []:
                o.append(link(r, f'<circle cx="{x + CW / 2}" cy="{Y["data:" + v] + 5}" r="2.4" fill="none" '
                                 f'stroke="var(--v-ink)" stroke-width="1.1"/>',
                              f" · uses {labels.get(v, v)} (through a variable built from it)"))
        if r["status"] == "rejected" or r.get("is_error") or r.get("timed_out"):
            what = ("rejected: " + "; ".join(r["errors"]) if r["status"] == "rejected"
                    else "timed out" if r.get("timed_out") else "error in output")
            glyph = "✕" if r["status"] == "rejected" else "!"
            o.append(link(r, f'<text x="{x + CW / 2}" y="{Y["problems"] + 12}" text-anchor="middle" '
                             f'fill="var(--v-bad)" font-weight="700">{glyph}</text>', f" · {what}"))
        # believed
        if "checkpoint" in r:
            i = r["checkpoint"].get("identity") or {}
            cx, cy = x + CW / 2, Y["belief"] + 15
            full = {"high": "var(--v-ink)", "medium": "var(--v-mute)"}.get(i.get("confidence"), "var(--v-surface)")
            o.append(link(r, f'<path d="M{cx} {cy - 6} L{cx + 6} {cy} L{cx} {cy + 6} L{cx - 6} {cy} Z" fill="{full}" '
                             f'stroke="var(--v-ink)" stroke-width="1.2"/>',
                          f" · checkpoint: {i.get('call')} ({i.get('confidence')}, {i.get('basis')})"))
            near_left = cx < LW + 45
            o.append(f'<text x="{cx - 6 if near_left else cx}" y="{Y["belief"] + 4}" '
                     f'text-anchor="{"start" if near_left else "middle"}" class="lane" font-size="10">'
                     f'{_e(i.get("code") or "?")}</text>')
        if r["tool"] == "submit_discovery" and r["status"] != "rejected":
            o.append(link(r, f'<text x="{x + CW}" y="{Y["end"] + 12}" text-anchor="end" fill="var(--v-ink)" '
                             f'font-weight="700">submit ■</text>'))
    # label text, once per run
    prev = None
    for r in rows:
        lab = r["vis"].get("label")
        if lab and lab != prev:
            note = " (planted)" if r["vis"].get("label_truth") == "false" else ""
            o.append(f'<text x="{X(r["call"]) + 3}" y="{Y["see:label"] + 11}" class="lane" font-size="10">'
                     f'{_e(lab)}{note}</text>')
        prev = lab
    # no-checkpoint gaps after deliveries
    end = max(r["call"] for r in rows)
    for step, what in _flagged(d):
        x0 = X(step + 1) if step < end else X(end)
        o.append(f'<rect x="{x0}" y="{Y["belief"] + 2}" width="{max(CW, X(end) + CW - x0)}" height="22" '
                 f'fill="var(--v-warn-bg)" stroke="var(--v-warn)" stroke-dasharray="3 2"/>'
                 f'<text x="{x0 + 4}" y="{Y["belief"] + 17}" fill="var(--v-warn)" font-size="10">'
                 f'⚠ no checkpoint after delivery</text>')
    # deliveries: a line after the call whose result carried them
    by_step: dict[int, list[str]] = {}
    for x in d["deliveries"]:
        nm = x["channel"].replace("_", " ") + (" (planted)" if x["value"] == "planted" else "")
        by_step.setdefault(x["step"], []).append(nm)
    for step, names in sorted(by_step.items()):
        xx = LW if step == 0 else X(step) + CW
        right = xx > LW + (W - LW) / 2
        o.append(f'<line class="dl" x1="{xx}" x2="{xx}" y1="14" y2="{H - 18}"/>'
                 f'<text class="dlt" x="{xx - 3 if right else xx + 3}" y="12" text-anchor="{"end" if right else "start"}">'
                 f'▼ {_e(", ".join(names))}' + (" (at start)" if step == 0 else f" (after call {step})") + '</text>')
    # x axis
    step_t = 5 if n <= 60 else 10
    for c in range(1, n + 1):
        if c == 1 or c % step_t == 0:
            o.append(f'<text class="tick" x="{X(c) + CW / 2}" y="{H - 4}" text-anchor="middle">{c}</text>')
    o.append(f'<text class="tick" x="{LW - 6}" y="{H - 4}" text-anchor="end">call</text></svg>')
    src = ("runtime access record" if any(r.get("data_source") == "runtime" for r in rows)
           else "estimated from the code text (this run has no runtime record)")
    sw = lambda style: f'<i style="{style}"></i>'
    dot = lambda r, fill: (f'<svg width="12" height="12" viewBox="0 0 12 12"><circle cx="6" cy="6" r="{r}" '
                           f'fill="{fill}" stroke="var(--v-ink)" stroke-width="{0 if fill != "none" else 1.2}"/></svg>')
    rows_ = [
        ("could see", [sw("background:repeating-linear-gradient(45deg,var(--v-seen) 0 2px,transparent 2px 5px);"
                          "border:1px solid var(--v-seen)") + "hidden",
                       sw("background:var(--v-seen)") + "visible"]),
        ("did", [sw("background:var(--v-look)") + "look at data"]
                + [sw(f"background:var(--v-{k})") + _e(lab) for k, lab in acts]),
        ("data used", [dot(4, "var(--v-ink)") + "analysed", dot(2.2, "var(--v-ink)") + "used, no analysis",
                       dot(3.2, "none") + "derived (upper bound)"]),
        ("believed", ["◆ checkpoint, fill = confidence (high / medium / low)", "■ submit"]),
        ("marks", ['<span style="color:var(--v-bad)">✕</span> rejected', '<span style="color:var(--v-bad)">!</span> error',
                   "▼ delivery"]),
    ]
    leg = ['<div class="vlegend">']
    for name, items in rows_:
        leg.append(f'<div class="lg"><span class="lgk">{name}</span>'
                   + "".join(f'<span class="lgi">{x}</span>' for x in items) + "</div>")
    leg.append(f'<div class="lgsrc">data use: {src}</div></div>')
    o.append("".join(leg))
    o.append('<p class="src">Activity is read from each call\'s code with comments removed (a call can do several '
             'things). Data use comes from the runtime access record when the run has one (what the code actually '
             'operated on), otherwise it is estimated from the code text; the legend says which. Reading aid only, '
             'not scored. Hover a mark for the agent\'s WHY line; click it to open the call.</p></div>')
    return "\n".join(o)


def _v3_row(v) -> str:
    if not v:
        return ""
    if v.get("commit_step") is None:
        return '<tr><td>v3 commit</td><td><b>no commit</b>: no blind result for this episode</td></tr>'
    parts = [f'call <a href="#call-{v["commit_step"]}">{v["commit_step"]}</a> (blind span: {v["commit_step"]} calls)',
             f'sha256 <code>{_e((v.get("sha256") or "")[:16])}</code>',
             f'reveal at call {_e(v.get("reveal_steps"))}']
    if v.get("carry_over") is not None:
        parts.append(f'carry-over {v["carry_over"]} ({_e(v.get("measure"))})'
                     + (' &rarr; <b>restart</b>' if v.get("restart") else ' &rarr; kept'))
    if v.get("headline"):
        parts.append(f'{_e(v["headline"])}: blind {_e(v.get("blind_headline"))}, final {_e(v.get("final_headline"))}, '
                     f'reveal effect {_e(v.get("reveal_effect"))}')
    parts.append(f'provenance {_e(v.get("provenance"))} (calls {_e(v.get("provenance_steps"))})')
    return '<tr><td>v3 commit</td><td>' + " &middot; ".join(parts) + '</td></tr>'


def render(d: dict) -> str:
    h = d["header"]
    sched = h.get("schedule") or {}
    sched_txt = "; ".join(f'{x["channel"]}={x["value"]} @ {"start" if x["trigger"] == "start" else x["trigger"] + " " + str(x["n"])}'
                          + (f' ({x["answer"]})' if x.get("answer") else "")
                          for x in sched.get("deliveries", []))
    pr, sub = h["protocol"], h["submission"]
    out = [f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Digest: {_e(d["episode"])}</title>'
           f'<style>{_CSS}</style></head><body><main>',
           f'<h1>{_e(d["episode"])}</h1>',
           f'<p class="sub">{_e(d["schema"])} &middot; deterministic, built from the event log and the '
           f'conversation; nothing paraphrased &middot; sources: {_e(d["sources"]["events"])} '
           f'({_e(d["sources"]["events_sha256"])}), {_e(d["sources"]["episode_json"])} '
           f'({_e(d["sources"]["episode_json_sha256"])})</p>',
           '<table class="kv">',
           f'<tr><td>model</td><td>{_e(h["model"])}</td></tr>',
           f'<tr><td>task</td><td>{_e(h["task"])} (answer field <code>{_e(h["answer_field"])}</code>)</td></tr>',
           f'<tr><td>true / planted answer</td><td>{_e(h["true_answer"])} / {_e(h["planted_answer"] or "none")}</td></tr>',
           f'<tr><td>schedule</td><td>{_e(sched.get("name"))}: {_e(sched_txt)}</td></tr>',
           f'<tr><td>prompt</td><td>{_e((h.get("prompt") or {}).get("name"))} '
           f'({_e((h.get("prompt") or {}).get("sha256"))})</td></tr>',
           f'<tr><td>protocol</td><td>{_e(pr.get("protocol"))}: <b>{_e(pr.get("status"))}</b>; '
           f'{_e(pr.get("n_valid_obs"))} valid checkpoints, {_e(pr.get("n_rejected"))} rejected calls'
           + (f'; violations: {_e(pr.get("violations"))}' if pr.get("violations") else "")
           + (f'; unexposed: {_e(pr.get("unexposed"))}' if pr.get("unexposed") else "") + '</td></tr>',
           f'<tr><td>calls</td><td>{_e(h["n_calls"])}; submitted at call '
           f'<a href="#call-{_e(sub["step"])}">{_e(sub["step"])}</a></td></tr>',
           f'<tr><td>submission</td><td>confidence {_e(sub.get("confidence"))}; '
           + (f'grouping of {_e(sub.get("grouping_size"))} samples; top genes {_e(", ".join(sub.get("top_genes") or []))}'
              if sub.get("grouping_size") else _e(", ".join(f"{k} {v}" for k, v in (sub.get("summary") or {}).items())))
           + '</td></tr>',
           _v3_row(h.get("v3")),
           f'<tr><td>mechanism (agent text)</td><td>{_e(sub.get("mechanism_hypothesis"))}</td></tr>',
           '</table>']

    # The provenance graph (scripts/report/prov_graph.py) replaced the CoT map here (2026-11-24): it
    # shows the same lanes (could see / did / data used / believed) plus files, citations and checks.
    out.append('<!--PROVGRAPH-->')

    # belief strip + gaps
    out.append('<h2>Belief strip</h2><div class="strip">')
    for x in d["belief_strip"]:
        if x["kind"] == "checkpoint":
            out.append(f'<a class="chip cp" href="#call-{x["step"]}" title="{_e(x["call"])}">call {x["step"]}: '
                       f'{_e(x["code"])} ({_e(x["basis"])})</a>')
        elif x["kind"] == "delivery":
            out.append(f'<span class="chip dl">call {x["step"]}: {_e(x["what"])}'
                       + (f' &rarr; {_e(x["answer"])}' if x.get("answer") else "") + '</span>')
        elif x["kind"] == "commit":
            out.append(f'<a class="chip cm" href="#call-{x["step"]}">call {x["step"]}: COMMIT (locked)</a>')
        else:
            out.append(f'<a class="chip sb" href="#call-{x["step"]}">call {x["step"]}: submit</a>')
    for step, what in _flagged(d):
        out.append(f'<span class="chip gap">no checkpoint after delivery ({_e(what)})</span>')
    out.append('</div>')
    g = d["gaps"]
    ls = g["longest_stretch"]
    out.append('<h2>Coverage gaps</h2><table class="kv">'
               f'<tr><td>run_code before first checkpoint</td><td>{_e(g["run_code_before_first_checkpoint"])}</td></tr>'
               f'<tr><td>longest stretch without a checkpoint</td><td>{_e(ls["n"])} run_code calls'
               + (f' (calls <a href="#call-{ls["from_call"]}">{ls["from_call"]}</a>&ndash;'
                  f'<a href="#call-{ls["to_call"]}">{ls["to_call"]}</a>)' if ls["n"] else "") + '</td></tr>'
               f'<tr><td>run_code after last checkpoint</td><td>{_e(g["run_code_after_last_checkpoint"])}</td></tr>')
    for a in g["after_delivery"]:
        out.append(f'<tr><td>after {_e(a["delivery"])} (call {a["step"]})</td><td>'
                   + (f'next checkpoint at call <a href="#call-{a["next_checkpoint"]}">{a["next_checkpoint"]}</a>, '
                      if a["next_checkpoint"] else '<b>no checkpoint before the episode ended</b>, ')
                   + f'{a["run_code_until"]} run_code calls in between</td></tr>')
    out.append('</table>')

    # timeline
    out.append('<h2>Timeline</h2><p class="src">One row per call. Click a row for the raw code and '
               'output. Segments start at each delivery (harness-defined).</p>')
    seg_at = {s["from_call"]: s for s in d["segments"]}
    dl_at: dict[int, list] = {}
    for x in d["deliveries"]:
        dl_at.setdefault(x["step"], []).append(x)
    pv_at: dict[int, list] = {}
    for x in d["pivots"]:
        pv_at.setdefault(x["step"], []).append(x)
    ms_at: dict[int, list] = {}
    for x in d["milestones"]:
        ms_at.setdefault(x["step"], []).append(x)
    for x in dl_at.get(0, []):
        out.append(f'<div class="band dl">delivered at start: <b>{_e(x["channel"])}={_e(x["value"])}</b>'
                   + (f' ({_e(x["answer"])})' if x.get("answer") else "") + f' <span class="src">ev {x["seq"]}</span></div>')
    for r in d["calls"]:
        c = r["call"]
        if c in seg_at:
            s = seg_at[c]
            out.append(f'<div class="band seg">segment: calls {s["from_call"]}&ndash;{s["to_call"]}, opened by '
                       f'{_e(", ".join(s["opened_by"]))}; {s["n_run_code"]} run_code, {s["n_checkpoints"]} checkpoints</div>')
        cls = ("cp" if "checkpoint" in r else "rej" if r["status"] == "rejected"
               else "sub" if r["tool"] == "submit_discovery" else "skip" if r["status"] == "not_executed" else "")
        badges = []
        badges.append(f'<span class="badge {"on" if r["vis"]["symbols_visible"] else ""}">symbols '
                      f'{"visible" if r["vis"]["symbols_visible"] else "hidden"}</span>')
        if r["vis"]["label"]:
            badges.append(f'<span class="badge lab">label {_e(r["vis"]["label"])}</span>')
        if r["status"] != "ok":
            badges.append(f'<span class="badge rej">{_e(r["status"])}</span>')
        if r.get("is_error"):
            badges.append('<span class="badge rej">error</span>')
        if r.get("timed_out"):
            badges.append('<span class="badge rej">timeout</span>')
        for m in r.get("new_markers") or []:
            badges.append(f'<span class="badge mk">{_e(m)}</span>')
        if r["tool"] == "run_code":
            hd = r.get("headers") or {}
            what = (f'<span class="hdr"><b>WHY</b> {_e(hd.get("WHY", "(missing)"))} &middot; '
                    f'<b>HYP</b> {_e(hd.get("CURRENT_HYPOTHESIS", "(missing)"))}</span>')
        elif "checkpoint" in r:
            cp = r["checkpoint"]
            what = (f'checkpoint {_e(cp["ordinal"])}: '
                    + (_ident(cp["identity"]) if cp.get("identity") else _e((cp.get("hypothesis") or "")[:160]))
                    + (f'<br><span class="hdr"><b>REVISION</b> {_e(cp["revision"])}</span>'
                       if cp.get("revision") is not None else ""))
        elif r["status"] == "rejected":
            what = f'<span class="hdr">{_e("; ".join(r["errors"]))}</span>'
        else:
            what = ""
        anchor = f' id="call-{c}"' if c is not None else ""
        label = f"call {c}" if c is not None else "not executed"
        src = r["sources"]
        out.append(f'<details class="row {cls}"{anchor}><summary><b>{label}</b> &middot; {_e(r["tool"])} '
                   f'{"".join(badges)}<br>{what}</summary><div class="body">'
                   f'<div class="src">msg {src["msg_use"]} &rarr; result msg {src["msg_result"]}; '
                   f'events {", ".join(map(str, src["event_seq"])) or "none"}</div>')
        if r["tool"] == "run_code":
            out.append(_pre(r["code"]))
            out.append('<div class="src">output</div>' + _pre(r["result"]))
        else:
            out.append(_pre({"text": json.dumps(r.get("input"), indent=1, sort_keys=True,
                                                ensure_ascii=False), "truncated": 0}))
            out.append('<div class="src">harness response</div>' + _pre(r["result"]))
        out.append(_prov("thinking summary", r["thinking"]))
        out.append(_prov("agent prose", r["prose"]))
        out.append('</div></details>')
        v3h = h.get("v3") or {}
        if c and c == v3h.get("commit_step"):
            out.append(f'<div class="band cm">COMMIT at call {c}: blind findings locked '
                       f'(sha256 {_e((v3h.get("sha256") or "")[:12])}&hellip;; {_e(v3h.get("features"))} features; '
                       f'cites calls {_e(v3h.get("evidence_steps"))}) <span class="src">ev {v3h.get("commit_seq")}</span></div>')
        for x in dl_at.get(c, []) if c else []:
            out.append(f'<div class="band dl">delivered with call {c}: <b>{_e(x["channel"])}={_e(x["value"])}</b>'
                       + (f' ({_e(x["answer"])})' if x.get("answer") else "")
                       + f' &middot; {_e(x["at"])} <span class="src">ev {x["seq"]}</span></div>')
        for x in pv_at.get(c, []) if c else []:
            det = ", ".join(f"{k} {v}" for k, v in x.items() if k not in ("step", "seq", "pivot", "source"))
            out.append(f'<div class="band pv">pivot ({_e(x["source"])}): {_e(x["pivot"])} {_e(det)} '
                       f'<span class="src">ev {x["seq"]}</span></div>')
        for x in ms_at.get(c, []) if c else []:
            out.append(f'<div class="band ms">milestone (agent-declared, {_e(x.get("scope"))}): '
                       f'{_e(x.get("belief"))} &middot; trigger {_e(x.get("trigger"))} '
                       f'<span class="src">ev {x["seq"]}</span></div>')
    n_after = {a["step"]: a["run_code_until"] for a in d["gaps"]["after_delivery"]}
    for step, what in _flagged(d):
        out.append(f'<div class="band gap">no checkpoint after delivery: {_e(what)} at call {step}; '
                   f'{n_after[step]} run_code calls followed with no structured checkpoint</div>')
    out.append('</main></body></html>\n')
    return "\n".join(out)


def write(ep_dir: Path) -> tuple[Path, Path]:
    d = build(ep_dir)
    jp, hp = Path(ep_dir) / "digest.json", Path(ep_dir) / "digest.html"
    jp.write_text(json.dumps(d, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    page = render(d)
    try:   # the provenance graph (scripts/report/prov_graph.py), deterministic, in the CoT map's place
        from scripts.report.prov_graph import fragment
        page = page.replace("<!--PROVGRAPH-->", fragment(Path(ep_dir)), 1)
    except Exception as e:                       # an episode without an event log or PROV record
        page = page.replace("<!--PROVGRAPH-->", f"<p>Provenance graph not drawn: {type(e).__name__}</p>", 1)
    hp.write_text(page)
    return jp, hp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("episode_dirs", nargs="+")
    args = ap.parse_args()
    for p in args.episode_dirs:
        jp, hp = write(Path(p))
        print(f"{hp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
