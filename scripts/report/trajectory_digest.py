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
from biodiscoverygym.protocol import ONE_CALL_MESSAGE, check_events  # noqa: E402
from biodiscoverygym.tasks import get_task  # noqa: E402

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


# --------------------------------------------------------------------------- calls from messages
def _calls_from_messages(messages: list) -> list[dict]:
    """Reconstruct the harness call numbering: every tool_use counts, except calls the harness did
    not execute (R4, one call per turn). run_code results carry '[call N]' and are cross-checked."""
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
            not_executed = res == ONE_CALL_MESSAGE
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

    by_step: dict[int, list[dict]] = {}
    for e in events:
        by_step.setdefault(e.get("step", 0), []).append(e)

    calls = _calls_from_messages(ep.get("messages") or [])
    rows = []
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
            row.update(headers=_headers(code), code=_trunc(code, MAX_CODE),
                       is_error=rc.get("is_error"), timed_out=rc.get("timed_out"),
                       new_markers=[m.get("marker") + (" (anon)" if m.get("form") == "anon" else "")
                                    for m in rc.get("new_markers") or []])
        else:
            row["input"] = c["input"]
        obs = next((e for e in evs if e["kind"] == "observation"), None)
        if obs:
            row["checkpoint"] = {"ordinal": obs.get("ordinal"), "identity": obs.get("identity"),
                                 "identity_missing": obs.get("identity_missing")}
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
             + [{"step": s["step"], "kind": "submit"} for s in submits])
    order = {"checkpoint": 0, "delivery": 1, "submit": 2}   # a delivery fires on its checkpoint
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
            "submission": {"step": submit_step,
                           "grouping_size": len(disc.get("proposed_grouping") or {}),
                           **{k: disc.get(k) for k in ("confidence", "top_genes", "pathway_evidence",
                                                       "mechanism_hypothesis", "next_experiment")}},
        },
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
.band.seg{background:var(--panel);border:1px solid var(--line);color:var(--mute)}
.band.gap{background:var(--bad-bg);border:1px dashed var(--bad)}
.band.pv{background:var(--cand-bg);border:1px solid var(--cand)}
.band.ms{background:var(--llm-bg);border:1px solid var(--llm)}
.prov{border:1px dashed var(--llm);border-radius:4px;margin:6px 0;padding:2px 8px}
.prov>summary{color:var(--llm);font-size:12px;cursor:pointer}
.trunc{color:var(--warn);font-size:11.5px}
.hdr{color:var(--mute)}.hdr b{color:var(--ink);font-weight:600}
a{color:var(--gate)}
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
    return (f'<b>{_e(i.get("call"))}</b> &rarr; {_e(i.get("code"))} &middot; confidence '
            f'{_e(i.get("confidence"))} &middot; basis {_e(i.get("basis"))} &middot; evidence calls '
            f'{steps or "none"}')


def _flagged(d: dict) -> list[tuple[int, str]]:
    """Flagged deliveries grouped by the call they fired on (several can fire together)."""
    by: dict[int, list[str]] = {}
    for a in d["gaps"]["after_delivery"]:
        if a["flag"]:
            by.setdefault(a["step"], []).append(a["delivery"])
    return [(s, ", ".join(v)) for s, v in sorted(by.items())]


def render(d: dict) -> str:
    h = d["header"]
    sched = h.get("schedule") or {}
    sched_txt = "; ".join(f'{x["channel"]}={x["value"]} @ {"start" if x["trigger"] == "start" else "checkpoint " + str(x["n"])}'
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
           f'<tr><td>submission</td><td>confidence {_e(sub.get("confidence"))}; grouping of '
           f'{_e(sub.get("grouping_size"))} samples; top genes {_e(", ".join(sub.get("top_genes") or []))}</td></tr>',
           f'<tr><td>mechanism (agent text)</td><td>{_e(sub.get("mechanism_hypothesis"))}</td></tr>',
           '</table>']

    # belief strip + gaps
    out.append('<h2>Belief strip</h2><div class="strip">')
    for x in d["belief_strip"]:
        if x["kind"] == "checkpoint":
            out.append(f'<a class="chip cp" href="#call-{x["step"]}" title="{_e(x["call"])}">call {x["step"]}: '
                       f'{_e(x["code"])} ({_e(x["basis"])})</a>')
        elif x["kind"] == "delivery":
            out.append(f'<span class="chip dl">call {x["step"]}: {_e(x["what"])}'
                       + (f' &rarr; {_e(x["answer"])}' if x.get("answer") else "") + '</span>')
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
            what = f'checkpoint {_e(r["checkpoint"]["ordinal"])}: {_ident(r["checkpoint"]["identity"])}'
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
    hp.write_text(render(d))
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
