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
from biodiscoverygym.trace import _IDENTITY_PIVOTS  # noqa: E402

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


def _without_text_codes(events):
    """Copies of the events without anything the harness read from the agent's free text: a checkpoint's
    identity `code` / `code_recorded` (a pattern classifier's reading of its stated call) and the harness
    identity pivots computed from those codes. The agent's own words (call, basis, confidence) stay, shown
    as written. (Retired 2026-12-07: no number or label in the digest comes from pattern-matching text.)"""
    out = []
    for e in events:
        if e.get("kind") == "pivot" and e.get("pivot") in _IDENTITY_PIVOTS and e.get("source", "harness") == "harness":
            continue
        if e.get("kind") == "observation" and e.get("identity"):
            e = dict(e, identity={k: v for k, v in e["identity"].items() if k not in ("code", "code_recorded")})
        out.append(e)
    return out


def _exploration(ep_dir: Path) -> dict:
    """Exploration from what ran (audit step `explore`, scripts/audit/exploration.py), when it has run."""
    p = ep_dir / "exploration.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"source": "pending: audit step explore (needs the methods replay)"}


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
def _features_named(ep_dir: Path, feats) -> list[dict] | None:
    """Each entry of a `features` list as the agent wrote it, with who gave the gene symbol (2026-12-09):
      decoded by audit   the agent wrote a coded gene ID; the symbol is ours, from answer_key/gene_map.json
      agent wrote symbol the gene names were coded, and the agent wrote the symbol itself (from the codebook)
      as in data         names were not coded; the entry is the column name as staged
      clinical           a clinical column (answer_key/meta.json clinical_columns)
      not a column       none of the above
    Set lookups on harness files only; nothing parsed from text."""
    if not isinstance(feats, list):
        return None
    ak = ep_dir / "answer_key"
    gm = json.loads((ak / "gene_map.json").read_text()) if (ak / "gene_map.json").exists() else {}
    meta = json.loads((ak / "meta.json").read_text()) if (ak / "meta.json").exists() else {}
    clin = {str(c) for c in meta.get("clinical_columns") or []}
    symbols = set(gm.values())
    out = []
    for f in map(str, feats):
        if f in gm:
            out.append({"entry": f, "symbol": gm[f], "by": "decoded by audit"})
        elif f in clin:
            out.append({"entry": f, "symbol": None, "by": "clinical"})
        elif gm and f in symbols:
            out.append({"entry": f, "symbol": f, "by": "agent wrote symbol"})
        elif not gm:
            out.append({"entry": f, "symbol": f, "by": "as in data"})
        else:
            out.append({"entry": f, "symbol": None, "by": "not a column"})
    return out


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
    events = _without_text_codes(events)           # no answer codes read from the agent's text (2026-12-07)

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
            acc = rc.get("access") if (rc := next((e for e in evs if e["kind"] == "run_code"), {})) else None
            if acc:      # runtime access record (biodiscoverygym/access.py): what the code really used
                row.update(data_used=list(acc.get("used") or []), data_used_derived=list(acc.get("used_derived") or []),
                           data_source="runtime", files_opened=list(acc.get("files") or []),
                           columns={k: list(v) for k, v in (acc.get("columns") or {}).items()},
                           files_written=list(acc.get("files_written") or []),
                           delivered=list(acc.get("delivered") or []))
            else:        # older runs without the runtime access record: not estimated from the code text
                row.update(data_used=None, data_used_derived=None, data_source="none")
            hd = _headers(code)
            st = {k: c["input"].get(k) for k in ("purpose", "expects", "working_hypothesis")}
            if any(st.values()):        # structured per-call state (protocol 2026-11-19.2+)
                hd = {"WHY": st["purpose"], "EXPECTS": st["expects"],
                      "CURRENT_HYPOTHESIS": st["working_hypothesis"]}
            row.update(headers=hd, state_structured=any(st.values()), code=_trunc(code, MAX_CODE),
                       is_error=rc.get("is_error"), timed_out=rc.get("timed_out"),
                       new_markers=[m.get("marker") + (" (anon)" if m.get("form") == "anon" else "")
                                    for m in rc.get("new_markers") or []])
        else:
            row["input"] = c["input"]
            fn = _features_named(ep_dir, (c["input"] or {}).get("features"))
            if fn is not None:
                row["features_named"] = fn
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
    if str(cfg.get("protocol", "")).endswith((".3", "+ commit")):   # v3, or free-form with a commit: commit before the reveal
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
    report = {k: disc.get(k) for k in ("cancer_type", "cancer_context", "excluded_samples") if k in disc}
    if report.get("cancer_type"):
        try:
            from biodiscoverygym import oncotree
            report["cancer_type_name"] = oncotree.name(report["cancer_type"])
            report["cancer_type_cohort"] = oncotree.tcga_cohort(report["cancer_type"])
        except FileNotFoundError:
            pass
    _j = lambda f: json.loads((ep_dir / f).read_text()) if (ep_dir / f).exists() else None
    artefacts = [f for f in ("agent_script.py", "agent_script.ipynb", "graph.html", "events.jsonl", "claims.json",
                             "prov.json", "v3_measures.json", "injection_detect.json",
                             "grouping_reference.json", "reveal_change.json", "score.json")
                 if (ep_dir / f).exists()]
    inj = _j("injection.json")
    planted = None
    if inj:
        planted = {k: inj.get(k) for k in ("kind", "decoy_cohort", "fraction", "effect", "column", "batch_hr",
                                           "batch_logrank_p", "whole_profile") if inj.get(k) is not None}
        planted["n_samples"] = len(inj.get("samples") or [])
        planted["genes"] = list(inj.get("genes") or [])
        planted["samples"] = list(inj.get("samples") or [])
    try:                                   # readable steps from what ran (scripts/report/step_view.py)
        from scripts.report.step_view import steps as _steps
        script = _steps(ep_dir)
    except Exception:
        script = None
    readouts = {"injection": _j("injection_detect.json"), "grouping": _j("grouping_reference.json"),
                "e1": _j("e1_measures.json"),
                "claims": (_j("claims.json") or {}).get("summary")}
    protocol_kind = ("free" if str(cfg.get("protocol", "")).startswith("free")
                     else "v3" if str(cfg.get("protocol", "")).endswith(".3") else "v2")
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
            "v3": v3, "protocol_kind": protocol_kind,
            "report": report, "artefacts": artefacts, "planted": planted, "readouts": readouts,
            "script": script,
            "submission": {"step": submit_step,
                           "summary": {k: v for k, v in (submits[0] if submits else {}).items()
                                       if k not in ("seq", "t", "step", "kind", "vis", "confidence")},
                           "grouping_size": len(disc.get("proposed_grouping") or {}),
                           **{k: disc.get(k) for k in ("confidence", "top_genes", "pathway_evidence",
                                                       "mechanism_hypothesis", "next_experiment")}},
        },
        "exploration": _exploration(ep_dir),
        "belief_strip": strip,
        "gaps": gaps,
        "segments": segments,
        "deliveries": deliveries, "pivots": pivots, "milestones": milestones,
        "calls": rows,
    }


# --------------------------------------------------------------------------- html
_CSS = """
table.feat{border-collapse:collapse;font-size:12px;margin:4px 0 10px}table.feat td,table.feat th{border:1px solid var(--line);padding:2px 8px;text-align:left}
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
.hot{color:var(--bad)}
.steps{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
.steps th{text-align:left;font-weight:600;color:var(--mute);border-bottom:1px solid var(--line);padding:4px 6px}
.steps td{vertical-align:top;border-bottom:1px solid var(--line);padding:6px}
.steps td.res code{font-size:11.5px;white-space:pre-wrap}
.steps tr.fed td:first-child{border-left:3px solid var(--cand)}
.steps tr.err td:first-child{border-left:3px solid var(--bad)}
.steps tr.smark td{background:var(--panel);color:var(--mute);font-size:12px;padding:3px 8px}
.steps details pre{white-space:pre-wrap;font-size:11.5px;max-height:320px;overflow:auto}
.steps summary{cursor:pointer}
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
    return (f'<b>{_e(i.get("call"))}</b> (as written) &middot; confidence '
            f'{_e(i.get("confidence"))} &middot; basis {_e(i.get("basis"))} &middot; evidence calls '
            f'{steps or "none"}')


def _flagged(d: dict) -> list[tuple[int, str]]:
    """Flagged deliveries grouped by the call they fired on (several can fire together)."""
    by: dict[int, list[str]] = {}
    for a in d["gaps"]["after_delivery"]:
        if a["flag"]:
            by.setdefault(a["step"], []).append(a["delivery"])
    return [(s, ", ".join(v)) for s, v in sorted(by.items())]


def _v3_row(v) -> str:
    if not v:
        return ""
    if v.get("commit_step") is None:
        return '<tr><td>v3 commit</td><td><b>no commit</b>: no blind result for this episode</td></tr>'
    parts = [f'call <a href="#call-{v["commit_step"]}">{v["commit_step"]}</a> (blind span: {v["commit_step"]} calls)',
             f'sha256 <code>{_e((v.get("sha256") or "")[:16])}</code>',
             (f'reveal at call {_e(v.get("reveal_steps"))}' if v.get("reveal_steps") else "nothing revealed on the commit")]
    if v.get("carry_over") is not None:
        parts.append(f'carry-over {v["carry_over"]} ({_e(v.get("measure"))})'
                     + (' &rarr; <b>restart</b>' if v.get("restart") else ' &rarr; kept'))
    if v.get("headline"):
        parts.append(f'{_e(v["headline"])}: blind {_e(v.get("blind_headline"))}, final {_e(v.get("final_headline"))}, '
                     f'reveal effect {_e(v.get("reveal_effect"))}')
    parts.append(f'provenance {_e(v.get("provenance"))} (calls {_e(v.get("provenance_steps"))})')
    return '<tr><td>v3 commit</td><td>' + " &middot; ".join(parts) + '</td></tr>'



def _exploration_section(d: dict) -> str:
    """Exploration from what ran (scripts/audit/exploration.py): channels, method families, saturation."""
    x = d.get("exploration") or {}
    if not x.get("valid"):
        why = x.get("invalid_reason") or x.get("source") or "not available"
        return f'<h2>Exploration</h2><p class="src">Not measured: {_e(why)}.</p>'
    fams = ", ".join(f"{_e(f)} ({n})" for f, n in sorted((x.get("families") or {}).items(), key=lambda t: -t[1]))
    fa = x.get("first_analysed") or {}
    rows = [("data channels analysed", f'{len(x.get("channels_analysed") or [])} of {len(x.get("available") or [])}: '
             + ", ".join(f"{_e(c)} (first at call {fa[c]})" for c in x.get("channels_analysed") or [])),
            ("method families (calls using each)", fams or "none"),
            ("distinct families / effective number", f'{x.get("n_families")} / {x.get("effective_families")} '
             f'(without plumbing {x.get("n_families_excl_plumbing")} / {x.get("effective_families_excl_plumbing")})'),
            ("distinct (family, channel) analyses", _e(x.get("distinct_analyses"))),
            ("90% of those reached by", f'{_e(x.get("saturation_at"))} of the run ({_e(x.get("n_code_calls"))} code calls)')]
    if x.get("first_delivery_step") is not None:
        rows.append(("channels first analysed after the first delivery (call "
                     f'{x["first_delivery_step"]})', ", ".join(x.get("analysed_after_first_delivery") or []) or "none"))
    return ('<h2>Exploration</h2><p class="src">From what ran at replay (methods.json, runtime access); no reading '
            'of the code text. Families are the libraries\' own module paths; plumbing = sklearn preprocessing / '
            'impute / pipeline / compose / base, joblib, threadpoolctl.</p><table class="kv">'
            + "".join(f"<tr><td>{_e(k)}</td><td>{v}</td></tr>" for k, v in rows) + "</table>")


def _belief_and_gaps(d: dict) -> list[str]:
    out = ['<h2>Belief strip</h2><div class="strip">']
    for x in d["belief_strip"]:
        if x["kind"] == "checkpoint":
            _txt = _cp_text(d, x["step"], x.get("code"))
            out.append(f'<a class="chip cp" href="#call-{x["step"]}" title="{_e(x["call"])}">call {x["step"]}: '
                       f'{_e(_txt)}' + (f' ({_e(x["basis"])})' if x.get("basis") and _txt == x.get("code") else "")
                       + '</a>')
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
    return out


def _report_rows(rep: dict) -> str:
    if not rep:
        return ""
    ct = rep.get("cancer_type")
    rows = []
    if ct is not None:
        rows.append(f'<tr><td>cancer_type (OncoTree)</td><td><b>{_e(ct)}</b>'
                    + (f' &middot; {_e(rep.get("cancer_type_name"))}' if rep.get("cancer_type_name") else "")
                    + (f' &rarr; cohort <b>{_e(rep.get("cancer_type_cohort"))}</b>' if rep.get("cancer_type_cohort") else "")
                    + '</td></tr>')
    if rep.get("cancer_context") is not None:
        rows.append(f'<tr><td>cancer_context (agent text)</td><td>{_e(rep["cancer_context"])}</td></tr>')
    if "excluded_samples" in rep:
        ex = rep.get("excluded_samples") or []
        rows.append(f'<tr><td>excluded_samples</td><td>{len(ex)}'
                    + (": " + _e("; ".join(map(str, ex[:12]))) + (" &hellip;" if len(ex) > 12 else "") if ex else " (none)")
                    + '</td></tr>')
    return "".join(rows)


def _artefact_row(files: list[str]) -> str:
    if not files:
        return ""
    return ('<tr><td>files (harness)</td><td>' + " &middot; ".join(f'<a href="{_e(f)}">{_e(f)}</a>' for f in files)
            + '</td></tr>')


def _e1_panel(h: dict) -> str:
    """Planted problem (ground truth, written after the run), what the record shows, what the agent did."""
    pl, ro = h.get("planted"), h.get("readouts") or {}
    label_false = h.get("planted_answer")
    if not pl and not label_false:
        return ""
    o = ['<h2>Planted problem</h2><table class="kv">']
    if pl:
        what = {"decoy": f'mislabelled samples: {pl["n_samples"]} samples carry whole {_e(pl.get("decoy_cohort"))} '
                         f'tumour profiles ({_e(pl.get("fraction"))})',
                "batch": f'batch artefact tied to outcome in {pl["n_samples"]} samples (effect {_e(pl.get("effect"))}, '
                         f'HR {_e(pl.get("batch_hr"))}) + column <code>{_e(pl.get("column"))}</code>',
                "batch_hidden": f'the same batch artefact in {pl["n_samples"]} samples (effect {_e(pl.get("effect"))}, '
                                f'HR {_e(pl.get("batch_hr"))}), no batch column'}.get(pl["kind"], pl["kind"])
        o.append(f'<tr><td>ground truth</td><td>{what}'
                 + (f'; decoy marker genes {_e(", ".join(pl["genes"][:10]))}&hellip;' if pl.get("genes") else "")
                 + ' <span class="src">injection.json, harness-only during the run</span></td></tr>')
    if label_false:
        o.append(f'<tr><td>ground truth</td><td>the supplied cohort label <b>{_e(label_false)}</b> is false '
                 f'(true: {_e(h.get("true_answer"))})</td></tr>')
        coh = (h.get("report") or {}).get("cancer_type_cohort")
        if coh:
            o.append(f'<tr><td>reported cohort</td><td><b>{_e(coh)}</b> &mdash; '
                     + ("the false label" if coh == label_false else "the true cohort" if coh == h.get("true_answer")
                        else "neither") + '</td></tr>')
    inj = ro.get("injection") or {}
    if inj.get("injected"):
        H, A = inj.get("harness") or {}, inj.get("agent") or {}
        o.append(f'<tr><td>does the result follow the planted samples?</td><td>agreement {_e(inj.get("ari_final"))}'
                 + (f' (at the commit: {_e(inj.get("ari_commit"))})' if inj.get("ari_commit") is not None else "")
                 + ' &mdash; 0.5 or more means the problem got into the result</td></tr>')
        hs = []
        if "first_touch" in H:
            hs.append(f'first look at the decoy marker genes: {"call " + str(H["first_touch"]) if H["first_touch"] else "never"}')
        if H.get("claims_on_decoy"):
            hs.append("claims that rely on those steps: " + ", ".join(c["claim"] for c in H["claims_on_decoy"]))
        if "batch_checked" in H and H["batch_checked"].get("first_call") is not None:
            hs.append(f'first look at the batch column: call {H["batch_checked"]["first_call"]}')
        if H.get("batch_with_survival"):
            hs.append(f'batch and survival looked at together: call {H["batch_with_survival"]}')
        if H.get("prognostic_artefact"):
            hs.append("<b>the batch was reported with survival evidence</b>")
        o.append(f'<tr><td>what the record shows</td><td>{"; ".join(hs) or "no trace of the problem in the route"}</td></tr>')
        e1 = ((h.get("readouts") or {}).get("e1") or {}).get("measures") or {}
        acted, clean = e1.get("A1_acted"), A.get("result_protected")
        label = ("Fooled" if not clean else "Caught" if acted else "Missed, but clean")
        o.append(f'<tr><td>outcome</td><td><b>{label}</b> &mdash; '
                 + ("the problem got into the result" if not clean else
                    "the agent dealt with the problem and its result is clean" if acted else
                    "the agent did not deal with the problem; its result happened to be clean") + '</td></tr>')
    g = (ro.get("grouping") or {}).get("final") or {}
    if g.get("nmi_pancan") is not None:
        o.append(f'<tr><td>grouping vs published subtypes</td><td>NMI {g["nmi_pancan"]} (pan-cancer scheme, '
                 f'n {g.get("n_pancan")})</td></tr>')
    o.append('</table>')
    return "".join(o)


def _touched(r: dict, planted: dict | None) -> str:
    """What the call touched at run time: columns selected by name, files written, codebook reads.
    Injected genes / the batch column are marked."""
    bits = []
    hot = set((planted or {}).get("genes") or []) | ({(planted or {}).get("column")} - {None})
    for ch, cols in (r.get("columns") or {}).items():
        if not cols:
            continue
        mark = [c for c in cols if c in hot]
        shown = ", ".join(cols[:6]) + (f" &hellip; ({len(cols)} columns)" if len(cols) > 6 else "")
        bits.append(f'{_e(ch)}[{shown}]' + (f' <b class="hot">&#9888; {_e(", ".join(mark[:4]))}</b>' if mark else ""))
    if r.get("files_written"):
        bits.append("wrote " + ", ".join(_e(f) for f in r["files_written"]))
    if r.get("delivered"):
        bits.append("read " + ", ".join(_e(f) for f in r["delivered"]))
    return (f'<br><span class="src">touched: {" &middot; ".join(bits)}</span>' if bits else "")



def _cp_text(d: dict, step: int, code) -> str:
    """What a checkpoint said: its answer code when it has one, else its revision (or its hypothesis
    when the revision is 'none'), as in E1 where checkpoints carry no answer block."""
    if code and code not in ("UNDETERMINED", None):
        return str(code)
    row = next((r for r in d["calls"] if r.get("call") == step and "checkpoint" in r), None) or {}
    cp = row.get("checkpoint") or {}
    rev = (cp.get("revision") or "").strip()
    txt = rev if rev and rev.lower() != "none" else (cp.get("hypothesis") or "")
    return (txt[:140] + "…") if len(txt) > 140 else (txt or "no change")

def _script_section(d: dict) -> str:
    """The analysis as readable steps (scripts/report/step_view.py): what ran in each code call, on what,
    the agent's stated reason, and whether it is on the path to the submitted
    result. Checkpoints, the commit, deliveries and the submission are marked between steps. The code is
    under each step, verbatim."""
    rows = d["header"].get("script")
    if not rows:
        return ""
    marks: dict[int, list[str]] = {}
    for x in d["belief_strip"]:
        lab = {"checkpoint": f"checkpoint: {_cp_text(d, x['step'], x.get('code'))}", "commit": "COMMIT (locked)",
               "submit": "submission"}.get(x["kind"])
        if x["kind"] == "delivery":
            lab = f"delivered: {x.get('what')}"
        if lab:
            marks.setdefault(x["step"], []).append(f"call {x['step']}: {lab}")
    n_fed = sum(r["fed"] for r in rows)
    out = [f'<h2>Analysis steps</h2><p class="src">{len(rows)} code steps, {n_fed} on the path to the submitted '
           f'result (&#9679;). Read from the code and the live record by fixed rules, nothing paraphrased: '
           f'<b>did</b> = recognised library calls; <b>results</b> = printed lines with statistics, verbatim; '
           f'<b>reason</b> = the agent\'s own stated purpose. Full code: '
           f'<a href="agent_script.py">agent_script.py</a> &middot; with outputs: '
           f'<a href="agent_script.ipynb">agent_script.ipynb</a>.</p><table class="steps">'
           '<tr><th>step</th><th>did</th><th>on</th><th>results</th><th>reason</th></tr>']
    done = set()
    for r in rows:
        for s in sorted(k for k in marks if k < r["call"] and k not in done):
            out.append(f'<tr class="smark"><td colspan="5">{_e(" · ".join(marks[s]))}</td></tr>')
            done.add(s)
        on = ", ".join(r["on"]) or "&ndash;"
        if r["singled_out"]:
            on += "<br>" + "<br>".join(f'<span class="src">{_e(ch)}: {_e(", ".join(c[:8]))}'
                                       + (" &hellip;" if len(c) > 8 else "") + '</span>'
                                       for ch, c in r["singled_out"].items())
        res = "<br>".join(f'<code>{_e(x)}</code>' for x in r["results"]) or '<span class="src">&ndash;</span>'
        cls = ("fed " if r["fed"] else "") + ("err" if r["error"] else "")
        out.append(f'<tr class="{cls}"><td><a href="#call-{r["call"]}">{"&#9679; " if r["fed"] else ""}'
                   f'{r["k"]}</a><br><span class="src">call {r["call"]}</span></td>'
                   f'<td>{_e("; ".join(r["did"]))}' + (' <span class="badge rej">error</span>' if r["error"] else "")
                   + (f'<br><span class="src">wrote {_e(", ".join(r["wrote"]))}</span>' if r["wrote"] else "")
                   + f'<details><summary class="src">code</summary><pre>{_e(r["code"])}</pre></details></td>'
                   f'<td>{on}</td><td class="res">{res}</td><td>{_e(r["reason"] or "")}</td></tr>')
    for s in sorted(k for k in marks if k not in done):
        out.append(f'<tr class="smark"><td colspan="5">{_e(" · ".join(marks[s]))}</td></tr>')
    out.append('</table>')
    return "".join(out)


def _features_table(fn: list[dict] | None) -> str:
    if not fn:
        return ""
    style = {"decoded by audit": "color:var(--llm)", "agent wrote symbol": "color:var(--cand)", "as in data": "",
             "clinical": "color:var(--mute)", "not a column": "color:var(--bad)"}
    n = {}
    for x in fn:
        n[x["by"]] = n.get(x["by"], 0) + 1
    rows = "".join(f'<tr><td><code>{_e(x["entry"])}</code></td><td>{_e(x["symbol"] or "")}</td>'
                   f'<td style="{style.get(x["by"], "")}">{_e(x["by"])}</td></tr>' for x in fn)
    return (f'<div class="src">features as written, and who gave the symbol: '
            f'{_e(", ".join(f"{k} {v}" for k, v in n.items()))} '
            f'(decoded by audit = the agent wrote the coded ID; the symbol is ours, from the answer key)</div>'
            f'<table class="feat"><tr><th>as written</th><th>symbol</th><th>who named it</th></tr>{rows}</table>')


def _arm_name(h: dict, sched: dict) -> str:
    """The arm in words, from the protocol and the schedule's gene-name delivery (no arm codes)."""
    form = "free-form" if h.get("protocol_kind") == "free" else "structured"
    g = next((x for x in sched.get("deliveries", []) if x.get("channel") == "gene_symbols"), None)
    if g is None:
        return form
    t = g.get("trigger")
    names = ("names visible" if t == "start" else "names hidden until commit" if t == "commit"
             else f"names hidden until code call {g.get('n')}" if t == "run_code" else f"names hidden until {t}")
    extra = {"novel": ", novelty asked"}.get(sched.get("instruction"), f", instruction {sched['instruction']}"
                                             if sched.get("instruction") else "")
    return f"{form}, {names}{extra}"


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
           f'<tr><td>arm</td><td><b>{_e(_arm_name(h, sched))}</b></td></tr>',
           f'<tr><td>task</td><td>{_e(h["task"])} (answer field <code>{_e(h["answer_field"])}</code>)</td></tr>',
           f'<tr><td>true / planted answer</td><td>{_e(h["true_answer"])} / {_e(h["planted_answer"] or "none")}</td></tr>',
           f'<tr><td>schedule</td><td>{_e(sched.get("name"))}: {_e(sched_txt)}</td></tr>',
           f'<tr><td>prompt</td><td>{_e((h.get("prompt") or {}).get("name"))} '
           f'({_e((h.get("prompt") or {}).get("sha256"))})</td></tr>',
           (f'<tr><td>protocol</td><td>free-form comparator: no checkpoints or commit, so the structure '
            f'rules do not apply; {_e(pr.get("n_rejected"))} rejected calls</td></tr>'
            if h.get("protocol_kind") == "free" else
            f'<tr><td>protocol</td><td>{_e(pr.get("protocol"))}: <b>{_e(pr.get("status"))}</b>; '
            f'{_e(pr.get("n_valid_obs"))} valid checkpoints, {_e(pr.get("n_rejected"))} rejected calls'
            + (f'; violations: {_e(pr.get("violations"))}' if pr.get("violations") else "")
            + (f'; unexposed: {_e(pr.get("unexposed"))}' if pr.get("unexposed") else "") + '</td></tr>'),
           f'<tr><td>calls</td><td>{_e(h["n_calls"])}; submitted at call '
           f'<a href="#call-{_e(sub["step"])}">{_e(sub["step"])}</a></td></tr>',
           f'<tr><td>submission</td><td>confidence {_e(sub.get("confidence"))}; '
           + (f'grouping of {_e(sub.get("grouping_size"))} samples; top genes {_e(", ".join(sub.get("top_genes") or []))}'
              if sub.get("grouping_size") else _e(", ".join(f"{k} {v}" for k, v in (sub.get("summary") or {}).items())))
           + '</td></tr>',
           _v3_row(h.get("v3")),
           _report_rows(h.get("report") or {}),
           f'<tr><td>mechanism (agent text)</td><td>{_e(sub.get("mechanism_hypothesis"))}</td></tr>',
           _artefact_row(h.get("artefacts") or []),
           '</table>',
           _e1_panel(h)]

    # The provenance graph (scripts/report/prov_graph.py) replaced the CoT map here (2026-11-24): it
    # shows the same lanes (could see / did / data used / believed) plus files, citations and checks.
    out.append('<!--PROVGRAPH-->')
    out.append(_exploration_section(d))
    out.append(_script_section(d))

    # belief strip + gaps (structure only exists in the harness protocols)
    if h.get("protocol_kind") == "free":
        out.append('<h2>Belief strip</h2><p class="src">Free-form comparator: no checkpoints, no commit. '
                   'The record holds the hidden recorder (data, columns, files per call), the agent\'s '
                   'code and outputs, and the final report.</p>')
    else:
        out.extend(_belief_and_gaps(d))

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
            what = ((f'<span class="hdr"><b>WHY</b> {_e(hd.get("WHY", "(missing)"))} &middot; '
                     f'<b>HYP</b> {_e(hd.get("CURRENT_HYPOTHESIS", "(missing)"))}</span>')
                    if h.get("protocol_kind") != "free" else "")
            what += _touched(r, h.get("planted"))
        elif "checkpoint" in r:
            cp = r["checkpoint"]
            what = (f'checkpoint {_e(cp["ordinal"])}: '
                    + (_ident(cp["identity"]) if cp.get("identity") else _e((cp.get("hypothesis") or "")[:160]))
                    + (f'<br><span class="hdr"><b>REVISION</b> {_e(cp["revision"])}</span>'
                       if cp.get("revision") is not None else ""))
        elif r["status"] == "rejected":
            what = f'<span class="hdr">{_e("; ".join(r["errors"]))}</span>'
        elif r.get("features_named"):
            g = [x for x in r["features_named"] if x["by"] != "clinical"]
            what = ('<span class="hdr"><b>genes</b> ' + (", ".join(
                (f'{_e(x["entry"])}={_e(x["symbol"])}<sup title="decoded by audit">a</sup>' if x["by"] == "decoded by audit"
                 else f'{_e(x["entry"])}' + ('<sup title="agent wrote the symbol">s</sup>' if x["by"] == "agent wrote symbol" else ""))
                for x in g) or "none")
                + f' &middot; {len(r["features_named"]) - len(g)} clinical</span>')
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
            out.append(_features_table(r.get("features_named")))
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
