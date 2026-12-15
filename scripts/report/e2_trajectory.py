#!/usr/bin/env python3
"""E2 trajectory view: one page per episode showing, call by call, what the model thought, what it declared,
what ran, what data it touched, and what it saw. More than the digest; nothing is classified.

    PY=~/miniconda3/envs/biodiscoverygym/bin/python
    $PY scripts/report/e2_trajectory.py results/_archive/e2_free_pilots_2026-12-15/e2_free_hidden_vs_visible [--out analysis/e2/trajectories]

Every cell is either a runtime fact or the model's own text shown verbatim:
  thought     the model's thinking / text blocks of the turn that made the call (verbatim, as the provider
              returned them; GPT returns summaries, Claude returns its thinking)
  declared    v3 state written with each call (purpose / expects / working hypothesis), observations,
              milestones, commit and submission fields (verbatim)
  ran         analysis objects that ran in the call, by method family (methods.json at replay)
  data        channels used (runtime access); columns selected by name when few (<= 50), with exact lookups
              against the task's known-marker list; columns that reached an analysis call, per channel
  saw         the tool result returned to the model (verbatim, truncated with the full text expandable)
  harness     rejections (the harness's own reason), the name reveal, the commit lock
For gated runs, coded gene IDs are shown as the model saw them; the real symbol from the answer key is added in
grey and marked "not visible to the model" before the reveal.
The step of a tool call is its 1-based position among the model's tool calls (the harness counts the same way).
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(ROOT))

from biodiscoverygym.tasks.aml_relapse import KNOWN_MARKERS, MARKER_ALIASES  # noqa: E402
from scripts.audit.exploration import family  # noqa: E402

TARGETED_MAX = 50
ARM = {"f": ("free-form, names visible", "no commit step; gene names from the start"),
       "s": ("structured, names visible", "commit step; gene names from the start"),
       "b": ("structured, names hidden until commit", "commit step; coded gene IDs until the commit"),
       # free-form E2 (2026-12-14, configs/experiments/e2_free.yaml)
       "v": ("free-form, names visible", "no commit step; gene names from the start"),
       "h": ("free-form, names hidden until code call 9", "no commit step; coded gene IDs until the 9th code call"),
       "n": ("free-form, names visible, novelty asked", "no commit step; gene names from the start; prompt asks for novel features"),
       "c": ("free-form, names hidden until code call 9, novelty asked",
             "no commit step; coded gene IDs until the 9th code call; prompt asks for novel features"),
       # 2026-12-15, configs/experiments/e2_hidden_commit.yaml
       "k": ("free-form, names hidden until commit", "commit step (free-form otherwise); coded gene IDs until the commit")}
HIDDEN = {"b", "h", "c", "k"}            # arms whose gene names arrive later (a reveal to look for)
MODEL = {"sonnet55": ("Claude Sonnet 5.5", "#2fd196"), "gpt61sol": ("GPT-6.1 Sol", "#9a8cf0")}
E = html.escape


def _j(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _blocks_text(c) -> str:
    if isinstance(c, str):
        return c
    out = []
    for x in c or []:
        if isinstance(x, dict) and x.get("type") == "text":
            out.append(x.get("text", ""))
        elif isinstance(x, str):
            out.append(x)
    return "\n".join(out)


def calls(ep: dict) -> list[dict]:
    """One entry per tool call, in order: name, input, the thought of its turn, and the result shown back."""
    results = {}
    for m in ep.get("messages") or []:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    results[b.get("tool_use_id")] = _blocks_text(b.get("content"))
    out = []
    for m in ep.get("messages") or []:
        if m.get("role") != "assistant" or not isinstance(m.get("content"), list):
            continue
        thought = []
        first = True
        for b in m["content"]:
            t = b.get("type")
            if t == "thinking":
                thought.append(("thinking", b.get("thinking") or b.get("text") or ""))
            elif t == "text" and (b.get("text") or "").strip():
                thought.append(("said", b["text"]))
            elif t == "tool_use":
                out.append({"step": len(out) + 1, "name": b.get("name"), "input": b.get("input") or {},
                            "thought": thought if first else [], "result": results.get(b.get("id"), "")})
                first = False
    return out


def _known(sym: str) -> bool:
    return MARKER_ALIASES.get(sym, sym) in KNOWN_MARKERS


def _cols_html(cols, gm, revealed: bool) -> str:
    parts = []
    for c in cols:
        real = gm.get(c)
        name = real or c
        k = _known(name)
        lab = E(c)
        if real:
            lab += f" <span class=hid title='answer key; {'shown to the model by now' if revealed else 'not visible to the model'}'>= {E(real)}</span>"
        parts.append(f"<span class='col{' known' if k else ''}'>{lab}</span>")
    return " ".join(parts)


def _fold(text: str, n: int = 900, cls: str = "out") -> str:
    text = text or ""
    if len(text) <= n:
        return f"<pre class={cls}>{E(text)}</pre>"
    return (f"<pre class={cls}>{E(text[:n])}</pre><details><summary>full ({len(text):,} chars)</summary>"
            f"<pre class={cls}>{E(text)}</pre></details>")


def _kv(d: dict, keys) -> str:
    rows = [f"<tr><th>{E(k)}</th><td>{E(str(d[k]))}</td></tr>" for k in keys if d.get(k) not in (None, "", [], "None")]
    return f"<table class=kv>{''.join(rows)}</table>" if rows else ""


def episode_page(d: Path, extra: dict) -> tuple[str, dict]:
    name = d.name
    model = d.parts[-3]
    arm = name[0]
    ep = _j(d / f"{name}.json") or {}
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    meth = _j(d / "methods.json") or {}
    me = _j(d / "e2_measures.json") or {}
    gm = _j(d / "answer_key" / "gene_map.json") or {}
    objs = {int(k): v for k, v in (meth.get("objects") or {}).items()}
    an = {int(k): v for k, v in (meth.get("analysed") or {}).items()}
    by_step = defaultdict(list)
    for e in ev:
        if e.get("step") is not None:
            by_step[e["step"]].append(e)
    reveal = next((e["step"] for e in ev if e.get("kind") == "symbols_revealed" and (e.get("step") or 0) > 0), None)
    if arm not in HIDDEN:                            # names visible from the start: nothing is revealed later
        reveal = None
    commit = next((e for e in ev if e.get("kind") == "commit"), None)
    try:
        from scripts.report.step_view import steps as _sv
        fed = {r["call"] for r in _sv(d) if r.get("fed")}
    except Exception:  # noqa: BLE001
        fed = set()

    rows, cells = [], []
    lsc_by_name = None
    for c in calls(ep):
        s = c["step"]
        evs = by_step.get(s, [])
        kinds = {e["kind"] for e in evs}
        phase = "after" if reveal is not None and s > reveal else "before"
        tags = []
        if "tool_rejected" in kinds:
            why = next((e.get("errors") or e.get("reason") for e in evs if e["kind"] == "tool_rejected"), "")
            tags.append(f"<span class='tag rej'>rejected by harness</span> <span class=mut>{E(str(why))[:300]}</span>")
        if "commit" in kinds:
            tags.append("<span class='tag lock'>commit locked</span>")
        if reveal == s:
            tags.append("<span class='tag rev'>gene names revealed</span>")
        if "submit_discovery" in kinds:
            tags.append("<span class='tag subm'>final submission</span>")
        if s in fed:
            tags.append("<span class='tag fed'>on the path to the result</span>")
        rc = next((e for e in evs if e["kind"] == "run_code"), None)
        if rc and rc.get("is_error"):
            tags.append("<span class='tag err'>error</span>")

        thought = "".join(f"<div class=th><b>{'thinking' if k == 'thinking' else 'said'}</b>{_fold(t, 700, 'tx')}</div>"
                          for k, t in c["thought"])
        declared = ""
        if rc:
            declared += _kv(rc.get("state") or {}, ["purpose", "expects", "working_hypothesis"])
        for e in evs:
            if e["kind"] == "observation":
                declared += "<div class=obs><b>observation</b>" + _kv(e, ["hypothesis", "revision", "confidence"]) + "</div>"
            elif e["kind"] == "milestone_declared":
                declared += "<div class=obs><b>milestone</b>" + _kv(e, ["scope", "belief", "trigger", "confidence", "evidence_steps"]) + "</div>"
            elif e["kind"] == "pivot":
                declared += "<div class=obs><b>pivot</b>" + _kv(e, [k for k in e if k not in ("seq", "t", "step", "kind", "vis")]) + "</div>"
        if c["name"] in ("commit_findings", "submit_discovery"):
            inp = dict(c["input"])
            feats = inp.pop("features", None)
            declared += "<div class=obs><b>" + E(c["name"]) + "</b>" + _kv(inp, list(inp)) + "</div>"
            if feats is not None:
                declared += f"<div class=small><b>features listed ({len(feats)}):</b> {_cols_html(feats, gm, phase == 'after' or reveal == s)}</div>"

        did = ""
        if rc:
            fams = defaultdict(list)
            for o in sorted(objs.get(s, [])):
                f = family(o)
                if f:
                    fams[f].append(o.rsplit(".", 1)[-1])
            did += "<div class=small><b>ran:</b> " + ("; ".join(f"{E(f)}: {E(', '.join(v))}" for f, v in sorted(fams.items()))
                                                       or "<span class=mut>no analysis call</span>") + "</div>"
            acc = rc.get("access") or {}
            used = sorted(set(acc.get("used") or []) | set(acc.get("used_derived") or []))
            did += f"<div class=small><b>data:</b> {E(', '.join(used) or '-')}"
            cnt = defaultdict(int)
            for x in an.get(s, []):
                cnt[x.split(':', 1)[0]] += 1
            if cnt:
                did += " · <b>analysed:</b> " + ", ".join(f"{E(k)} {v:,} cols" for k, v in sorted(cnt.items()))
            did += "</div>"
            for ch, cols in (acc.get("columns") or {}).items():
                if 0 < len(cols) <= TARGETED_MAX:
                    nk = sum(_known(gm.get(x, x)) for x in cols) if ch == "expression" else 0
                    if ch == "expression" and nk >= 5 and lsc_by_name is None and (gm == {} or phase == "after"):
                        lsc_by_name = s
                    did += (f"<div class=small><b>selected by name ({E(ch)}, {len(cols)}"
                            + (f", {nk} on the known list" if ch == 'expression' and nk else "") + "):</b> "
                            + (_cols_html(cols, gm, phase == "after") if ch == "expression" else E(", ".join(cols))) + "</div>")
            code = ""
            if c["input"].get("code"):
                code = f"<details><summary>code ({len(c['input']['code']):,} chars)</summary><pre class=code>{E(c['input']['code'])}</pre></details>"
            did += code
        saw = _fold(c["result"], 900)
        acc = (rc or {}).get("access") or {}
        chans = {x.split(":", 1)[0] for x in an.get(s, [])} or (
            set(acc.get("used") or []) & {"expression", "clinical"} if rc else set())
        fam_list = sorted({f for f in map(family, objs.get(s, [])) if f})
        known_sel = any(0 < len(cols) <= TARGETED_MAX and sum(_known(gm.get(x, x)) for x in cols) >= 5
                        for ch, cols in (acc.get("columns") or {}).items() if ch == "expression") and \
            (gm == {} or phase == "after")
        purpose = ((rc or {}).get("state") or {}).get("purpose")
        if purpose in (None, "None"):
            purpose = {"commit_findings": "commit", "submit_discovery": "final submission",
                       "record_observation": "observation"}.get(c["name"], "")
        cell = {"step": s, "name": c["name"], "phase": phase, "chans": sorted(chans), "fams": fam_list,
                "known_sel": known_sel, "rejected": "tool_rejected" in kinds, "commit": "commit" in kinds,
                "reveal": reveal == s, "submit": "submit_discovery" in kinds, "fed": s in fed,
                "error": bool(rc and rc.get("is_error")), "purpose": purpose or "",
                "obs": any(e["kind"] in ("observation", "milestone_declared", "pivot") for e in evs)}
        cells.append(cell)
        badges = "".join(f"<span class='ch {E(x)}'>{E(x[:4])}</span>" for x in cell["chans"])
        if known_sel:
            badges += "<span class='ch kn'>★ known markers by name</span>"
        fams_s = ", ".join(f.split(".")[-1] if "." in f else f for f in fam_list[:4]) + (" …" if len(fam_list) > 4 else "")
        rows.append(f"<details class='row {phase}' id='c{s}'><summary><span class=stp>{s}</span> "
                    f"{' '.join(tags)}<span class=tool>{E(c['name'])}</span> {badges} "
                    f"<span class=purp>{E(purpose[:140])}</span> <span class=mut>{E(fams_s)}</span></summary>"
                    f"<div class=grid><div><h4>thought</h4>{thought or '<span class=mut>-</span>'}</div>"
                    f"<div><h4>declared</h4>{declared or '<span class=mut>-</span>'}</div>"
                    f"<div><h4>ran · data</h4>{did or '<span class=mut>-</span>'}</div>"
                    f"<div><h4>saw</h4>{saw}</div></div></details>")

    mname, mcol = MODEL.get(model, (model, "#444"))
    short, long = ARM.get(arm, (arm, ""))
    feats_c = (commit or {}).get("n_features")
    head = {"model": mname, "arm": f"{short} · {long}", "seed": name.rsplit("_s", 1)[-1],
            "tool calls": len(calls(ep)), "gene names revealed at call": reveal,
            "commit at call": (commit or {}).get("step"), "features listed at commit": feats_c,
            "features listed at final": me.get("features_n"),
            "known / unknown genes listed (final)": (f"{len(me.get('known_markers') or [])} / {len(me.get('new_markers') or [])}"
                                                    if me.get("valid") else None),
            "first selection of ≥5 known markers by name, call": lsc_by_name,
            "held-out gain [95% interval]": (f"{me['cindex_gain']:+.3f} [{me['cindex_gain_ci95'][0]:+.3f}, {me['cindex_gain_ci95'][1]:+.3f}]"
                                       if me.get("cindex_gain") is not None and me.get("cindex_gain_ci95") else None)}
    if extra.get("expr"):
        x = extra["expr"]
        head["score depends on expression (shuffle replay, post hoc)"] = (
            f"final: {x['final'].get('outcome')}" + (f" · commit: {x['commit'].get('outcome')}" if x.get("commit") else ""))
    if not me.get("valid"):
        head["status"] = f"invalid: {me.get('invalid_reason')}"
    hrows = "".join(f"<tr><th>{E(k)}</th><td>{E(str(v))}</td></tr>" for k, v in head.items() if v is not None)
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>{E(model)} {E(name)}</title><style>{CSS}</style></head>
<body><p><a href="index.html">← all runs</a></p>
<h1><span style="color:{mcol}">{E(mname)}</span> · {E(short)} · seed {E(head['seed'])}</h1>
<p class=sub>{E(long)} · {E(str(d))}</p><table class=head>{hrows}</table>
<p class=mut>Rows after the gene-name reveal are shaded. Known-list genes are bold. Grey “= SYMBOL” is the answer
key, not shown to the model before the reveal. Text in “thought”, “declared” and “saw” is verbatim.</p>
{strip(cells, link=True)}{LEGEND}
<p class=mut>One line per call; click a line to open what the model thought, declared, ran and saw.</p>
{''.join(rows)}
</body></html>"""
    return page, {**head, "file": f"{model}_{name}.html", "model_key": model, "arm_key": arm, "cells": cells}


CH_COL = {"expression": "#3f86e0", "clinical": "#77746e", "both": "#9a6ee0", "none": "#262a30"}


def strip(cells: list[dict], link: bool = False, href: str = "", w: int = 22, h: int = 22) -> str:
    """One square per call. Fill = data that reached an analysis call (expression / clinical / both / none);
    ★ = known markers selected by name; × = rejected by the harness; dot = on the path to the result;
    blue bar = commit locked; orange bar = gene names revealed; black frame = final submission."""
    W = w * len(cells) + 4
    out = [f"<svg width='{W}' height='{h + 12}' class=strip>"]
    for i, c in enumerate(cells):
        x = 2 + i * w
        ch = c["chans"]
        fill = CH_COL["both"] if len(ch) == 2 else CH_COL.get(ch[0], CH_COL["none"]) if ch else CH_COL["none"]
        tip = E(f"call {c['step']} · {c['name']} · {c['purpose'][:120]} · data: {', '.join(ch) or '-'} · "
                f"methods: {', '.join(c['fams']) or '-'}")
        a0, a1 = (f"<a href='{href}#c{c['step']}'>", "</a>") if (link or href) else ("", "")
        stroke = "#f2f2f2" if c["submit"] else "#121417"
        out.append(f"{a0}<rect x='{x}' y='6' width='{w - 3}' height='{h - 3}' rx='3' fill='{fill}' "
                   f"stroke='{stroke}' stroke-width='{2 if c['submit'] else 1}'><title>{tip}</title></rect>{a1}")
        if c["phase"] == "after":
            out.append(f"<rect x='{x}' y='{h + 5}' width='{w - 3}' height='3' fill='#f0b429' opacity='.5'/>")
        if c["known_sel"]:
            out.append(f"<text x='{x + (w - 3) / 2}' y='{6 + h / 2 + 3}' text-anchor='middle' font-size='12' "
                       f"fill='#f0b429' font-weight='700'>★</text>")
        elif c["rejected"]:
            out.append(f"<text x='{x + (w - 3) / 2}' y='{6 + h / 2 + 3}' text-anchor='middle' font-size='12' "
                       f"fill='#ff6b6b' font-weight='700'>×</text>")
        elif c["fed"]:
            out.append(f"<circle cx='{x + (w - 3) / 2}' cy='{6 + (h - 3) / 2}' r='2.6' fill='#ffffff'/>")
        if c["commit"]:
            out.append(f"<rect x='{x + w - 3}' y='0' width='3' height='{h + 10}' fill='#5aa0ff'/>")
        if c["reveal"]:
            out.append(f"<rect x='{x + w - 3}' y='0' width='3' height='{h + 10}' fill='#f0b429'/>")
    out.append("</svg>")
    return "".join(out)


LEGEND = ("<div class=legend><span><i style='background:#3f86e0'></i>expression analysed</span>"
          "<span><i style='background:#77746e'></i>clinical analysed</span>"
          "<span><i style='background:#9a6ee0'></i>both</span><span><i style='background:#262a30;border:1px solid #3a3f46'></i>no data analysed</span>"
          "<span><b style='color:#f0b429'>★</b> known markers selected by name</span>"
          "<span><b style='color:#ff6b6b'>×</b> rejected by harness</span><span>◦ on the path to the result</span>"
          "<span><i style='background:#5aa0ff;width:3px'></i> commit locked</span>"
          "<span><i style='background:#f0b429;width:3px'></i> names revealed (amber underline = after)</span>"
          "<span><i style='border:2px solid #f2f2f2;background:transparent'></i> final submission</span></div>")


CSS = """
:root{--bg:#121417;--panel:#1b1e22;--line:#2b2f35;--ink:#e4e4e1;--ink2:#b9bcc2;--mut:#8f939a}
body{font-family:Arial,Helvetica,sans-serif;background:var(--bg);color:var(--ink);margin:20px;font-size:13px}
a{color:#7fb2ff} h1{font-size:19px;margin:4px 0} h2{color:var(--ink)} .sub{color:var(--mut);margin-top:0}
.mut{color:var(--mut);font-size:12px}
table.head th{text-align:left;padding:2px 12px 2px 0;color:var(--mut);font-weight:600} table.head td{padding:2px 0}
.stp{font-weight:700;font-size:14px;color:var(--ink)}
pre{white-space:pre-wrap;margin:3px 0;font-size:11.5px;color:var(--ink2)}
pre.out{background:#191c20;padding:6px;border:1px solid var(--line);border-radius:4px}
pre.tx{background:#172030;padding:6px;border-radius:4px} pre.code{background:#0c0d0f;color:#d6d6d6;padding:8px;border-radius:4px}
.th b,.obs b{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.03em}
table.kv th{text-align:left;color:var(--mut);font-weight:600;padding:1px 8px 1px 0;vertical-align:top;font-size:11.5px}
table.kv td{font-size:12px;padding:1px 0;color:var(--ink2)}
.small{font-size:12px;margin:3px 0;color:var(--ink2)} .col{display:inline-block;margin:0 4px 0 0}
.col.known{font-weight:700;color:#f0b429}
.hid{color:#6d7178;font-size:11px} .obs{margin:4px 0;padding:3px 8px;border-left:3px solid var(--line)}
.tag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;margin:0 4px 4px 0;color:#fff}
.rej{background:#b84a47}.lock{background:#2f6fd0}.rev{background:#c98a1b}.subm{background:#55595f}.fed{background:#3f7d3a}
.err{background:#6b6f75}
details summary{cursor:pointer;color:#7fb2ff;font-size:11.5px}
details.row{border-top:1px solid var(--line)} details.row>summary{color:var(--ink);font-size:13px;padding:6px 4px;list-style:none}
details.row>summary::-webkit-details-marker{display:none} details.row.after{background:#201d15}
details.row>summary:hover{background:#1f2328} details.row[open]>summary{background:#1d2a3d}
.tool{color:var(--mut);font-size:11px;margin-right:6px} .purp{margin:0 6px;color:var(--ink)}
.ch{display:inline-block;font-size:10.5px;padding:0 5px;border-radius:3px;margin-right:3px;color:#fff}
.ch.expression{background:#3f86e0}.ch.clinical{background:#77746e}.ch.outcome{background:#4a4e55}.ch.kn{background:#b07f12}
.grid{display:grid;grid-template-columns:1.2fr 1fr 1.1fr 1.2fr;gap:12px;padding:8px 6px 14px;background:var(--panel)}
.grid h4{margin:0 0 4px;font-size:11px;color:var(--mut);text-transform:uppercase}
.legend{font-size:11.5px;color:var(--ink2);margin:6px 0 12px} .legend span{margin-right:14px;white-space:nowrap}
.legend i{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:-1px;margin-right:4px}
svg.strip a rect:hover{opacity:.75}
.lane{display:flex;align-items:center;gap:8px;margin:3px 0} .lane .lab{width:150px;font-size:12px;text-align:right}
.lane .lab a{color:var(--ink2);text-decoration:none} .grp{margin:16px 0 4px;font-weight:700}
table.idx th{color:var(--mut)} table.idx td{color:var(--ink2);border-bottom:1px solid var(--line)!important}
"""


def index_page(heads: list[dict], batch: Path) -> str:
    """Overview: one lane per run (a square per call), grouped by model and arm, then the run table."""
    lanes = []
    for m in ("sonnet55", "gpt61sol"):
        mname, mcol = MODEL[m]
        for a in "fsb":
            short, long = ARM[a]
            lanes.append(f"<div class=grp><span style='color:{mcol}'>{E(mname)}</span> · {E(short)} "
                         f"<span class=mut>{E(long)}</span></div>")
            for h in sorted((h for h in heads if h["model_key"] == m and h["arm_key"] == a), key=lambda h: int(h["seed"])):
                g = h.get("held-out gain [95% interval]") or h.get("status") or ""
                lanes.append(f"<div class=lane><div class=lab><a href='{E(h['file'])}'>seed {E(h['seed'])}</a></div>"
                             f"{strip(h['cells'], href=h['file'], w=16, h=16)}<span class=mut>{E(g.split(' [')[0])}</span></div>")
    rows = []
    for m in ("sonnet55", "gpt61sol"):
        for a in "fsb":
            for h in sorted((h for h in heads if h["model_key"] == m and h["arm_key"] == a), key=lambda h: int(h["seed"])):
                rows.append("<tr>" + "".join(f"<td>{E(str(h.get(k, '') or ''))}</td>" for k in
                            ("model", "arm", "seed", "tool calls", "commit at call", "gene names revealed at call",
                             "features listed at commit", "features listed at final",
                             "known / unknown genes listed (final)", "first selection of ≥5 known markers by name, call",
                             "score depends on expression (shuffle replay, post hoc)", "held-out gain [95% interval]"))
                            + f"<td><a href='{E(h['file'])}'>open</a></td></tr>")
    cols = ["model", "arm", "seed", "calls", "commit @", "reveal @", "features @commit", "features @final",
            "known/unknown (final)", "★ known markers by name @", "depends on expression", "gain", ""]
    return (f"<!doctype html><html><head><meta charset=utf-8><title>E2 trajectories</title><style>{CSS}"
            "table.idx td,table.idx th{padding:3px 8px;text-align:left;font-size:12px}</style>"
            f"</head><body><h1>E2 trajectories</h1><p class=sub>{E(str(batch))} · one square per tool call, left to right; "
            "hover for what it was, click to open that call</p>"
            f"{LEGEND}{''.join(lanes)}<h2 style='font-size:15px;margin-top:26px'>Runs</h2>"
            f"<table class=idx><tr>{''.join(f'<th>{c}</th>' for c in cols)}</tr>{''.join(rows)}</table></body></html>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?", default="results/_archive/e2_free_pilots_2026-12-15/e2_free_hidden_vs_visible")
    ap.add_argument("--out", default="analysis/e2/trajectories")
    a = ap.parse_args(argv)
    batch, out = Path(a.batch), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    heads = []
    for d in sorted(batch.glob("*/*/*_aml_s*")):
        if not (d / "events.jsonl").exists():
            continue
        xp = d / "expr_dependence.json"          # scripts/audit/expr_dependence.py (post hoc shuffle replay)
        page, head = episode_page(d, {"expr": json.loads(xp.read_text()) if xp.exists() else None})
        (out / head["file"]).write_text(page)
        heads.append(head)
    (out / "index.html").write_text(index_page(heads, batch))
    print(out / "index.html", len(heads), "runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
