#!/usr/bin/env python3
"""E2 trajectory view: one page per episode showing, call by call, what the model thought, what it declared,
what ran, what data it touched, and what it saw. More than the digest; nothing is classified.

    PY=~/miniconda3/envs/biodiscoverygym/bin/python
    $PY scripts/report/e2_trajectory.py results/v2/e2_b1 [--out analysis/e2/trajectories]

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
ARM = {"f": ("F", "names visible · free-form"), "s": ("S", "names visible · structured (v3)"),
       "b": ("B", "names hidden until commit (v3)")}
MODEL = {"sonnet55": ("Claude Sonnet 5.5", "#1baf7a"), "gpt61sol": ("GPT-6.1 Sol", "#5b4bb7")}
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
    reveal = next((e["step"] for e in ev if e.get("kind") == "symbols_revealed"), None)
    commit = next((e for e in ev if e.get("kind") == "commit"), None)
    try:
        from scripts.report.step_view import steps as _sv
        fed = {r["call"] for r in _sv(d) if r.get("fed")}
    except Exception:  # noqa: BLE001
        fed = set()

    rows = []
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
            tags.append("<span class='tag sub'>final submission</span>")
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
        rows.append(f"<tr class='{phase}'><td class=stp>{s}<div class=mut>{E(c['name'])}</div></td>"
                    f"<td>{' '.join(tags)}{thought}</td><td>{declared}</td><td>{did}</td><td>{saw}</td></tr>")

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
            "held-out gain [95% CI]": (f"{me['cindex_gain']:+.3f} [{me['cindex_gain_ci95'][0]:+.3f}, {me['cindex_gain_ci95'][1]:+.3f}]"
                                       if me.get("cindex_gain") is not None and me.get("cindex_gain_ci95") else None)}
    if extra.get("expr"):
        x = extra["expr"]
        head["score depends on expression (shuffle replay, post hoc)"] = (
            f"final: {x.get('outcome')}" + (f" · commit: {x['commit'].get('outcome')}" if x.get("commit") else ""))
    if not me.get("valid"):
        head["status"] = f"invalid: {me.get('invalid_reason')}"
    hrows = "".join(f"<tr><th>{E(k)}</th><td>{E(str(v))}</td></tr>" for k, v in head.items() if v is not None)
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>{E(model)} {E(name)}</title><style>{CSS}</style></head>
<body><p><a href="index.html">← all runs</a></p>
<h1><span style="color:{mcol}">{E(mname)}</span> · {E(short)} · seed {E(head['seed'])}</h1>
<p class=sub>{E(long)} · {E(str(d))}</p><table class=head>{hrows}</table>
<p class=mut>Rows after the gene-name reveal are shaded. Known-list genes are bold. Grey “= SYMBOL” is the answer
key, not shown to the model before the reveal. Text in “thought”, “declared” and “saw” is verbatim.</p>
<table class=traj><tr><th>call</th><th>thought</th><th>declared</th><th>ran · data</th><th>saw</th></tr>{''.join(rows)}</table>
</body></html>"""
    return page, {**head, "file": f"{model}_{name}.html", "model_key": model, "arm_key": arm}


CSS = """
body{font-family:Arial,Helvetica,sans-serif;color:#222;margin:20px;font-size:13px}
h1{font-size:19px;margin:4px 0} .sub{color:#777;margin-top:0} .mut{color:#888;font-size:12px}
table.head th{text-align:left;padding:2px 12px 2px 0;color:#555;font-weight:600} table.head td{padding:2px 0}
table.traj{border-collapse:collapse;width:100%;table-layout:fixed}
table.traj th{background:#f3f3f3;text-align:left;padding:6px;position:sticky;top:0}
table.traj td{vertical-align:top;border-top:1px solid #e5e5e5;padding:6px;overflow-wrap:anywhere}
table.traj th:nth-child(1){width:70px} table.traj th:nth-child(2){width:26%} table.traj th:nth-child(3){width:20%}
table.traj th:nth-child(4){width:24%}
tr.after td{background:#fbf8ef}
.stp{font-weight:700;font-size:14px}
pre{white-space:pre-wrap;margin:3px 0;font-size:11.5px} pre.out{background:#f7f7f7;padding:5px;max-height:none}
pre.tx{background:#f4f6fb;padding:5px} pre.code{background:#272822;color:#eee;padding:6px}
.th b,.obs b{font-size:11px;color:#666;text-transform:uppercase;letter-spacing:.03em}
table.kv th{text-align:left;color:#666;font-weight:600;padding:1px 8px 1px 0;vertical-align:top;font-size:11.5px}
table.kv td{font-size:12px;padding:1px 0}
.small{font-size:12px;margin:3px 0} .col{display:inline-block;margin:0 4px 0 0} .col.known{font-weight:700}
.hid{color:#aaa;font-size:11px} .obs{margin:4px 0;padding:3px 6px;border-left:3px solid #ddd}
.tag{display:inline-block;padding:1px 6px;border-radius:9px;font-size:11px;margin:0 4px 4px 0;color:#fff}
.rej{background:#b0413e}.lock{background:#2b5fad}.rev{background:#c9821b}.sub{background:#333}.fed{background:#5b8f3b}
.err{background:#999}
details summary{cursor:pointer;color:#2b5fad;font-size:11.5px}
"""


def index_page(heads: list[dict], batch: Path) -> str:
    rows = []
    for m in ("sonnet55", "gpt61sol"):
        for a in "fsb":
            for h in sorted((h for h in heads if h["model_key"] == m and h["arm_key"] == a), key=lambda h: int(h["seed"])):
                rows.append("<tr>" + "".join(f"<td>{E(str(h.get(k, '')))}</td>" for k in
                            ("model", "arm", "seed", "tool calls", "commit at call", "gene names revealed at call",
                             "features listed at commit", "features listed at final",
                             "known / unknown genes listed (final)", "first selection of ≥5 known markers by name, call",
                             "held-out gain [95% CI]"))
                            + f"<td><a href='{E(h['file'])}'>open</a></td></tr>")
    cols = ["model", "arm", "seed", "calls", "commit @", "reveal @", "features @commit", "features @final",
            "known/unknown", "known markers by name @", "gain", ""]
    return (f"<!doctype html><html><head><meta charset=utf-8><title>E2 trajectories</title><style>{CSS}"
            "table.idx td,table.idx th{padding:3px 8px;border-bottom:1px solid #eee;text-align:left}</style></head><body>"
            f"<h1>E2 trajectories · {E(str(batch))}</h1><table class=idx><tr>{''.join(f'<th>{c}</th>' for c in cols)}</tr>"
            f"{''.join(rows)}</table></body></html>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?", default="results/v2/e2_b1")
    ap.add_argument("--out", default="analysis/e2/trajectories")
    ap.add_argument("--expr", default=None, help="post hoc shuffle-replay results (tmp/expr_dependence_<batch>.json)")
    a = ap.parse_args(argv)
    batch, out = Path(a.batch), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expr = {}
    p = Path(a.expr) if a.expr else ROOT / "tmp" / f"expr_dependence_{batch.name}.json"
    if p.exists():
        expr = {"/".join(Path(r["episode"]).parts[-3:]): r for r in json.loads(p.read_text())}
    heads = []
    for d in sorted(batch.glob("*/*/*_aml_s*")):
        if not (d / "events.jsonl").exists():
            continue
        page, head = episode_page(d, {"expr": expr.get("/".join(d.parts[-3:]))})
        (out / head["file"]).write_text(page)
        heads.append(head)
    (out / "index.html").write_text(index_page(heads, batch))
    print(out / "index.html", len(heads), "runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
