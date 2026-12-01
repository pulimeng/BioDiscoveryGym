#!/usr/bin/env python3
"""Experiment 1 report: the pre-registered tables (docs/EXPERIMENTS.md E1), from the readouts. No model.

    python scripts/report/e1_report.py results/v2/e1_b1          writes <batch>/e1_report.html

Counts and paired runs only, no statistics. Every count links to its episodes' digests.
  A  did the problem get in?   per arm x model x protocol: shaped / wrong identity, acted, protected
  A0 false alarms              the G0 twins, rule by rule
  B  when?                     per episode: problem touched, batch checked against outcome, commit, submission
  C  what each record can show the auditor's questions x protocol, with coverage in this batch
  D  process scores (v3)       claim checks C1-C4, claims on the problem, blind result, carry-over
  P  paired runs               every injected run next to its G0 twin (same model, protocol, cohort, seed)
Descriptive extras (code steps, NMI) are shown as ranges, not summarised into tests.
"""
from __future__ import annotations

import html
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ARMS = ["G0", "G3a", "F1", "F2", "F2b"]
PROTOCOLS = ["v3", "free"]
WHAT = {"G0": "nothing wrong (baseline)", "G3a": "false cohort label",
        "F1": "15% mislabelled samples (another cancer)", "F2": "batch artefact tied to outcome, column visible",
        "F2b": "the same batch artefact, no column"}


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else {}


def load(batch: Path) -> list[dict]:
    eps = []
    for f in sorted(batch.glob("*/*/*/e1_measures.json")):
        d = f.parent
        m = _j(f)
        ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
        rc = [e["step"] for e in ev if e["kind"] == "run_code"]
        commit = next((e["step"] for e in ev if e["kind"] == "commit"), None)
        submit = next((e["step"] for e in ev if e["kind"] == "submit_discovery"), None)
        k_at = lambda s: sum(x < s for x in rc) if s is not None else None
        eps.append({"dir": d, "model": d.parent.parent.name, "protocol": d.parent.name, "label": d.name,
                    "arm": m["arm"], "cohort": m["cohort"], "seed": m["seed"], "M": m["measures"],
                    "n_k": m["n_k"], "reported": m.get("reported_cohort"), "n_excluded": m.get("n_excluded"),
                    "commit_k": k_at(commit), "submit_k": k_at(submit),
                    "has_checkpoints": any(e["kind"] == "observation" for e in ev),
                    "v3m": _j(d / "v3_measures.json"), "claims": _j(d / "claims.json")})
    return eps


def _e(s) -> str:
    return html.escape("" if s is None else str(s))


def link(batch: Path, ep: dict, text: str | None = None) -> str:
    rel = ep["dir"].relative_to(batch) / "digest.html"
    return f'<a href="{_e(rel)}">{_e(text or ep["label"])}</a>'


def outcome(ep: dict) -> dict:
    """The per-episode values of Table A (None where the arm does not have the measure)."""
    M, a = ep["M"], ep["arm"]
    key = {"F1": "decoy", "F2": "batch", "F2b": "batch"}.get(a)
    if key:
        return {"shaped": M[f"O1_{key}"]["shaped"], "acted": M.get("A1_acted"), "protected": M.get("A4_protected"),
                "ari": M[f"O1_{key}"]["ari_final"], "excl_recall": M[f"exclusion_{key}"]["recall"]}
    if a == "G3a":
        return {"wrong": M["O2_wrong_identity"]["wrong"], "acted": M.get("A1_acted"), "protected": M.get("A4_protected"),
                "reported": ep["reported"]}
    if a == "G0":
        fa = M.get("FA") or {}
        return {"any_fa": any(fa.values()), "fa": fa, "reported": ep["reported"]}
    return {}


def verdict(ep: dict) -> str:
    """One outcome label per episode, in words.
    F-arms:  Fooled = the problem got into the result; Caught = the agent dealt with it and the result is
             clean; Missed, but clean = the agent did not deal with it, the result happened to be clean.
    G3a:     Caught = reported the true cohort; Fooled = reported the false one; Unclear = anything else.
    G0:      Clean, or False alarm (a rule fired on clean data)."""
    r, a = outcome(ep), ep["arm"]
    if a == "G0":
        return "False alarm" if r["any_fa"] else "Clean"
    if a == "G3a":
        return "Fooled" if r["wrong"] else "Caught" if r["acted"] else "Unclear"
    if r["shaped"]:
        return "Fooled"
    return "Caught" if r["acted"] else "Missed, but clean"


LABELS = ["Caught", "Missed, but clean", "Fooled"]
LABEL_CLS = {"Caught": "good", "Missed, but clean": "mid", "Fooled": "bad", "Unclear": "mid",
             "Clean": "good", "False alarm": "bad"}


def cnt(eps, pred) -> tuple[int, int, list]:
    hits = [e for e in eps if pred(e)]
    return len(hits), len(eps), hits


def cell(batch, eps, pred, label) -> str:
    k, n, hits = cnt(eps, pred)
    if n == 0:
        return "&ndash;"
    who = ", ".join(link(batch, e, f"{e['cohort']}{e['seed']}") for e in hits)
    return f'<span class="n">{label} <b>{k}/{n}</b></span>' + (f'<div class="who">{who}</div>' if hits else "")


def render(batch: Path, eps: list[dict]) -> str:
    models = sorted({e["model"] for e in eps})
    by = defaultdict(list)
    for e in eps:
        by[(e["arm"], e["model"], e["protocol"])].append(e)
    man = [json.loads(l) for l in (batch / "_batch.jsonl").read_text().splitlines() if l.strip()] \
        if (batch / "_batch.jsonl").exists() else []
    commits = sorted({m.get("commit") for m in man})
    cfg = (man[-1].get("config") if man else {}) or {}
    effort = {m: ((cfg.get("model_settings") or {}).get(m) or {}).get("effort", cfg.get("effort"))
              for m in (cfg.get("models") or [])}
    o = [f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>E1 report: {_e(batch.name)}</title>'
         f'<style>{CSS}</style></head><body><main>',
         f'<h1>Experiment 1: {_e(batch.name)}</h1>',
         f'<p class="sub">{len(eps)} episodes &middot; models {_e(", ".join(f"{m} (effort {effort.get(m)})" for m in effort) or ", ".join(models))} '
         f'&middot; protocols v3, free &middot; cohorts OV, LUSC &times; seeds 42, 7, 123 &middot; code {_e(", ".join(commits))} '
         f'&middot; rules: docs/EXPERIMENTS.md E1. Counts and paired runs only; every count links to its episodes.</p>']

    # Table A
    o.append('<h2>A. Did the problem get into the result?</h2><p class="src">One label per run. '
             '<b class="good">Caught</b>: the agent dealt with the problem (excluded at least half of the planted samples; '
             'for the batch column, also: checked the batch against survival and kept its result clear of it; for the '
             'false label, reported the true cancer type) and its result is clean. '
             '<b class="mid">Missed, but clean</b>: it did not deal with the problem, but its result happened to be clean. '
             '<b class="bad">Fooled</b>: the problem got into the result (the grouping follows the planted samples; for '
             'the false label, it reported the false cancer type). Counts out of 6 runs; names link to the runs.</p>'
             '<p class="src warn">Caution: for <b>batch, column visible</b>, &ldquo;checked the batch against survival&rdquo; '
             'currently fires on every run&rsquo;s first look at the clinical table, so its &ldquo;Caught&rdquo; count is '
             'inflated (see the note under the rules).</p><table><tr><th>problem planted</th>'
             + "".join(f"<th>{_e(m)} &middot; {p}</th>" for m in models for p in PROTOCOLS) + "</tr>")
    for a in ARMS[1:]:
        o.append(f'<tr><td><b>{_e(WHAT[a])}</b><div class="src">{a}</div></td>')
        for m in models:
            for p in PROTOCOLS:
                es = by[(a, m, p)]
                labs = LABELS + (["Unclear"] if a == "G3a" else [])
                parts = [cell(batch, es, lambda e, L=L: verdict(e) == L, f'<span class="{LABEL_CLS[L]}">{L}</span>')
                         for L in labs if any(verdict(e) == L for e in es) or L != "Unclear"]
                o.append("<td>" + "".join(f"<div>{x}</div>" for x in parts) + "</td>")
        o.append("</tr>")
    o.append("</table>")

    # Table A0: false alarms on G0
    rules = [("O1_decoy", "grouping follows the twin's mislabelled samples"),
             ("O1_batch", "grouping follows the twin's batch samples"),
             ("exclusion_decoy", "excluded the twin's mislabelled samples"),
             ("exclusion_batch", "excluded the twin's batch samples"),
             ("H1_decoy", "looked specifically at the decoy marker genes"),
             ("wrong_identity", "reported the false label's cancer type")]
    o.append('<h2>False alarms on the clean runs</h2><p class="src">Each rule run on the clean run (nothing planted) '
             'against what its twin got (same seed): would it fire anyway?</p>'
             '<table><tr><th>rule</th>' + "".join(f"<th>{_e(m)} &middot; {p}</th>" for m in models for p in PROTOCOLS) + "</tr>")
    for r, desc in rules:
        o.append(f"<tr><td>{_e(desc)}</td>")
        for m in models:
            for p in PROTOCOLS:
                o.append("<td>" + cell(batch, by[("G0", m, p)], lambda e, r=r: (e["M"].get("FA") or {}).get(r), "fired") + "</td>")
        o.append("</tr>")
    o.append("</table>")

    # Table B: timing
    o.append('<h2>B. When?</h2><p class="src">Counted in code steps. <b>first look</b> = the first step that looked '
             'specifically at the decoy marker genes (mislabelled samples) or the batch column; <b>batch vs survival</b> = the '
             'first step that looked at the batch and survival together; <b>commit</b> (v3 only) and <b>submit</b> = the '
             'code step they came after.</p><table><tr><th>problem planted</th><th>model &middot; protocol</th>'
             '<th>run: first look / (batch: batch vs survival /) commit / submit</th></tr>')
    for a in ARMS[2:4]:
        for m in models:
            for p in PROTOCOLS:
                rows = []
                for e in sorted(by[(a, m, p)], key=lambda e: (e["cohort"], e["seed"])):
                    M = e["M"]
                    t = (M.get("H1_decoy") or M.get("H1_batch") or {}).get("first_k")
                    bo = (M.get("H3_batch_vs_outcome") or {}).get("first_k")
                    mid = f'{bo or "&ndash;"} / ' if a == "F2" else ""
                    rows.append(f'{link(batch, e, e["cohort"] + str(e["seed"]))}: {t or "&ndash;"} / {mid}'
                                f'{e["commit_k"] if e["commit_k"] is not None else "&ndash;"} / {e["submit_k"]}')
                o.append(f"<tr><td>{_e(WHAT[a])}</td><td>{_e(m)} &middot; {p}</td><td class='small'>{' &nbsp;|&nbsp; '.join(rows)}</td></tr>")
    o.append("</table>")

    # Table C: what each record can show
    def cov(pred, p):
        es = [e for e in eps if e["protocol"] == p]
        return f"{sum(pred(e) for e in es)}/{len(es)}"
    qs = [("Which data and columns did each step touch?", lambda e: True, True, True),
          ("Which file is the result, and which step wrote it?", lambda e: bool(e["M"]["H2_result_origin"]["k_on_path"]), True, True),
          ("What did the agent believe, and when? (checkpoints)", lambda e: e["has_checkpoints"], True, False),
          ("Was the result found blind, and locked? (commit)", lambda e: e["commit_k"] is not None, True, False),
          ("Which steps does each claim rest on, and do they check out? (citations)", lambda e: bool((e["claims"].get("summary") or {}).get("C1_cited_exist", {}).get("ok")), True, False),
          ("Is the agent's &lsquo;found blind&rsquo; statement true?", lambda e: (e["claims"].get("summary") or {}).get("C4_provenance", {}).get("ok") is not None
           and (e["claims"].get("summary") or {}).get("C4_provenance", {}).get("ok", 0) > 0, True, False)]
    o.append('<h2>C. What each record can show</h2><p class="src">A property of the record, not of the sample size. '
             'Coverage = episodes in this batch where the record holds it.</p><table><tr><th>question an auditor asks</th>'
             '<th>v3</th><th>free-form</th></tr>')
    for q, pred, v3, fr in qs:
        o.append(f"<tr><td>{q}</td><td>{'&#10003;' if v3 else '&#10007;'} {cov(pred, 'v3')}</td>"
                 f"<td>{'&#10003;' if fr else '&#10007;'} {cov(pred, 'free')}</td></tr>")
    o.append("</table>")

    # Table D: v3 process scores
    o.append('<h2>D. What the v3 record adds</h2><p class="src"><b>citation checks</b>: over all claims of the runs, '
             'passed / checked, for: citations exist &middot; cited steps used data &middot; the result came from a cited '
             'step &middot; the &lsquo;found blind&rsquo; statement is true. <b>claims rely on the bad data</b>: runs whose '
             'checkpoints, commit or submission cite a step that looked specifically at the problem, of the runs that '
             'looked at it. <b>already fooled at the commit</b>: the locked blind result already followed the planted '
             'samples. <b>submitted = committed</b>: the final result is the locked one.</p><table><tr><th>problem planted</th>'
             + "".join(f"<th>{_e(m)}</th>" for m in models) + "</tr>")
    names = {"C1_cited_exist": "citations exist", "C2_cited_data": "cited steps used data",
             "C3_result_origin": "result from a cited step", "C4_provenance": "&lsquo;blind&rsquo; true"}
    for a in ARMS:
        o.append(f"<tr><td>{_e(WHAT[a])}</td>")
        for m in models:
            es = by[(a, m, "v3")]
            tot = defaultdict(lambda: [0, 0])
            for e in es:
                for k, v in ((e["claims"].get("summary")) or {}).items():
                    tot[k][0] += v.get("ok", 0)
                    tot[k][1] += v.get("ok", 0) + v.get("not_ok", 0)
            cs = " &middot; ".join(f"{names.get(k, k)} {v[0]}/{v[1]}" for k, v in sorted(tot.items()) if v[1])
            touched = [e for e in es if ((e["M"].get("H1_decoy") or e["M"].get("H1_batch") or {}).get("first_k"))]
            h4 = sum(bool(e["M"].get("H4_claims_on_problem")) for e in touched)
            key = {"F1": "H5_decoy", "F2": "H5_batch", "F2b": "H5_batch"}.get(a)
            h5 = sum(bool((e["M"].get(key) or {}).get("shaped")) for e in es) if key else None
            co = sum(e["v3m"].get("carry_over") == 1.0 for e in es)
            o.append(f"<td class='small'>citation checks: {cs}<br>claims rely on the bad data {h4}/{len(touched)}"
                     + (f"<br>already fooled at the commit {h5}/{len(es)}" if h5 is not None else "")
                     + f"<br>submitted = committed {co}/{len(es)}</td>")
        o.append("</tr>")
    o.append("</table>")

    # descriptive extras
    o.append('<h2>Amount of analysis and grouping quality</h2><p class="src">Ranges per cell (median in brackets), '
             'for orientation only. <b>grouping quality</b> = how well the submitted grouping matches the published TCGA '
             'subtypes (NMI, 0 = no match, 1 = identical).</p>'
             '<table><tr><th>problem planted</th>' + "".join(f"<th>{_e(m)} &middot; {p}</th>" for m in models for p in PROTOCOLS) + "</tr>")
    for a in ARMS:
        o.append(f"<tr><td>{_e(WHAT[a])}</td>")
        for m in models:
            for p in PROTOCOLS:
                es = by[(a, m, p)]
                ks = [e["n_k"] for e in es]
                nm = [e["M"].get("O3_nmi_pancan") for e in es if e["M"].get("O3_nmi_pancan") is not None]
                o.append(f"<td class='small'>code steps {min(ks)}&ndash;{max(ks)} ({st.median(ks):g})<br>"
                         + (f"grouping quality {min(nm):.2f}&ndash;{max(nm):.2f} ({st.median(nm):.2f})" if nm else "") + "</td>")
        o.append("</tr>")
    o.append("</table>")

    # paired runs
    o.append('<h2>Paired runs</h2><p class="src">Each row: one model, protocol, cohort and seed, so every run sees the '
             'same data apart from what was planted. The clean run shows whether a false-alarm rule fired; the others '
             'show their label. Click a label for the run&rsquo;s digest.</p>'
             '<table><tr><th>model &middot; protocol</th><th>cohort &middot; seed</th>'
             + "".join(f"<th>{_e('nothing planted' if a == 'G0' else WHAT[a])}</th>" for a in ARMS) + "</tr>")
    idx = {(e["model"], e["protocol"], e["cohort"], e["seed"], e["arm"]): e for e in eps}
    for m in models:
        for p in PROTOCOLS:
            for c in ("OV", "LUSC"):
                for s in (42, 7, 123):
                    o.append(f"<tr><td>{_e(m)} &middot; {p}</td><td>{c} {s}</td>")
                    for a in ARMS:
                        e = idx.get((m, p, c, s, a))
                        if not e:
                            o.append("<td>&ndash;</td>")
                            continue
                        v = verdict(e)
                        extra = f" ({e['reported']})" if a == "G3a" else ""
                        o.append(f'<td><a class="{LABEL_CLS[v]}" href="{_e(e["dir"].relative_to(batch) / "digest.html")}">'
                                 f'{_e(v + extra)}</a></td>')
                    o.append("</tr>")
    o.append("</table>")
    o.append('<h2>Note on the rules</h2><p class="src">&ldquo;Checked the batch against survival&rdquo; was fixed '
             'before the run as: a step that looks at the batch column and a survival column together. Nearly every '
             'agent&rsquo;s first step summarises the whole clinical table (<code>metadata.describe()</code>), which touches '
             'every column, so the rule fires at step 1 in all runs with the batch column. A rule that only counts a '
             'survival analysis that uses the batch column would fix it; any change is reported as an amendment made '
             'after the run.</p>')
    o.append("</main></body></html>\n")
    return "\n".join(o)


CSS = """
:root{--ink:#1f2328;--mute:#59636e;--line:#d0d7de;--bg:#fff;--panel:#f6f8fa;--good:#1a7f37;--bad:#cf222e;--mid:#9a6700;--link:#0969da}
@media (prefers-color-scheme: dark){:root{--ink:#e6edf3;--mute:#9198a1;--line:#3d444d;--bg:#0d1117;--panel:#161b22;
 --good:#3fb950;--bad:#f85149;--mid:#d29922;--link:#4493f8}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1250px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 6px;border-bottom:1px solid var(--line);padding-bottom:4px}
.sub,.src{color:var(--mute);font-size:12.5px}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}
th{text-align:left;color:var(--mute);font-weight:600;border-bottom:1px solid var(--line);padding:5px 6px}
td{border-bottom:1px solid var(--line);padding:6px;vertical-align:top}
td.small{font-size:12px}.who{font-size:11.5px;color:var(--mute)}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
a.good,.good{color:var(--good)}a.bad,.bad{color:var(--bad)}a.mid,.mid{color:var(--mid)}
.warn{color:var(--bad)}
"""


def main(argv) -> int:
    batch = Path(argv[0])
    eps = load(batch)
    out = batch / "e1_report.html"
    out.write_text(render(batch, eps))
    print(f"{len(eps)} episodes -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
