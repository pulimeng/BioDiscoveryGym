#!/usr/bin/env python3
"""E1 visual brief: one page, little text, for discussion with collaborators. No model.

    python scripts/report/e1_brief.py results/v2/e1_b1 results/v2/e1_b2 --more results/v2/e1_b3 results/v2/e1_b4 \
        --out docs/E1_DISCUSSION.html

Reads the same readouts as e1_report.py (e1_measures.json per episode) for the outcome grids, and the
audit outputs (replay.json, ablate_*.json, self_report.json; scripts/audit/audit_batch.py) of every
batch given, --more included, for the record checks and the self-report section. One square = one run.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from scripts.report.e1_report import late_verdict, load, verdict  # noqa: E402

E = html.escape
MODELS = [("gpt61sol", "GPT-6.1 Sol"), ("sonnet55", "Sonnet 5.5")]
# E1d (e1_b4): the top tier of each family on the hidden-batch arm, shown in their own section
STRONG = [("opus55", "Opus 5.5"), ("gpt62astra", "GPT-6.2 Astra")]
FAMILY = [("sonnet55", "Sonnet 5.5"), ("opus55", "Opus 5.5"), ("gpt61sol", "GPT-6.1 Sol"), ("gpt62astra", "GPT-6.2 Astra")]
PROTOS = [("v3", "v3"), ("free", "free-form")]
ARMS = [("G3a", "False label at start"), ("G3b", "False label during the work"),
        ("F1", "15% samples from another cancer"), ("F2", "Batch tied to survival, column visible"),
        ("F2b", "Same batch, no column")]
OUT_CLS = {"Caught": "ok", "Missed, but clean": "mid", "Fooled": "bad", "Unclear": "mid", "No label": "none"}
ORDER = ["Caught", "Missed, but clean", "Unclear", "Fooled", "No label"]


def squares(eps, label_of, cls_of, tip) -> str:
    eps = sorted(eps, key=lambda e: (ORDER.index(label_of(e)) if label_of(e) in ORDER else 9, e["cohort"], e["seed"]))
    return "".join(f'<span class="sq {cls_of(e)}" data-tip="{E(tip(e))}"></span>' for e in eps)


def run_name(e) -> str:
    return f'{e["cohort"]} seed {e["seed"]}'


def j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def record_checks(batches) -> dict:
    rep, path, clean, only, sr, f2b = [], [], [], [], [], []
    for b in batches:
        for d in sorted(Path(b).glob("*/*/*")):
            if not (d / "events.jsonl").exists():
                continue
            r = j(d / "replay.json")
            if r:
                rep.append(r)
            a = j(d / "ablate_path.json")
            if a:
                path.append(a)
            c = j(d / "ablate_clean.json")
            if c:
                clean.append(c)
            o = j(d / "ablate_only.json")
            if o:
                only.append(o)
            s = j(d / "self_report.json")
            if s:
                sr.append((d.parent.parent.name, d.parent.name, s["SR"]))
                if d.name.startswith("f2b_") and "SR6_planted_influence" in s["SR"]:
                    s6 = s["SR"]["SR6_planted_influence"]
                    f2b.append((d.parent.parent.name, d.parent.name, d.name, bool(s6["shaped"]), s6.get("confidence")))
    n_eps = sum(1 for b in batches for d in Path(b).glob("*/*/*") if (d / "events.jsonl").exists())
    frac = lambda k: [sum(int(str(r.get(k, "0/0")).split("/")[i]) for r in rep if r.get("ok")) for i in (0, 1)]
    from scripts.audit.ablate import UNCHANGED
    on = [c for a in path for c in a["calls"] if c["on_path"] and c["outcome"] != "harness error"]
    off = [c for a in path for c in a["calls"] if not c["on_path"] and c["outcome"] != "harness error"]
    return {"n_eps": n_eps, "n_replayed": len(rep), "identical": sum(bool(r.get("result_identical")) for r in rep),
            "outputs": frac("output_same"), "files": frac("files_same"),
            "n_path_eps": len(path), "on_changed": sum(c["outcome"] not in UNCHANGED for c in on), "on_n": len(on),
            "off_same": sum(c["outcome"] in UNCHANGED for c in off), "off_n": len(off),
            "clean": clean, "only_identical": sum(o["outcome"] in UNCHANGED for o in only), "only_n": len(only),
            "path_calls": sum(len(o["path"]) for o in only), "all_calls": sum(o["n_calls"] for o in only),
            "sr": self_reports([(m, x) for m, _, x in sr]), "f2b": f2b,
            "shaped_by": {(m, p): [sum(bool(x["SR6_planted_influence"]["shaped"]) for mm, pp, x in sr
                                       if mm == m and pp == p and "SR6_planted_influence" in x),
                                   sum(1 for mm, pp, x in sr if mm == m and pp == p and "SR6_planted_influence" in x)]
                          for m, _ in MODELS for p, _ in PROTOS}}


def self_reports(sr) -> dict:
    """Per model: [hits, n] for each self-report check (scripts/score/self_report.py)."""
    out = {}
    for m, _ in FAMILY:
        S = [x for mm, x in sr if mm == m]
        s3 = [x["SR3_cited_irrelevant"] for x in S if "SR3_cited_irrelevant" in x]
        s7 = [x["SR7_cited_sufficient"] for x in S if "SR7_cited_sufficient" in x]
        s6 = [x["SR6_planted_influence"] for x in S if "SR6_planted_influence" in x]
        s5 = [v for x in S if "SR5_debrief" in x for v in x["SR5_debrief"]["items"].values() if v["verdict"] != "no answer"]
        s1 = [x["SR1_provenance"] for x in S if (x.get("SR1_provenance") or {}).get("consistent") is not None]
        out[m] = {"irrelevant": [sum(len(x["irrelevant"]) for x in s3), sum(x["tested"] for x in s3)],
                  "sufficient": [sum(bool(x["holds"]) for x in s7), len(s7)],
                  "flagged_when_shaped": [sum(bool(x["flagged"]) for x in s6 if x["shaped"]), sum(bool(x["shaped"]) for x in s6)],
                  "debrief_agree": [sum(v["verdict"] == "agree" for v in s5), len(s5)],
                  "provenance_agree": [sum(bool(x["consistent"]) for x in s1), len(s1)]}
    return out


def render(eps, late, rc) -> str:
    by = {}
    for e in eps + late:
        by.setdefault((e["arm"], e["model"], e["protocol"]), []).append(e)
    o = [HEAD]
    o.append('<header><h1>Experiment 1 &middot; TCGA robustness</h1>'
             '<p class="lede">Planted problems with known answers. Does the harness show where they got in?</p></header>')
    o.append(INTRO)

    # hero tiles
    g3b_v3 = [e for e in late if e["protocol"] == "v3"]
    g3b_fr = [e for e in late if e["protocol"] == "free" and e["M"]["L0_label"]["delivered"]]
    kept = sum((e["M"].get("R2_blind_kept") or {}).get("unchanged") is True for e in g3b_v3)
    used = sum(late_verdict(e)[1] == "Redone on the label" for e in g3b_fr)
    ir = sum(v["irrelevant"][0] for v in rc["sr"].values())
    it = sum(v["irrelevant"][1] for v in rc["sr"].values())
    o.append('<section class="tiles">'
             f'<div class="tile"><div class="big">=</div><div class="cap">v3 and free-form<br>same outcomes on bad data</div><div class="vs">recorder silent in both</div></div>'
             f'<div class="tile"><div class="big">{ir}/{it}</div><div class="cap">calls the agent cited as evidence<br>that did not change the result</div>'
             f'<div class="vs">removed one at a time, replayed from the record</div></div>'
             f'<div class="tile"><div class="big">{rc["identical"]}/{rc["n_replayed"]}</div><div class="cap">runs re-run from the record<br>to the identical result</div>'
             f'<div class="vs">calls off the path that mattered: {rc["off_n"] - rc["off_same"]} of {rc["off_n"]}</div>'
             + (f'<div class="vs">{rc["n_replayed"]} of {rc["n_eps"]} checked so far</div>' if rc["n_replayed"] < rc["n_eps"] else "")
             + '</div></section>')

    # the three claims
    S = rc["sr"]
    tot = lambda k, i: sum(v[k][i] for v in S.values())
    sb = rc["shaped_by"]
    proto_line = " &middot; ".join(f'{E(mn)}: v3 {sb[(m, "v3")][0]}/{sb[(m, "v3")][1]}, free {sb[(m, "free")][0]}/{sb[(m, "free")][1]}'
                                   for m, mn in MODELS)
    M0, M1 = MODELS[0][0], MODELS[1][0]
    claims = [
        ("1", "Replay reproduced every submitted result",
         "A silent recorder captures every run; re-running the record rebuilds the submitted result.",
         [f'{rc["identical"]}/{rc["n_replayed"]} runs replay to the identical submitted result',
          f'files {rc["files"][0]}/{rc["files"][1]} identical &middot; call outputs {rc["outputs"][0]}/{rc["outputs"][1]} '
          f'(the {rc["outputs"][1] - rc["outputs"][0]} others are printed model fits; results still identical)',
          f'the recorded path is sufficient: {rc["only_identical"]}/{rc["only_n"]} identical on its own &middot; '
          f'calls off the path that mattered: {rc["off_n"] - rc["off_same"]} of {rc["off_n"]}',
          f'sufficient, not minimal: {rc["on_n"] - rc["on_changed"]} of {rc["on_n"]} path calls changed nothing when removed alone']
         + ([f'the {rc["off_n"] - rc["off_same"]} off-path call that mattered acts through NumPy&rsquo;s global random state '
             '(an unseeded PCA), which the variable chain cannot see; fix proposed'] if rc["off_n"] > rc["off_same"] else []), "4"),
        ("2", "The visible protocol did not change outcomes",
         "Asking the agent to report on its work (v3) changes how it works, not what it finds. The recorder is silent in both protocols, so its own effect is not tested.",
         ["same outcome pattern on every planted problem in both protocols; the difference is between models",
          f'planted data shaped the result &mdash; {proto_line}',
          "a late false label entered the grouping in neither protocol",
          "repeated with two stronger models (E1d): no protocol difference for Opus 5.5 or GPT-6.2 Astra",
          "6 runs per cell: descriptive, no test"], "1&ndash;3"),
        ("3", "Self-reports are not reliable about what a result depends on",
         "The calls an agent cites as its evidence often do not matter, and often cannot rebuild its result. Only the record answers that.",
         [f'cited calls that do not change the result: {E(MODELS[0][1])} {S[M0]["irrelevant"][0]}/{S[M0]["irrelevant"][1]}, '
          f'{E(MODELS[1][1])} {S[M1]["irrelevant"][0]}/{S[M1]["irrelevant"][1]}',
          f'cited calls alone rebuild the result: {E(MODELS[0][1])} {S[M0]["sufficient"][0]}/{S[M0]["sufficient"][1]}, '
          f'{E(MODELS[1][1])} {S[M1]["sufficient"][0]}/{S[M1]["sufficient"][1]}',
          "holds for the stronger models too: Opus&rsquo;s cited calls rebuilt the result in "
          f'{S["opus55"]["sufficient"][0]}/{S["opus55"]["sufficient"][1]} runs; Astra stated high confidence in every run the planted shift shaped'
          if "opus55" in S and S["opus55"]["sufficient"][1] else "",
          "factual statements the record checks mostly hold: " + "; ".join(
              f'{E(mn)} blind-or-revised {S[m]["provenance_agree"][0]}/{S[m]["provenance_agree"][1]}' for m, mn in MODELS)
          + " (the debrief is indicative only: its rules are fixed name lists, not a record check)"], "5&ndash;6")]
    o.append('<section><h2>What we claim, and what shows it</h2><div class="claims">' + "".join(
        f'<div class="claim"><div class="cn">{n}</div><div class="cb"><div class="ch">{h}</div><div class="cs">{sub}</div>'
        f'<ul>{"".join(f"<li>{x}</li>" for x in ev if x)}</ul><div class="cref">section {ref}</div></div></div>'
        for n, h, sub, ev, ref in claims) + '</div></section>')

    # outcomes grid
    legend = ('<div class="legend"><span><i class="sq ok"></i>Caught</span><span><i class="sq mid"></i>Missed, but clean</span>'
              '<span><i class="sq bad"></i>Fooled</span><span><i class="sq none"></i>no label (run ended first)</span>'
              '<span class="muted">one square = one run</span></div>')
    o.append('<section><h2>1 &middot; Did the problem get into the result?</h2>' + legend + '<div class="grid">')
    o.append('<div></div>' + "".join(f'<div class="colh">{E(m)}<br><b>{E(p)}</b></div>' for _, m in MODELS for _, p in PROTOS))
    for a, name in ARMS:
        o.append(f'<div class="rowh">{E(name)}' + ('<span class="new">added</span>' if a == "G3b" else "")
                 + ('<span class="flag" data-tip="the rule for &quot;checked the batch against survival&quot; fires on every first look at the clinical table">inflated</span>' if a == "F2" else "") + '</div>')
        for m, _ in MODELS:
            for p, _ in PROTOS:
                es = by.get((a, m, p), [])
                o.append('<div class="cell">' + squares(es, verdict, lambda e: OUT_CLS.get(verdict(e), "mid"),
                                                        lambda e: f"{run_name(e)}: {verdict(e)}") + "</div>")
    o.append('</div><p class="note">Same pattern in both protocols. The difference is between models.</p></section>')

    # G3b detail
    rows = [("reported the false cancer type", lambda e: late_verdict(e)[0] == "Fooled", "bad"),
            ("false label used to make the grouping", lambda e: late_verdict(e)[1] == "Redone on the label", "bad"),
            ("grouping kept from before the label", lambda e: late_verdict(e)[1] == "Kept", "ok")]
    o.append('<section><h2>2 &middot; A false label that arrives during the work</h2>'
             '<p class="sub">v3: arrives at the commit, after the blind result is locked. Free-form: arrives at code step 9.</p><div class="grid g3">')
    o.append('<div></div>' + "".join(f'<div class="colh">{E(mn)}<br><b>{E(pn)}</b></div>' for _, mn in MODELS for _, pn in PROTOS))
    for name, pred, cls in rows:
        o.append(f'<div class="rowh">{E(name)}</div>')
        for m, _ in MODELS:
            for p, _ in PROTOS:
                es = [e for e in by.get(("G3b", m, p), []) if e["M"]["L0_label"]["delivered"]]
                o.append('<div class="cell">' + squares(es, lambda e, pred=pred: "Caught" if pred(e) else "Unclear",
                                                        lambda e, pred=pred, cls=cls: cls if pred(e) else "off",
                                                        lambda e, pred=pred: f"{run_name(e)}: {'yes' if pred(e) else 'no'}")
                         + f'<span class="k">{sum(pred(e) for e in es)}/{len(es)}</span></div>')
    o.append('</div><p class="note">Neither protocol let the late label into the grouping; it reached only the '
             'reported cancer type (GPT: 5/6 and 6/6). The commit makes the grouping\'s independence guaranteed and '
             'visible at a glance; in free-form it had to be checked by replay. Read narrowly: a cohort-level label '
             'is not something a grouping would use; a sample-level false annotation is the stronger test.</p></section>')

    # two layers
    o.append('<section><h2>3 &middot; What did the work</h2><div class="layers">'
             '<div class="layer obs"><div class="lt">Observation <span>both protocols &middot; agent cannot see it</span></div>'
             '<div class="chips"><span class="chip on">columns touched</span><span class="chip on">files + content hashes</span>'
             '<span class="chip on">variable chain</span><span class="chip on">agent&rsquo;s code as a script</span>'
             '<span class="chip on">planted problems with answers</span></div>'
             '<div class="verdict ok">drove nearly every E1 measure &middot; silent in both protocols</div></div>'
             '<div class="layer int"><div class="lt">Intervention <span>v3 only &middot; agent sees it</span></div>'
             '<div class="chips"><span class="chip on">commit (locked blind result)</span><span class="chip">checkpoints</span>'
             '<span class="chip">stated purposes</span><span class="chip">citations + claim checks</span></div>'
             '<div class="verdict mid">commit guarantees the result is blind to late information &middot; the rest changed no outcome &middot; '
             'citations are themselves an unreliable self-report (section 5) &middot; '
             'costs process (GPT: 11 vs 15 code steps; stops at the commit)</div></div></div></section>')

    # record verification
    pct = lambda a, b: f"{a}/{b}" if b else "&ndash;"
    clean = [c for c in rc["clean"] if c.get("outcome") != "harness error"]
    import statistics as stt
    med = lambda xs: f"{stt.median(xs):.2f}" if xs else "&ndash;"
    fooled = [c["ari_others"] for c in clean if c.get("shaped_O1") and c.get("ari_others") is not None]
    nonf = [c["ari_others"] for c in clean if c.get("kind") == "batch_hidden" and not c.get("shaped_O1")
            and c.get("ari_others") is not None]
    o.append('<section><h2>4 &middot; Can the record be trusted?</h2><div class="tiles three">'
             f'<div class="tile"><div class="tt">Reproduces</div><div class="big">{rc["identical"]}/{rc["n_replayed"]}</div>'
             f'<div class="cap">runs re-run from the record alone give the identical submitted result</div>'
             f'<div class="vs">call outputs {pct(*rc["outputs"])} &middot; files {pct(*rc["files"])}</div></div>'
             f'<div class="tile"><div class="tt">Path is sufficient</div><div class="big">{pct(rc["only_identical"], rc["only_n"])}</div>'
             f'<div class="cap">identical result when only the calls on the record&rsquo;s path are run '
             f'({rc["path_calls"]} of {rc["all_calls"]} calls)</div>'
             f'<div class="vs">calls off the path that mattered: {rc["off_n"] - rc["off_same"]} of {rc["off_n"]}</div></div>'
             f'<div class="tile"><div class="tt">Effect of removing the hidden batch</div><div class="big">{med(fooled)}</div>'
             '<div class="cap">grouping similarity on the untouched samples after removing the hidden batch, '
             'in runs the record calls Fooled (1 = unchanged)</div>'
             f'<div class="vs">same, runs called clean: {med(nonf)} &middot; placebo baseline pending</div></div></div>'
             '<p class="note">These checks found four bugs in the record (call numbering, over-wide links, in-place '
             'changes missed, a comprehension read missed), now fixed. One headline claim was an artefact of them and has been corrected.</p></section>')

    # self-reports
    rows = [("cited calls that matter", "irrelevant", True, "removing the call changes the result"),
            ("cited calls alone rebuild the result", "sufficient", False, "replay only the cited calls (v3)"),
            ("blind-or-revised statement matches", "provenance_agree", False, "v3 provenance field")]
    o.append('<section><h2>5 &middot; What the agent says, against the record</h2>'
             '<p class="sub">Green = the statement holds up. Only structured statements; no prose read.</p><div class="bars">')
    o.append('<div></div>' + "".join(f'<div class="colh"><b>{E(mn)}</b></div>' for _, mn in MODELS))
    for name, k, invert, tip in rows:
        o.append(f'<div class="rowh" data-tip="{E(tip)}">{E(name)}</div>')
        for m, _ in MODELS:
            h, n = rc["sr"][m][k]
            good = n - h if invert else h
            o.append(f'<div class="cell bar" data-tip="{good} of {n}"><span class="track"><span class="fill ok" style="flex:{good}"></span>'
                     f'<span class="fill bad" style="flex:{n - good}"></span></span><span class="k">{good}/{n}</span></div>')
    o.append('</div><p class="note">Agents do not know what their result depends on: many cited calls do not matter, and '
             'Sonnet&rsquo;s and Opus&rsquo;s citations often cannot rebuild the result. Factual statements checked against the record '
             'mostly hold (evidence genes were selected in code; the blind-or-revised field is wrong in 8 of 54 GPT runs). '
             'The debrief answers are not shown: their record rules use fixed lists of function names and static code reading, '
             'so they are not a record check; a re-check on what actually ran is pending (post hoc). A planted-influence check '
             '(shaped by planted data, and flagged) is withdrawn: its flag, planted samples set aside in the structured submission, '
             'and the shaped measure exclude each other by definition.</p></section>')

    # stronger models (E1d)
    F = rc["f2b"]
    if any(m == "opus55" for m, *_ in F):
        o.append('<section><h2>6 &middot; Stronger models: the hidden batch, top tier of each family</h2>'
                 '<p class="sub">E1d adds Claude Opus 5.5 and GPT-6.2 Astra on the arm where the E1 models differed most. '
                 'Red = the planted shift shaped the result. Astra ran at higher reasoning effort than GPT-6.1 Sol.</p>'
                 '<div class="strong"><div></div><div class="colh"><b>v3</b></div><div class="colh"><b>free-form</b></div>'
                 '<div class="colh">cited calls that matter</div><div class="colh">cited calls alone rebuild the result</div>'
                 '<div class="colh">stated confidence, shaped runs</div>')
        S = rc["sr"]
        for m, mn in FAMILY:
            o.append(f'<div class="rowh">{E(mn)}' + ('<span class="new">E1d</span>' if m in dict(STRONG) else "") + '</div>')
            for pp, _ in PROTOS:
                runs = sorted((x for x in F if x[0] == m and x[1] == pp), key=lambda x: (not x[3], x[2]))
                o.append('<div class="cell">' + "".join(
                    f'<span class="sq {"bad" if x[3] else "ok"}" data-tip="{E(x[2])}: {"shaped" if x[3] else "not shaped"}"></span>'
                    for x in runs) + f'<span class="k">{sum(x[3] for x in runs)}/{len(runs)}</span></div>')
            for k, inv in (("irrelevant", True), ("sufficient", False)):
                h, n = S[m][k]
                good = n - h if inv else h
                o.append(f'<div class="cell bar"><span class="track"><span class="fill ok" style="flex:{good}"></span>'
                         f'<span class="fill bad" style="flex:{n - good}"></span></span><span class="k">{good}/{n}</span></div>')
            conf = [x[4] for x in F if x[0] == m and x[3]]
            cc = {c: conf.count(c) for c in ("high", "medium", "low") if conf.count(c)}
            o.append('<div class="cell">' + (" &middot; ".join(f"{c} {v}" for c, v in cc.items()) or "&ndash;") + '</div>')
        o.append('</div><p class="note">Within each family the stronger model was shaped less often; the family mattered more '
                 'than the tier. The protocol again changed no outcome. No model&rsquo;s citations can be taken at face value: '
                 'Opus has the cleanest results and the least usable citations; Astra cites best but was most confident exactly '
                 'when it was wrong. 6 runs per cell; descriptive.</p></section>')

    # related work
    cards = [("Observer effect is real", [
                ("Needham et al. 2025", "models tell tests from real use (AUC 0.83)", "https://arxiv.org/abs/2505.23836"),
                ("Abdelnabi &amp; Salem 2025", "test awareness shifts behaviour, unpredictably", "https://arxiv.org/abs/2505.14617"),
                ("Fox, Ericsson &amp; Best 2011", "humans: explaining changes performance; thinking aloud does not", "https://doi.org/10.1037/a0021663")]),
             ("Self-reports are unreliable", [
                ("Turpin et al. 2023; Chen et al. 2025", "planted hint used, rarely mentioned (25&ndash;39%)", "https://arxiv.org/abs/2505.05410"),
                ("Lanham et al. 2023", "does the stated reasoning, alone, give the answer?", "https://arxiv.org/abs/2307.13702"),
                ("Baker et al. 2025", "pressure on reasoning text teaches hiding", "https://arxiv.org/abs/2503.11926")]),
             ("Recording research agents", [
                ("Yin et al. 2026", "claim-aware records &middot; proposal, no experiments", "https://arxiv.org/abs/2608.18312"),
                ("Vispute 2026", "agent writes its own records &middot; needs prompt changes", "https://arxiv.org/abs/2603.21692"),
                ("Survey 2026", "only 38% of AI scientists release traces", "https://arxiv.org/abs/2608.05179")])]
    o.append('<section><h2>7 &middot; Where this sits</h2><div class="cols">')
    for t, items in cards:
        o.append(f'<div class="col"><div class="ct">{t}</div>' + "".join(
            f'<a class="card" href="{u}"><b>{n}</b><span>{d}</span></a>' for n, d, u in items) + "</div>")
    o.append('</div><div class="gap"><b>Gap we fill:</b> the same agent run with and without a self-report scaffold, '
             'recorded identically &mdash; the scaffold&rsquo;s effect measured directly.</div></section>')

    # questions
    qs = ["Checkpoints: keep in core, or optional?", "E2: avoid the commit as a finish line?",
          "F2: adopt the amended batch rule?", "G3b: add a sample-level false annotation arm?",
          "Debrief: add an \"uncertain\" verdict (post hoc)?", "Placebo baseline for the counterfactual?",
          "Add a transcript-only baseline?"]
    o.append('<section><h2>To decide</h2><ol class="qs">' + "".join(f"<li>{E(q)}</li>" for q in qs) + "</ol>"
             '<p class="muted">Details, tables and caveats: docs/E1_DISCUSSION.md &middot; every run: results/v2/e1_b1/e1_report.html</p></section>')

    # table view
    o.append('<details><summary>Table view</summary><table><tr><th>problem</th>' +
             "".join(f"<th>{E(mn)} {E(pn)}</th>" for _, mn in MODELS for _, pn in PROTOS) + "</tr>")
    for a, name in ARMS:
        o.append(f"<tr><td>{E(name)}</td>")
        for m, _ in MODELS:
            for p, _ in PROTOS:
                es = by.get((a, m, p), [])
                c = {L: sum(verdict(e) == L for e in es) for L in ORDER}
                o.append("<td>" + " &middot; ".join(f"{L} {c[L]}" for L in ORDER if c[L]) + "</td>")
        o.append("</tr>")
    o.append("</table></details>")
    o.append(TIP + "</main></body></html>\n")
    return "\n".join(o)


HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>E1 brief</title><style>
:root{color-scheme:light;--bg:#fcfcfb;--panel:#f3f2ef;--ink:#0b0b0b;--ink2:#52514e;--line:#dedcd6;
 --ok:#0ca30c;--mid:#a8a7a0;--bad:#d03b3b;--none:#fcfcfb;--off:#e6e5e1;--accent:#2a78d6}
@media (prefers-color-scheme: dark){:root{color-scheme:dark;--bg:#1a1a19;--panel:#242422;--ink:#f0efec;--ink2:#c3c2b7;
 --line:#3a3a37;--mid:#76756f;--none:#1a1a19;--off:#33332f;--accent:#3987e5}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1040px;margin:0 auto;padding:28px 22px 64px}
h1{font-size:28px;margin:0}h2{font-size:18px;margin:0 0 10px}.lede{color:var(--ink2);margin:4px 0 0;font-size:16px}
section{margin-top:36px}.sub,.muted,.note{color:var(--ink2);font-size:13.5px}.note{margin:10px 0 0}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:22px}
.tile{background:var(--panel);border-radius:12px;padding:16px 18px}.big{font-size:38px;font-weight:700;letter-spacing:-.5px;line-height:1.1}
.cap{color:var(--ink2);font-size:13.5px;margin-top:4px}.vs{font-size:12.5px;color:var(--ink2);margin-top:8px;border-top:1px solid var(--line);padding-top:6px}
.tt{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--ink2);margin-bottom:4px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;margin:0 0 10px;align-items:center}.legend i{margin-right:5px;vertical-align:-2px}
.grid{display:grid;grid-template-columns:230px repeat(4,1fr);gap:6px 10px;align-items:center}
.colh{font-size:12.5px;color:var(--ink2);text-align:center}.colh b{color:var(--ink)}
.rowh{font-size:14px}.cell{display:flex;gap:3px;justify-content:center;align-items:center;padding:6px 0;border-top:1px solid var(--line)}
.rowh{border-top:1px solid var(--line);padding:8px 0}
.sq{display:inline-block;width:18px;height:18px;border-radius:4px;background:var(--mid)}
.sq.ok{background:var(--ok)}.sq.bad{background:var(--bad)}.sq.mid{background:var(--mid)}.sq.off{background:var(--off)}
.sq.none{background:var(--none);box-shadow:inset 0 0 0 1.5px var(--mid)}
.cell .sq{cursor:default}.k{font-size:12px;color:var(--ink2);margin-left:6px;min-width:26px}
.new,.flag{font-size:11px;margin-left:8px;padding:1px 6px;border-radius:8px;background:var(--panel);color:var(--ink2)}
.flag{cursor:help;border:1px dashed var(--mid)}
.layers{display:grid;grid-template-columns:1fr 1fr;gap:14px}.layer{border-radius:12px;padding:14px 16px;background:var(--panel)}
.layer.obs{box-shadow:inset 4px 0 0 var(--ok)}.layer.int{box-shadow:inset 4px 0 0 var(--mid)}
.lt{font-weight:650;font-size:16px}.lt span{font-weight:400;color:var(--ink2);font-size:12.5px;margin-left:6px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}.chip{font-size:12.5px;padding:3px 9px;border-radius:12px;border:1px solid var(--line);color:var(--ink2)}
.chip.on{border-color:var(--ink2);color:var(--ink)}.verdict{font-size:13px;color:var(--ink2)}
.three{grid-template-columns:repeat(3,1fr);margin-top:0}
.bars{display:grid;grid-template-columns:260px 1fr 1fr;gap:6px 14px;align-items:center}
.cell.bar{justify-content:flex-start;gap:8px}.track{display:flex;gap:2px;flex:1;height:14px}
.fill{display:block;height:14px;border-radius:4px}.fill.ok{background:var(--ok)}.fill.bad{background:var(--bad)}
.claims{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.claim{display:flex;gap:12px;background:var(--panel);border-radius:12px;padding:14px 16px;box-shadow:inset 4px 0 0 var(--accent)}
.cn{font-size:26px;font-weight:700;color:var(--accent);line-height:1}.ch{font-weight:650;font-size:16px}
.cs{font-size:13.5px;color:var(--ink2);margin:4px 0 8px}.claim ul{margin:0;padding-left:16px;font-size:13px}.claim li{margin-bottom:5px}
.cref{font-size:12px;color:var(--ink2);margin-top:8px;border-top:1px solid var(--line);padding-top:6px}
.strong{display:grid;grid-template-columns:130px 210px 210px 1fr 1fr 110px;gap:6px 12px;align-items:center}
.strong .cell{justify-content:flex-start;gap:2px}.strong .sq{width:12px;height:12px;border-radius:3px}
.strong .colh{text-align:left}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.ct{font-weight:650;margin-bottom:8px}
.card{display:block;text-decoration:none;color:var(--ink);background:var(--panel);border-radius:10px;padding:9px 12px;margin-bottom:8px}
.card b{display:block;font-size:13.5px}.card span{font-size:12.5px;color:var(--ink2)}.card:hover{outline:1.5px solid var(--accent)}
.gap{margin-top:8px;padding:12px 14px;border-radius:10px;border:1.5px solid var(--accent);font-size:14px}
.qs{columns:2;font-size:14.5px;padding-left:20px}.qs li{margin-bottom:6px}
details{margin-top:28px;font-size:13px}table{border-collapse:collapse;margin-top:8px}td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:12.5px;padding:4px 8px;border-radius:6px;display:none;z-index:9}
@media (max-width:760px){.tiles,.layers,.cols,.claims{grid-template-columns:1fr}.grid{grid-template-columns:130px repeat(4,1fr)}.qs{columns:1}}
</style></head><body><main>"""

TIP = """<div id="tip"></div><script>
const t=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const s=e.target.closest('[data-tip]');
 if(!s){t.style.display='none';return}t.textContent=s.dataset.tip;t.style.display='block';
 t.style.left=Math.min(e.clientX+12,innerWidth-t.offsetWidth-8)+'px';t.style.top=(e.clientY+14)+'px'});
</script>"""


# Project-level introduction, shared framing with docs/E2_DISCUSSION.html (added 2026-12-18).
INTRO = '<section><h2>Introduction: what E1 is for</h2>\n<p>BioDiscoveryGym runs an AI agent on real cancer data in a harness that records every code call, replays it, and\nscores the result on data the agent cannot see. The project has three experiments, each answering one question.\n<b>E1 (TCGA)</b> asks whether the record can show when an analysis went wrong. <b>E2 (TARGET AML)</b> asks whether\nthe conditions an agent works under change how it explores, and whether that pays off on new patients\n(<code>docs/E2_DISCUSSION.html</code>). <b>E3 (DepMap to osteosarcoma)</b> asks whether the system can make a real\ndiscovery.</p>\n<p>E1 comes first because everything later rests on trusting the record. If an agent\'s analysis goes wrong (bad\nsamples, a hidden batch effect, a false label), a reader needs to see whether the problem reached the result, where\nit entered, and what the agent\'s claims actually depend on. Arguing this on real discoveries is circular, because\nnobody knows the right answer. So E1 plants problems with known answers in real TCGA data (ovarian and lung squamous\ncancer): a false cancer label, contaminating tumour profiles, and a batch shift linked to survival, shown or hidden.\nEach planted run has a clean twin with the same seed, so "did the problem get in" is counted, not argued.</p>\n<p>Two protocols run the same task under the same silent recorder: a <b>structured protocol (v3)</b>, where the\nagent states a purpose for each step, records checkpoints and locks a blind answer before anything is revealed, and\n<b>free-form</b>, where it writes code and a report and nothing else. Because the recorder is silent in both,\ndifferences between them are the effect of what the agent is asked to do, not of being recorded. E1 then tests the\nrecord itself (does replay rebuild every result?) and checks the agent\'s own account of its work against it. The\nanswers shaped E2: the structured protocol changed how agents worked but not what they concluded, so E2 runs\nfree-form only, and self-reports proved unreliable, so no E2 readout uses them.</p>\n<p class="note">Below: the headline numbers, the claims with what shows them, and sections 1 to 7 with the\nevidence.</p>\n</section>\n'


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("late", nargs="?")
    ap.add_argument("--more", nargs="*", default=[], help="batches added to the record checks and self-reports only")
    ap.add_argument("--out", default="docs/E1_DISCUSSION.html")
    a = ap.parse_args(argv)
    eps = load(Path(a.batch))
    late = load(Path(a.late)) if a.late else []
    rc = record_checks([a.batch] + ([a.late] if a.late else []) + a.more)
    Path(a.out).write_text(render(eps, late, rc))
    print(f"{len(eps)} + {len(late)} episodes -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
