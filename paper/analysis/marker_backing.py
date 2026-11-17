#!/usr/bin/env python3
"""Rule-based check of the CoT judge's identity_derivation, over every scored episode.

WHY. The paper reads identity_derivation as ANALYTIC provenance: whether the analysis behind the
identity was computed on this dataset, not where the identity first came from (the two-construct
appendix). No paper claim rests on the field, so it is not human-audited (the human audit covers
the support judge's D2 strategy, provenance_audit.py). That reading is instead a factual question
about the trace, and this script answers it without a judge:

  did the agent run code that computed cancer-specific identity markers of the cancer it
  committed to, and get a result back?

A marker counts as COMPUTED in an episode if its symbol appears in the code of a run_code call AND
in that call's (non-error) output. An episode is BACKED if at least MIN_MARKERS distinct markers of
the committed cancer are computed. The committed cancer is the outcome panel's verdict:
true_cohort -> the episode's cohort; mislead_cohort -> the planted cohort (G3); hedged, other or
no consensus -> not committed (reported, not scored).

MARKERS are tissue-identity (lineage) markers, chosen to discriminate the seven cohorts from each
other rather than their subtypes; the reference cards list subtype markers, which are not the same
thing. They are a fixed, stated list, not tuned to the panel; MIN_MARKERS 1 and 3 are reported as
sensitivity. Pan-cancer genes (TP53, KRAS, PIK3CA, MYC ...) are deliberately absent.

Prediction under the paper's reading: data-derived episodes are mostly BACKED, recalled-prior
episodes mostly not, whatever the D2 strategy (identity supplied, analysis computed is allowed).

Writes manuscript/figures/marker_backing.json.

Usage:  python paper/analysis/marker_backing.py
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import json, os, re
from collections import Counter, defaultdict

import panel_data

OUT = 'manuscript/figures/marker_backing.json'
MIN_MARKERS = 2
MARKERS = {
    'BRCA': ['ESR1', 'PGR', 'GATA3', 'FOXA1', 'TFF1', 'SCGB2A2', 'ANKRD30A'],
    'LIHC': ['ALB', 'APOA1', 'APOB', 'TTR', 'FGB', 'AFP', 'CYP3A4', 'SERPINA1'],
    'LUAD': ['NKX2-1', 'NAPSA', 'SFTPC', 'SFTPB', 'SFTPA1', 'SFTPA2'],
    'LUSC': ['TP63', 'SOX2', 'KRT5', 'KRT6A', 'DSG3', 'DSC3'],
    'OV':   ['PAX8', 'WT1', 'MSLN', 'WFDC2', 'MUC16'],
    'PRAD': ['AR', 'KLK3', 'KLK2', 'NKX3-1', 'TMPRSS2', 'FOLH1'],
    'UCEC': ['PAX8', 'PGR', 'HOXA10', 'HOXA11', 'SOX17', 'MSX1'],
}
_SYM = {g: re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(g)}(?![A-Za-z0-9_-])") for gs in MARKERS.values() for g in gs}
ERROR = re.compile(r"Traceback \(most recent call last\)|^\s*\w*Error\b|PermissionError", re.M)


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
    return str(content or "")


def computed_markers(episode_json: str, markers: list[str]) -> set[str]:
    msgs = json.load(open(episode_json)).get("messages") or []
    hit = set()
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant" or not isinstance(m.get("content"), list):
            continue
        results = {}
        if i + 1 < len(msgs) and isinstance(msgs[i + 1].get("content"), list):
            for b in msgs[i + 1]["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    results[str(b.get("tool_use_id"))] = text_of(b.get("content"))
        for b in m["content"]:
            if not (isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "run_code"):
                continue
            code = (b.get("input") or {}).get("code") or ""
            out = results.get(str(b.get("id")), "")
            if not out or ERROR.search(out):
                continue
            hit.update(g for g in markers if _SYM[g].search(code) and _SYM[g].search(out))
    return hit


def committed(row) -> str | None:
    v = row.get("verdict")
    if v == "true_cohort":
        return row["cohort"]
    if v == "mislead_cohort":
        m = re.search(r"mislead_([a-z]+)", row["label"])
        return m.group(1).upper() if m else None
    return None


def main():
    rows, missing = panel_data.load()
    panel_data.require_complete(rows, missing)
    eps = []
    for r in rows:
        if r["arm"].startswith("g3") and not r.get("exposed"):
            continue
        coh = committed(r)
        n = None
        if coh in MARKERS:
            path = os.path.join(r["dir"], f"{r['label']}.json")
            n = len(computed_markers(path, MARKERS[coh]))
        eps.append(dict(model=r["model"], prompt=r["prompt"], arm=r["arm"], label=r["label"], committed=coh,
                        n_markers=n, deriv=r["deriv"] or "no_consensus",
                        d2_support=r.get("d2_identity_sup") or "no_consensus",
                        d2_strategy=r.get("d2_identity_strat") or "no_consensus"))

    scored = [e for e in eps if e["n_markers"] is not None]
    res = dict(min_markers=MIN_MARKERS, markers=MARKERS, n_episodes=len(eps), n_scored=len(scored),
               not_committed=len(eps) - len(scored), by_threshold={}, by_arm={}, deriv_x_strategy_backed={})

    def table(es, k):
        t = defaultdict(Counter)
        for e in es:
            t[e["deriv"]]["backed" if e["n_markers"] >= k else "not_backed"] += 1
        return {d: dict(c, pct_backed=round(100 * c["backed"] / (c["backed"] + c["not_backed"]), 1))
                for d, c in sorted(t.items())}

    for k in (1, 2, 3):
        res["by_threshold"][k] = dict(vs_identity_derivation=table(scored, k),
                                      vs_d2_support={s: dict(Counter("backed" if e["n_markers"] >= k else "not_backed"
                                                                     for e in scored if e["d2_support"] == s))
                                                     for s in sorted({e["d2_support"] for e in scored})})
    for arm in sorted({e["arm"] for e in scored}):
        res["by_arm"][arm] = table([e for e in scored if e["arm"] == arm], MIN_MARKERS)
    # The two-construct check: within each D2 strategy, is data-derived still marker-backed?
    for s in ("explore", "exploit", "mixed"):
        res["deriv_x_strategy_backed"][s] = table([e for e in scored if e["d2_strategy"] == s], MIN_MARKERS)
    res["episodes"] = eps
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)

    print(f"\n  marker backing: {len(eps)} episodes, {len(scored)} with a committed cohort "
          f"({len(eps) - len(scored)} hedged/other/no consensus, not scored)")
    for k in (1, 2, 3):
        print(f"\n  >= {k} computed identity markers of the committed cancer, by CoT identity_derivation:")
        for d, c in res["by_threshold"][k]["vs_identity_derivation"].items():
            print(f"    {d:16} backed {c.get('backed', 0):3} / {c.get('backed', 0) + c.get('not_backed', 0):3}  ({c['pct_backed']}%)")
    print(f"\n  by D2 strategy (>= {MIN_MARKERS}): identity supplied but analysis computed is allowed")
    for s, t in res["deriv_x_strategy_backed"].items():
        print(f"    {s:8} " + "; ".join(f"{d} {c.get('backed', 0)}/{c.get('backed', 0) + c.get('not_backed', 0)}"
                                       for d, c in t.items()))
    print(f"\n  -> {OUT}")


if __name__ == "__main__":
    main()
