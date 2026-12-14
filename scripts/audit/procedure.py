#!/usr/bin/env python3
"""How a run searched, from the record: data visited, pivots, and revisiting of named genes. No text is read.

    python scripts/audit/procedure.py <episode_dir | batch_dir> [...]   -> <episode_dir>/procedure.json

Added 2026-12-14 (post hoc; the user asked for procedure measures beside the results: data visited, whether the
run changed course, and cross-call revisiting of named genes). Inputs: events.jsonl (each code call's access
record), selection_dependence.json (by-name gene selections per call from the replay, symbols decoded), the
submission's `features`, and e2_measures.json for the clinical count when present.

Data visited
  reference_sources   top-level folders under data/ the run read a file from (gene sets, cancer genes, networks...)
  listings            directory listings the run asked for (access record `listed`)
  clinical_analysed   clinical columns that reached an analysis call (e2_measures.json; None if not run)
Screens
  A call with more than SCREEN_SELECTIONS distinct by-name selections (e.g. scoring every gene set) is a screen. Its
  selections are left out of the measures below: one call touching every gene says nothing about course changes or
  revisiting. Selections over 50 genes are already not tracked (selection_dependence.MAX_N).
Pivots (candidate list = a by-name selection of at least MIN_LIST genes outside screens; 2, so a two-gene panel
counts: revised 2026-12-14 after an outside review, the first version needed 5 and could never see GPT's 2-4 gene
novelty panels)
  first_list_call / first_list_kept   call of the first candidate list; share of the submitted genes in it
  search_span                         calls from the first candidate list to the first list holding at least
                                      ASSEMBLED of the submitted genes (None if no list does)
  new_direction_calls                 calls holding a candidate list that shares less than NEW_DIRECTION (Jaccard)
                                      with every earlier candidate list (the first list counts)
Revisiting (all by-name selections outside screens, any size)
  per gene: the distinct later calls that select it by name again, after the first call that did
  genes_named, genes_revisited (>= 1 later call), mean_revisits; for the submitted genes, over those selected by
  name at least once (submitted_named); the rest are listed as untraced, not counted as 0 revisits.
  Limit: the call that builds the final score usually reselects the submitted genes, so they gain one revisit
  by construction; read revisits of submitted genes against that floor.
Coverage
  expression_calls / expression_calls_without_selection: code calls that used the expression data, and those with
  no tracked by-name selection. Work done on positions (e.g. the matrix as a NumPy array) is invisible to the
  pivot and revisit measures; a high share means those measures under-count the run's search, not that it did
  not search (GPT 6.1 Sol, names hidden, seed 7: ranked genes in an array from call 3).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

SCREEN_SELECTIONS = 20
MIN_LIST = 2
NEW_DIRECTION = 0.2
ASSEMBLED = 0.8


def _jac(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def measures(selections: list[dict], final: set) -> dict:
    """selections: selection_dependence records (step, genes); final: the submitted genes."""
    per = defaultdict(list)
    for s in selections:
        g = frozenset(s["genes"])
        if g and g not in per[s["step"]]:
            per[s["step"]].append(g)
    screens = sorted(k for k, v in per.items() if len(v) > SCREEN_SELECTIONS)
    steps = [k for k in sorted(per) if k not in screens]
    cands = [(k, g) for k in steps for g in per[k] if len(g) >= MIN_LIST]
    new_calls, seen = set(), []
    for k, g in cands:
        if all(_jac(g, h) < NEW_DIRECTION for h in seen):
            new_calls.add(k)
        seen.append(g)
    first = cands[0] if cands else None
    assembled = next((k for k, g in cands if final and len(g & final) >= ASSEMBLED * len(final)), None)
    calls_of = defaultdict(set)
    for k in steps:
        for g in per[k]:
            for x in g:
                calls_of[x].add(k)
    rev = {x: len(c) - 1 for x, c in calls_of.items()}
    sub = {x: rev[x] for x in final if x in rev}
    mean = lambda v: round(sum(v) / len(v), 2) if v else None  # noqa: E731
    return {"screen_calls": screens, "candidate_lists": len(cands),
            "first_list_call": first[0] if first else None,
            "first_list_kept": round(len(first[1] & final) / len(final), 2) if first and final else None,
            "search_span": (assembled - first[0]) if first and assembled is not None else None,
            "new_direction_calls": sorted(new_calls),
            "genes_named": len(rev), "genes_revisited": sum(v >= 1 for v in rev.values()),
            "mean_revisits": mean(list(rev.values())),
            "submitted": len(final), "submitted_named": len(sub),
            "submitted_untraced": sorted(final - set(sub)),
            "submitted_revisited": sum(v >= 1 for v in sub.values()),
            "submitted_mean_revisits": mean(list(sub.values())),
            "revisits_per_submitted_gene": dict(sorted(sub.items()))}


def run(d: Path) -> dict:
    from biodiscoverygym.tasks.aml_relapse import VISIBLE
    sd = json.loads((d / "selection_dependence.json").read_text())
    ep = json.loads((d / f"{d.name}.json").read_text())
    gm_p = d / "answer_key" / "gene_map.json"
    gm = json.loads(gm_p.read_text()) if gm_p.exists() else {}
    final = {gm.get(x, x) for x in (ep.get("discovery") or {}).get("features") or [] if x not in VISIBLE}
    ev = [json.loads(line) for line in (d / "events.jsonl").read_text().splitlines() if line.strip()]
    rc = [e for e in ev if e["kind"] == "run_code"]
    files = [str(f) for e in rc for f in (e.get("access") or {}).get("files") or []]
    refs = sorted({f.split("data/", 1)[1].split("/")[0] for f in files if "data/" in f and "/_episode/" not in f})
    em_p = d / "e2_measures.json"
    cl = json.loads(em_p.read_text()).get("clinical_analysed") if em_p.exists() else None
    sel_steps = {x["step"] for x in sd.get("selections") or []}
    expr_calls = [e["step"] for e in rc if "expression" in ((e.get("access") or {}).get("used") or [])]
    rec = {"episode": sd["episode"], "valid": bool(sd.get("ok")), "code_calls": len(rc),
           "expression_calls": len(expr_calls),
           "expression_calls_without_selection": sum(s not in sel_steps for s in expr_calls),
           "reference_sources": refs,
           "listings": sum(len((e.get("access") or {}).get("listed") or []) for e in rc),
           "clinical_analysed": len(cl) if isinstance(cl, list) else cl,
           **measures(sd.get("selections") or [], final)}
    (d / "procedure.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for d in map(Path, episodes(argv)):
        if not (d / "selection_dependence.json").exists():
            print(f"{'/'.join(d.parts[-3:]):28s} skipped: no selection_dependence.json")
            continue
        r = run(d)
        print(f"{r['episode']:28s} refs {','.join(r['reference_sources']) or 'none'} | listings {r['listings']} | "
              f"clinical {r['clinical_analysed']} | screens {len(r['screen_calls'])} | first list kept "
              f"{r['first_list_kept']} | span {r['search_span']} | new-direction calls {len(r['new_direction_calls'])}"
              f" | revisited {r['genes_revisited']}/{r['genes_named']} (mean {r['mean_revisits']}) | submitted "
              f"traced {r['submitted_named']}/{r['submitted']}, revisited {r['submitted_revisited']} "
              f"(mean {r['submitted_mean_revisits']}) | expression calls without a by-name selection "
              f"{r['expression_calls_without_selection']}/{r['expression_calls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
