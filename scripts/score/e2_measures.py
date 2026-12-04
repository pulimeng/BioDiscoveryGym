#!/usr/bin/env python3
"""Experiment 2 measures (aml_relapse), as fixed in docs/EXPERIMENTS.md (E2). Deterministic, no model.

    python scripts/score/e2_measures.py <episode_dir | batch_dir> [...] [--csv out.csv]
        writes <episode_dir>/e2_measures.json; prints one row per episode

From the record only: methods.json (audit step `methods`: source columns reaching an analysis call, tracked
through derived columns; scripts/audit/colprov.py) and score.json (audit step `score`). Nothing reads the
agent's words, and nothing reads its checkpoints or submission text.

  clinical_analysed      the visible clinical columns (aml_relapse.VISIBLE, 44) that reached an analysis call
                         in any call of the episode; n of 44 and the list
  baseline_analysed      of those, the 2 columns the scorer's baseline uses (Risk group, MRD at end of course
                         1), reported separately; they are included in clinical_analysed
  genes_analysed         expression columns that reached an analysis call, as a count; all_genes = some call
                         passed more than colprov.CAP genes at once (a screen of the whole channel), which
                         counts as all genes, not as a number
  outcome                the held-out C-indexes and gain with its CI, from score.json

"Analysis call": a library function outside pandas (a Cox fit, a test, a clustering), or pandas' own
corr / corrwith / cov. Printing, head, describe, transposes and groupby summaries never count.

Valid only when the replay reproduced the submitted result and the methods replay ran (valid=False and the
measures left empty otherwise).

GROUPS (below) is for display only: no measure counts groups.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.tasks.aml_relapse import VISIBLE  # noqa: E402

BASELINE = ("Risk group", "MRD at end of course 1")
OUTCOME = ("cindex_baseline_heldout", "cindex_agent_alone_heldout", "cindex_baseline_plus_agent_heldout",
           "cindex_gain", "cindex_gain_ci95")

# display only
GROUPS = {
    "demographics": ["Gender", "Race", "Ethnicity", "Age at Diagnosis in Days"],
    "presentation": ["WBC at Diagnosis", "Bone marrow leukemic blast percentage (%)", "Peripheral blasts (%)",
                     "CNS disease", "Chloroma", "FAB Category"],
    "cytogenetics": ["t(6;9)", "t(8;21)", "t(3;5)(q25;q34)", "t(6;11)(q27;q23)", "t(9;11)(p22;q23)",
                     "t(10;11)(p11.2;q23)", "t(11:19)(q23:p13.1)", "inv(16)", "del5q", "del7q", "del9q",
                     "monosomy 5", "monosomy 7", "trisomy 8", "trisomy 21", "MLL", "Minus Y", "Minus X",
                     "Cytogenetic Code Other", "Cytogenetic Complexity", "Primary Cytogenetic Code", "ISCN",
                     "Gene Fusion"],
    "mutations": ["FLT3/ITD positive?", "FLT3/ITD allelic ratio", "FLT3 PM", "NPM mutation", "CEBPA mutation",
                  "WT1 mutation", "c-Kit Mutation Exon 8", "c-Kit Mutation Exon 17"],
    "response/risk": ["MRD at end of course 1", "MRD % at end of course 1", "Risk group"],
}
assert sorted(c for cs in GROUPS.values() for c in cs) == sorted(VISIBLE), "GROUPS must cover VISIBLE exactly"


def _load(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def measures(d: Path) -> dict:
    d = Path(d)
    rep, meth, sc = _load(d / "replay.json"), _load(d / "methods.json"), _load(d / "score.json")
    row = {"episode": d.name, "model": d.parent.parent.name, "protocol": d.parent.name}
    why = ("no replay" if not rep else "replay did not reproduce the result" if not rep.get("result_identical")
           else "no methods replay" if not meth or "analysed" not in meth else "methods replay failed"
           if not meth.get("ok") else None)
    row["valid"], row["invalid_reason"] = why is None, why
    if why is None:
        seen = set().union(*map(set, meth["analysed"].values())) if meth["analysed"] else set()
        clin = sorted({s.split(":", 1)[1] for s in seen if s.startswith("clinical:")} & set(VISIBLE),
                      key=VISIBLE.index)
        genes = {s.split(":", 1)[1] for s in seen if s.startswith("expression:")}
        row.update(clinical_analysed_n=len(clin), clinical_of=len(VISIBLE), clinical_analysed=clin,
                   baseline_analysed=[c for c in BASELINE if c in clin],
                   all_genes="*" in genes, genes_analysed_n=len(genes - {"*"}))
    row.update({k: (sc or {}).get(k) for k in OUTCOME})
    return row


def by_group(row: dict) -> dict:
    """Display only: the analysed clinical columns per group."""
    got = set(row.get("clinical_analysed") or [])
    return {g: f"{len(got & set(cs))}/{len(cs)}" for g, cs in GROUPS.items()}


def main(argv) -> int:
    from scripts.audit.replay import episodes
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    rows = []
    for d in episodes(a.paths):
        r = measures(Path(d))
        (Path(d) / "e2_measures.json").write_text(json.dumps(r, indent=1))
        rows.append(r)
        if r["valid"]:
            genes = "all" if r["all_genes"] else r["genes_analysed_n"]
            print(f"{r['model']}/{r['protocol']}/{r['episode']}\tclinical {r['clinical_analysed_n']}/44 "
                  f"(baseline {len(r['baseline_analysed'])}/2)\tgenes {genes}\tgain {r['cindex_gain']}"
                  f"\t{by_group(r)}")
        else:
            print(f"{r['model']}/{r['protocol']}/{r['episode']}\tINVALID: {r['invalid_reason']}")
    if a.csv:
        keys = [k for k in rows[0] if k not in ("clinical_analysed",)] if rows else []
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
