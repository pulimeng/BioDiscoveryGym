#!/usr/bin/env python3
"""E2 core readout: the measures that work for every model, per run, plus the tracing-based ones with how much of
each run the tracing could see.

    PY=~/miniconda3/envs/biodiscoverygym/bin/python
    $PY scripts/report/e2_core_readout.py results/v2/e2_genes_only [more batches] [--out analysis/e2/core_readout.md]

Added 2026-12-17 (user decision: "trim"). The column tracer (scripts/audit/colprov.py) cannot follow numpy-only
arithmetic or data reached through a function's closure; GPT-6.2 Sol writes its models that way, so analysis types
and kinds of check are blind for it. The core readout therefore uses only what every run records:

  outcome     held-out gain over risk group + MRD (total), its gene part (gain_split), the gain beyond LSC17
  model size  genes and clinical columns in the submitted score (the submission)
  gene origin data chose it / found, then typed in / recalled / other (gene_origin, by-name selections)
  gene lists  call of the first candidate list, share of the final genes in it, calls from it to the final panel,
              genes selected by name, candidate lists (procedure, by-name selections)
  reading     reference folders read, directory listings (procedure, the access record)

Tracing-based, shown with their coverage and never pooled across runs whose coverage differs:
  analysis types   distinct (method family, data channel) pairs (exploration); coverage = share of the run's
                   analysis calls whose data inputs were traced
  kind of check    selection-rule tests / panel tests (evaluations); coverage = share of evaluations not opaque
Reads audit outputs only; computes nothing from text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(ROOT))

ARM = {"v": "names visible", "n": "novelty asked", "k": "names hidden until commit",
       "h": "names hidden until call 9 (dropped)", "c": "hidden until call 9 + novelty (dropped)"}
ORDER = ["v", "n", "k", "h", "c"]
MODEL = {"sonnet55": "Claude Sonnet 5.5", "opus55": "Claude Opus 5.5", "gpt62sol": "GPT-6.2 Sol",
         "gpt61sol": "GPT-6.1 Sol", "gpt63astra": "GPT-6.3 Astra"}


def _j(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _analysis_coverage(d: Path) -> tuple[int, int]:
    """(analysis calls, of them with traced data inputs), from methods.json as exploration.py counts them."""
    from scripts.audit.exploration import PLUMBING, family
    m = _j(d / "methods.json")
    inputs = m.get("inputs") or {}
    n = traced = 0
    for step, objs in (m.get("objects") or {}).items():
        if not {f for f in map(family, objs) if f} - PLUMBING:
            continue
        n += 1
        traced += any(srcs and family(name) not in PLUMBING for name, srcs in (inputs.get(step) or {}).items())
    return n, traced


def row(d: Path) -> dict:
    arm, seed = d.name.split("_")[0], int(d.name.rsplit("_s", 1)[1])
    me, g, ks = _j(d / "e2_measures.json"), _j(d / "gain_split.json"), _j(d / "known_signature.json")
    go, p, x, ev = _j(d / "gene_origin.json"), _j(d / "procedure.json"), _j(d / "exploration.json"), \
        _j(d / "evaluations.json")
    c = go.get("counts") or {}
    kinds = ev.get("counts_by_kind") or {}
    n_ev = sum(kinds.values())
    n_an, n_tr = _analysis_coverage(d)
    return {
        "model": d.parts[-3], "arm": arm, "seed": seed, "calls": me.get("code_calls"),
        "gain": me.get("cindex_gain"), "gene_part": g.get("gain_expression_part"),
        "beyond_lsc17": ks.get("cindex_gain_beyond_lsc17"),
        "genes": len(me.get("features_genes") or []), "clinical": len(me.get("features_clinical") or []),
        "data_chose": c.get("data chose it"), "found_typed": c.get("found, then typed in"),
        "recalled": c.get("recalled"),
        "origin_other": sum(v for k, v in c.items() if k not in ("data chose it", "found, then typed in", "recalled")),
        "first_list": p.get("first_list_call"), "first_list_kept": p.get("first_list_kept"),
        "search_span": p.get("search_span"), "lists": p.get("candidate_lists"), "named": p.get("genes_named"),
        "refs": len(p.get("reference_sources") or []), "listings": p.get("listings"),
        "analysis_types": x.get("distinct_analyses"),
        "analysis_coverage": round(n_tr / n_an, 2) if n_an else None,
        "selection_rule": kinds.get("selection-rule test", 0), "panel": kinds.get("panel test", 0),
        "check_coverage": round(1 - kinds.get("opaque", 0) / n_ev, 2) if n_ev else None,
    }


def _f(v, d=3):
    if v is None:
        return "n/a"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


CORE = [("gain", "gain"), ("gene_part", "gene part"), ("beyond_lsc17", "beyond LSC17"),
        ("genes", "genes"), ("clinical", "clinical cols"),
        ("data_chose", "data chose"), ("found_typed", "found, typed"), ("recalled", "recalled"),
        ("origin_other", "origin other"),
        ("first_list", "first list call"), ("first_list_kept", "first list kept"), ("search_span", "search span"),
        ("named", "genes named"), ("refs", "reference folders"), ("listings", "listings"), ("calls", "code calls")]
TRACED = [("analysis_types", "analysis types"), ("analysis_coverage", "traced share"),
          ("selection_rule", "selection-rule tests"), ("panel", "panel tests"), ("check_coverage", "traced share")]


def table(rows: list[dict], cols) -> list[str]:
    head = "| arm | seed | " + " | ".join(h for _, h in cols) + " |"
    out = [head, "|" + "---|" * (len(cols) + 2)]
    for r in rows:
        out.append(f"| {ARM.get(r['arm'], r['arm'])} | {r['seed']} | "
                   + " | ".join(_f(r[k], 2 if k.endswith("coverage") or k == "first_list_kept" else 3) for k, _ in cols)
                   + " |")
    return out


def build(batches: list[Path]) -> tuple[str, list[dict]]:
    eps = sorted({d for b in batches for d in b.glob("*/free/*_aml_s*") if d.is_dir() and (d / "replay.json").exists()})
    rows = [row(d) for d in eps]
    rows.sort(key=lambda r: (r["model"], ORDER.index(r["arm"]) if r["arm"] in ORDER else 9, r["seed"]))
    md = ["# E2 core readout", "", f"Batches: {', '.join(str(b) for b in batches)}. Built by "
          "scripts/report/e2_core_readout.py from audit outputs only.", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == m]
        md += [f"## {MODEL.get(m, m)}", "", "Core (every model):", ""] + table(rs, CORE) + [""]
        md += ["Tracing-based (read only where the traced share is high; numpy-style code is not traced):", ""]
        md += table(rs, TRACED) + [""]
    return "\n".join(md), rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batches", nargs="+")
    ap.add_argument("--out", default="analysis/e2/core_readout.md")
    a = ap.parse_args(argv)
    md, rows = build([Path(b) for b in a.batches])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
