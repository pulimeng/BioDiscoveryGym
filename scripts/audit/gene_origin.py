#!/usr/bin/env python3
"""Did the data choose the submitted genes? Per submitted gene, from the replay counterfactual; and the tokens spent
on calculation where it did not.

    python scripts/audit/gene_origin.py <episode_dir | batch_dir> [...]   -> <episode_dir>/gene_origin.json

Added 2026-12-11 (post hoc, prereg addendum 5). Why: a run can compute for twenty calls and submit a list it had in
mind from the start; shuffle the expression and it submits the same genes. Its calculation did not decide the
choice. Needs selection_dependence.json (scripts/audit/selection_dependence.py). Each submitted gene is traced to
the first call that picked it by name:
  data chose it        that pick was data-driven (it changes when expression is permuted across patients)
  found, then typed in the pick was fixed (written into the code), but an earlier tool result named the gene
                       (exact token lookup): the data showed it first, the model typed it in
  recalled             the pick was fixed and nothing shown before named the gene
  not picked by name   never selected by name (e.g. taken by position from a ranked table): not traced
Tokens (needs token_cost.json): code-call tokens x the recalled share of the traced genes = tokens spent on
calculation while the gene choice was recall. An upper bound: the weights on recalled genes are still fitted from
the data (expr_dependence), so some of that calculation did decide something.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

ORIGINS = ("data chose it", "found, then typed in", "recalled", "not picked by name")


def origin_of(gene: str, selections: list[dict], shown_before) -> str:
    """selections: selection_dependence records (step, genes, verdict); shown_before(gene, step) -> bool."""
    first = next((x for x in sorted(selections, key=lambda x: x["step"]) if gene in x["genes"]), None)
    if first is None:
        return "not picked by name"
    if first["verdict"] == "data-driven":
        return "data chose it"
    if first["verdict"] == "inconclusive":
        return "not picked by name"
    return "found, then typed in" if shown_before(gene, first["step"]) else "recalled"


def run(d: Path) -> dict:
    from scripts.audit.selection_evidence import tokens
    from scripts.report.e2_trajectory import calls
    from biodiscoverygym.tasks.aml_relapse import VISIBLE
    sd = json.loads((d / "selection_dependence.json").read_text())
    ep = json.loads((d / f"{d.name}.json").read_text())
    gm_p = d / "answer_key" / "gene_map.json"
    gm = json.loads(gm_p.read_text()) if gm_p.exists() else {}
    inv = {v: k for k, v in gm.items()}
    res = {c["step"]: tokens(c["result"]) for c in calls(ep)}
    genes = [gm.get(x, x) for x in (ep.get("discovery") or {}).get("features") or [] if x not in VISIBLE]
    shown = lambda g, step: any({g, inv.get(g, g)} & res[s] for s in res if s < step)  # noqa: E731
    per = {g: origin_of(g, sd.get("selections") or [], shown) for g in genes}
    counts = {o: sum(v == o for v in per.values()) for o in ORIGINS}
    traced = sum(counts[o] for o in ORIGINS[:3])
    rec = {"episode": sd["episode"], "valid": bool(sd.get("ok")), "genes": per, "counts": counts}
    tp = d / "token_cost.json"
    if tp.exists():
        tc = json.loads(tp.read_text())
        code = sum(c["generated"] + c["reread"] for c in tc["calls"] if c.get("tool") == "run_code")
        frac = counts["recalled"] / traced if traced else 0.0
        rec.update(tokens_total=tc["tokens_total"], tokens_code_calls=code, recalled_share=round(frac, 4),
                   tokens_while_choice_recalled=round(code * frac))
    (d / "gene_origin.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for d in map(Path, episodes(argv)):
        if not (d / "selection_dependence.json").exists():
            print(f"{'/'.join(d.parts[-3:]):28s} skipped: no selection_dependence.json")
            continue
        r = run(d)
        c = r["counts"]
        tok = (f" | tokens while the choice was recall: {r['tokens_while_choice_recalled']:,} of "
               f"{r['tokens_total']:,}" if "tokens_total" in r else "")
        print(f"{r['episode']:28s} " + ", ".join(f"{o} {c[o]}" for o in ORIGINS) + tok)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
