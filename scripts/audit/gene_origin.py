#!/usr/bin/env python3
"""Did the data choose the submitted genes? Per submitted gene, from the replay counterfactual; and the tokens spent
on calculation where it did not.

    python scripts/audit/gene_origin.py <episode_dir | batch_dir> [...]   -> <episode_dir>/gene_origin.json

Added 2026-12-11 (post hoc, prereg addendum 5). Why: a run can compute for twenty calls and submit a list it had in
mind from the start; shuffle the expression and it submits the same genes. Its calculation did not decide the
choice. Needs selection_dependence.json (scripts/audit/selection_dependence.py).
Revised 2026-12-14: the first version traced each gene to the first call that picked it by name, and called it
recalled if that pick was fixed and unseen. A screen over every gene set in a file (one fixed selection per set,
thousands per call) picks nearly every gene by name, so a list later chosen from the data was called recalled
(Sonnet 5.5, novelty asked, seed 42: 19 of 20). Now the deciding fact is whether the model wrote the gene's name in
its code (exact token lookup on run_code inputs, as for tool results; the submitted score function is not counted):
  found, then typed in       it wrote the name, and an earlier tool result named the gene first
  recalled                   it wrote the name before anything shown named the gene
  data chose it              it never wrote the name, and the selection that put the gene in the answer (the last
                             pick by name whose genes all reached the final list, else the last pick) is data-driven
                             (it changes when expression is permuted across patients)
  taken from reference data  it never wrote the name and that selection is fixed (e.g. a whole set from a file)
  not picked by name         never selected by name, or that selection is inconclusive: not traced
A recalled candidate list later trimmed by a data-driven step stays recalled (the name was written unseen). Limit: a
gene symbol that is also a code word would count as written; symbols are case-sensitive, so this is rare.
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

ORIGINS = ("data chose it", "found, then typed in", "taken from reference data", "recalled", "not picked by name")


def origin_of(gene: str, selections: list[dict], shown_before, typed_at, final: set) -> str:
    """selections: selection_dependence records (step, genes, verdict); shown_before(gene, step) -> bool;
    typed_at(gene) -> first run_code step whose code contains the gene's name, or None; final: submitted genes."""
    picks = sorted((x for x in selections if gene in x["genes"]), key=lambda x: x["step"])
    if not picks:
        return "not picked by name"
    t = typed_at(gene)
    if t is not None:
        return "found, then typed in" if shown_before(gene, t) else "recalled"
    deciding = ([x for x in picks if set(x["genes"]) <= final] or picks)[-1]
    return {"data-driven": "data chose it", "fixed": "taken from reference data"}.get(deciding["verdict"],
                                                                                       "not picked by name")


def run(d: Path) -> dict:
    from scripts.audit.selection_evidence import tokens
    from scripts.report.e2_trajectory import calls
    from biodiscoverygym.tasks.aml_relapse import VISIBLE
    sd = json.loads((d / "selection_dependence.json").read_text())
    ep = json.loads((d / f"{d.name}.json").read_text())
    gm_p = d / "answer_key" / "gene_map.json"
    gm = json.loads(gm_p.read_text()) if gm_p.exists() else {}
    inv = {v: k for k, v in gm.items()}
    cs = calls(ep)
    res = {c["step"]: tokens(c["result"]) for c in cs}
    code = {c["step"]: tokens(str((c["input"] or {}).get("code", ""))) for c in cs if c["name"] == "run_code"}
    genes = [gm.get(x, x) for x in (ep.get("discovery") or {}).get("features") or [] if x not in VISIBLE]
    shown = lambda g, step: any({g, inv.get(g, g)} & res[s] for s in res if s < step)  # noqa: E731
    typed = lambda g: next((s for s in sorted(code) if {g, inv.get(g, g)} & code[s]), None)  # noqa: E731
    per = {g: origin_of(g, sd.get("selections") or [], shown, typed, set(genes)) for g in genes}
    counts = {o: sum(v == o for v in per.values()) for o in ORIGINS}
    traced = sum(counts[o] for o in ORIGINS[:4])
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
