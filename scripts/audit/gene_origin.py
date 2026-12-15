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
  For a name it never wrote, the selection that put the gene in the answer decides (the last pick by name whose
  genes all reached the final list, else the last pick), paired with one selection of the same call in the replay
  with expression permuted across patients (selection_dependence.partner):
  data chose it              the gene is not in the paired selection: the choice depended on which patient has which
                             expression (in practice its link to the outcome)
  unchanged under shuffle    the gene is still there. Permuting rows keeps each gene's values, so a pick by spread or
                             level (top variance), a set taken from a file, and chance all look like this; not split
  unchanged under shuffle, name in a file read by then
                             the same, and the gene's name appears in a reference file under data/ that the run read by
                             that call (same call included; a co-occurrence, nothing records the file feeding it)
  unresolved                 the permuted call failed, or the pairing was by overlap rather than position
  not picked by name         never selected by name
Revised again 2026-12-14 after an outside review: the label "taken from reference data" claimed a file lineage
nothing records, merged it with variance filters and chance, and judged "kept" against every selection of the
permuted call. Validated end to end on scripted episodes (tests/test_gene_origin_validation.py).
Per gene (`detail`, added 2026-12-14 after an outside review so readout 5 is self-contained): first_pick_step and
first_pick_k (the call, and which code call it was, that first selected the gene by name), written_step (first code
call whose code contains its name), deciding_step, and phase: "before reveal" or "after reveal" by the first pick,
for episodes with a gene-name reveal (symbols_revealed). The names arrive with the RESULT of the reveal call, so a
pick in that call is before the reveal. counts_by_phase gives the origin counts per phase.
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

UNCHANGED, IN_FILE = "unchanged under shuffle", "unchanged under shuffle, name in a file read by then"
ORIGINS = ("data chose it", "found, then typed in", "recalled", UNCHANGED, IN_FILE, "unresolved", "not picked by name")
TRACED = ORIGINS[:5]


def origin_of(gene: str, selections: list[dict], shown_before, typed_at, final: set, in_file_before=None) -> str:
    """selections: selection_dependence records (step, genes, verdict, match, kept_when_permuted);
    shown_before(gene, step) -> bool; typed_at(gene) -> first run_code step whose code contains the gene's name, or
    None; final: submitted genes; in_file_before(gene, step) -> bool (a reference file read by that call names it)."""
    picks = sorted((x for x in selections if gene in x["genes"]), key=lambda x: x["step"])
    if not picks:
        return "not picked by name"
    t = typed_at(gene)
    if t is not None:
        return "found, then typed in" if shown_before(gene, t) else "recalled"
    d = ([x for x in picks if set(x["genes"]) <= final] or picks)[-1]
    if "match" not in d:
        raise ValueError("selection_dependence.json predates per-selection pairing: rerun selection_dependence.py")
    kept = gene in d["kept_when_permuted"]
    if d["match"] == "failed" or (d["match"] == "overlap" and d["verdict"] != "fixed"):
        return "unresolved"
    if not kept:
        return "data chose it"
    return IN_FILE if in_file_before and in_file_before(gene, d["step"]) else UNCHANGED


def gene_detail(gene: str, selections: list[dict], typed_at, final: set, reveal, k_of: dict) -> dict:
    """When the gene was first picked by name, first written, and decided; phase relative to the reveal."""
    picks = sorted((x["step"] for x in selections if gene in x["genes"]))
    dec = ([x["step"] for x in sorted(selections, key=lambda x: x["step"])
            if gene in x["genes"] and set(x["genes"]) <= final] or picks or [None])[-1]
    first = picks[0] if picks else None
    phase = (None if reveal is None or first is None
             else "before reveal" if first <= reveal else "after reveal")
    return {"first_pick_step": first, "first_pick_k": k_of.get(first), "written_step": typed_at(gene),
            "deciding_step": dec, "phase": phase}


_FILE_TOKENS: dict[str, set[str]] = {}


def file_tokens(path: str) -> set[str]:
    """Exact tokens of a reference file (text formats; parquet: column and index names and string cells)."""
    if path not in _FILE_TOKENS:
        from scripts.audit.selection_evidence import tokens
        p = Path(path)
        try:
            if p.suffix == ".parquet":
                import pandas as pd
                f = pd.read_parquet(p)
                txt = " ".join(map(str, list(f.columns) + list(f.index[:0])))
                for c in f.select_dtypes(include="object").columns:
                    txt += " " + " ".join(map(str, f[c].dropna().unique()))
                _FILE_TOKENS[path] = tokens(txt)
            else:
                _FILE_TOKENS[path] = tokens(p.read_text(errors="ignore"))
        except (OSError, ValueError):
            _FILE_TOKENS[path] = set()
    return _FILE_TOKENS[path]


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
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    reads = [(e["step"], str(f)) for e in ev if e["kind"] == "run_code"
             for f in (e.get("access") or {}).get("files") or [] if "data/" in str(f) and "/_episode/" not in str(f)]
    root = Path(__file__).resolve().parents[2]
    in_file = lambda g, step: any(g in file_tokens(f if Path(f).is_absolute() else str(root / f))  # noqa: E731
                                  for s, f in reads if s <= step)
    sels = sd.get("selections") or []
    per = {g: origin_of(g, sels, shown, typed, set(genes), in_file) for g in genes}
    counts = {o: sum(v == o for v in per.values()) for o in ORIGINS}
    traced = sum(counts[o] for o in TRACED)
    reveal = next((e["step"] for e in ev if e["kind"] == "symbols_revealed" and (e.get("step") or 0) > 0), None)
    k_of = {e["step"]: i + 1 for i, e in enumerate(e for e in ev if e["kind"] == "run_code")}
    detail = {g: gene_detail(g, sels, typed, set(genes), reveal, k_of) | {"origin": per[g]} for g in genes}
    phases = ("before reveal", "after reveal") if reveal is not None else ()
    rec = {"episode": sd["episode"], "valid": bool(sd.get("ok")), "genes": per, "counts": counts,
           "reveal_step": reveal, "reveal_k": k_of.get(reveal), "detail": detail,
           "counts_by_phase": {ph: {o: sum(x["origin"] == o for x in detail.values() if x["phase"] == ph)
                                    for o in ORIGINS} for ph in phases}}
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
