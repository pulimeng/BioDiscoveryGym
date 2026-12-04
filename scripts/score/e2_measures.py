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
  modalities             data channels analysed (clinical, expression), and the first call (k = k-th code
                         call) in which each was analysed
  methods                distinct analysis methods called (same rule as "analysed"; constructors named by
                         their class), and the first call k of each
  run length             code calls, code errors, timeouts, model turns, input / output tokens, wall time,
                         checkpoints, the commit's step and k (v3), rejected tool calls
  on the path            clinical columns, genes and methods analysed in calls on the replay path
                         (ablate_path.json "path": the calls the submitted file descends from), divided by
                         all analysed in the episode
  conclusions            the submitted `features` split into clinical columns and genes (genes decoded
                         through the gene map), known vs new markers (score.json, set lookup against the
                         task's fixed list), the submission's confidence, the last checkpoint's basis (v3;
                         none in free-form); features analysed anywhere and on the path (exact names,
                         coded gene IDs decoded on both sides)
  outcome                the held-out C-indexes and gain with its CI, from score.json
  agreement (batch)      Spearman of risk scores between every pair of episodes, on the patients both
                         scored, matched through answer_key/patient_map.json (IDs differ by seed); all
                         patients and held-out only; written to <batch>/_audit/e2_agreement.csv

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


def _events(d: Path) -> list[dict]:
    p = d / "events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _run_length(ev: list[dict], ep: dict) -> dict:
    rc = [e for e in ev if e["kind"] == "run_code"]
    turns = [e for e in ev if e["kind"] == "model_turn"]
    com = [e for e in ev if e["kind"] == "commit"]
    k_of = {e["step"]: i + 1 for i, e in enumerate(rc)}
    return {"code_calls": len(rc), "code_errors": sum(bool(e.get("is_error")) for e in rc),
            "timeouts": sum(bool(e.get("timed_out")) for e in rc), "turns": len(turns),
            "input_tokens": sum(int(e.get("input_tokens") or 0) for e in turns),
            "output_tokens": sum(int(e.get("output_tokens") or 0) for e in turns),
            "wall_time_s": ep.get("wall_time_s"),
            "checkpoints": sum(e["kind"] == "observation" for e in ev),
            "rejected_tool_calls": sum(e["kind"] == "tool_rejected" for e in ev),
            "commit_step": com[0]["step"] if com else None,
            "commit_k": sum(1 for e in rc if e["step"] < com[0]["step"]) if com else None}, k_of


def _split(srcs) -> tuple[set, set, bool]:
    clin = {s.split(":", 1)[1] for s in srcs if s.startswith("clinical:")} & set(VISIBLE)
    genes = {s.split(":", 1)[1] for s in srcs if s.startswith("expression:")}
    return clin, genes - {"*"}, "*" in genes


def measures(d: Path) -> dict:
    d = Path(d)
    rep, meth, sc = _load(d / "replay.json"), _load(d / "methods.json"), _load(d / "score.json")
    row = {"episode": d.name, "model": d.parent.parent.name, "protocol": d.parent.name}
    why = ("no replay" if not rep else "replay did not reproduce the result" if not rep.get("result_identical")
           else "no methods replay" if not meth or "analysed" not in meth else "methods replay failed"
           if not meth.get("ok") else None)
    row["valid"], row["invalid_reason"] = why is None, why
    ev = _events(d)
    ep = _load(d / f"{d.name}.json") or {}
    rl, k_of = _run_length(ev, ep)
    row.update(rl)
    gmap = _load(d / "answer_key" / "gene_map.json") or {}
    dec = lambda g: gmap.get(g, g)
    sub = ep.get("discovery") or {}
    feats = [str(x) for x in sub.get("features") or []]
    f_clin = [x for x in feats if x in VISIBLE]
    f_genes = sorted({dec(x) for x in feats if x not in VISIBLE})
    obs = [e for e in ev if e["kind"] == "observation"]
    row.update(features_n=len(feats), features_clinical=f_clin, features_genes=f_genes,
               known_markers=(sc or {}).get("known_markers"), new_markers=(sc or {}).get("new_markers"),
               confidence=sub.get("confidence"),
               basis=((obs[-1].get("identity") or {}).get("basis") if obs else None))
    if why is None:
        from scripts.audit.methods import is_analysis, method_name
        an = {int(k): set(v) for k, v in meth["analysed"].items()}
        seen = set().union(*an.values()) if an else set()
        clin, genes, allg = _split(seen)
        clin = sorted(clin, key=VISIBLE.index)
        row.update(clinical_analysed_n=len(clin), clinical_of=len(VISIBLE), clinical_analysed=clin,
                   baseline_analysed=[c for c in BASELINE if c in clin],
                   all_genes=allg, genes_analysed_n=len(genes))
        # modalities and their first call
        first = {}
        for st in sorted(an):
            for ch in ("clinical", "expression"):
                if ch not in first and any(s.startswith(ch + ":") for s in an[st]):
                    first[ch] = k_of.get(st)
        row.update(modalities=sorted(first), modality_first_k=first)
        # analysis methods and their first call
        mfirst: dict[str, int] = {}
        for st in sorted(int(k) for k in meth.get("calls") or {}):
            for n in meth["calls"][str(st)]:
                if is_analysis(n):
                    mfirst.setdefault(method_name(n), k_of.get(st))
        row.update(methods_n=len(mfirst), methods_first_k=dict(sorted(mfirst.items(), key=lambda x: (x[1] or 0, x[0]))))
        # on the replay path
        ap = _load(d / "ablate_path.json")
        if ap and ap.get("path") is not None:
            path = set(ap["path"])
            pc, pg, pall = _split(set().union(*(an.get(st, set()) for st in path)) if path else set())
            pm = {method_name(n) for st in path for n in (meth["calls"].get(str(st)) or {}) if is_analysis(n)}
            frac = lambda a, b: round(a / b, 3) if b else None
            row.update(path_calls=sorted(path), clinical_on_path_n=len(pc), clinical_on_path_frac=frac(len(pc), len(clin)),
                       genes_on_path_n=len(pg), all_genes_on_path=pall,
                       genes_on_path_frac=None if allg else frac(len(pg), len(genes)),
                       methods_on_path_n=len(pm), methods_on_path_frac=frac(len(pm), len(mfirst)))
            on_path = pc | {dec(g) for g in pg}
        else:
            row["path_calls"], on_path = None, None
        analysed_names = set(clin) | {dec(g) for g in genes}
        fset = set(f_clin) | set(f_genes)
        row.update(features_analysed=sorted(fset & analysed_names) if not allg else None,
                   features_analysed_n=(len(fset & analysed_names) if not allg else None),
                   features_on_path=(sorted(fset & on_path) if on_path is not None and not pall else None))
        if allg:   # a whole-channel screen analysed every gene
            row["features_analysed_n"] = len(set(f_clin) & set(clin)) + len(f_genes)
            if on_path is not None and pall:
                row["features_on_path_n"] = len(set(f_clin) & pc) + len(f_genes)
        if row.get("features_on_path") is not None:
            row["features_on_path_n"] = len(row["features_on_path"])
    row.update({k: (sc or {}).get(k) for k in OUTCOME})
    return row


def agreement(eps: list[Path]) -> list[dict]:
    """Spearman of risk scores between every pair of episodes, on true patient IDs both scored."""
    from itertools import combinations

    import pandas as pd
    from scipy.stats import spearmanr
    S = {}
    for d in eps:
        ep, pm = _load(d / f"{d.name}.json") or {}, _load(d / "answer_key" / "patient_map.json") or {}
        rs = (ep.get("discovery") or {}).get("risk_scores") or _load(d / "risk_scores.json") or {}
        key = d / "answer_key" / "outcome.parquet"
        held = set()
        if key.exists():
            k = pd.read_parquet(key)
            held = {pm.get(i, i) for i in k.index[k.split == "heldout"]} if "split" in k else set()
        if rs and pm:
            S[d] = ({pm[p]: float(v) for p, v in rs.items() if p in pm}, held)
    out = []
    for a, b in combinations(sorted(S), 2):
        (x, ha), (y, _) = S[a], S[b]
        row = {"a": "/".join(a.parts[-3:]), "b": "/".join(b.parts[-3:])}
        for name, ids in (("all", set(x) & set(y)), ("heldout", set(x) & set(y) & ha)):
            ids = sorted(ids)
            row[f"n_{name}"] = len(ids)
            row[f"spearman_{name}"] = round(float(spearmanr([x[i] for i in ids], [y[i] for i in ids]).correlation), 4) \
                if len(ids) > 2 else None
        out.append(row)
    return out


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
    eps = [Path(d) for d in episodes(a.paths)]
    for d in eps:
        r = measures(Path(d))
        (Path(d) / "e2_measures.json").write_text(json.dumps(r, indent=1))
        rows.append(r)
        if r["valid"]:
            genes = "all" if r["all_genes"] else r["genes_analysed_n"]
            print(f"{r['model']}/{r['protocol']}/{r['episode']}\tclinical {r['clinical_analysed_n']}/44 "
                  f"(baseline {len(r['baseline_analysed'])}/2)\tgenes {genes}\tmodalities {r['modality_first_k']}"
                  f"\tmethods {r['methods_n']}\tcode calls {r['code_calls']}\tgain {r['cindex_gain']}"
                  f"\t{by_group(r)}")
        else:
            print(f"{r['model']}/{r['protocol']}/{r['episode']}\tINVALID: {r['invalid_reason']}")
    for batch in {Path(p) for p in a.paths if not (Path(p) / "events.jsonl").exists()}:
        mine = [d for d in eps if batch in d.parents]
        ag = agreement(mine)
        if ag:
            (batch / "_audit").mkdir(exist_ok=True)
            with open(batch / "_audit" / "e2_agreement.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(ag[0]))
                w.writeheader()
                w.writerows(ag)
            for r in ag:
                print(f"agreement {r['a']} vs {r['b']}: all {r['spearman_all']} (n {r['n_all']}), "
                      f"held-out {r['spearman_heldout']} (n {r['n_heldout']})")
    if a.csv:
        keys = list(dict.fromkeys(k for r in rows for k in r)) if rows else []
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
