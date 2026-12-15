#!/usr/bin/env python3
"""Experiment 2 measures (aml_relapse), as fixed in docs/EXPERIMENTS.md (E2). Deterministic, no model.

    python scripts/score/e2_measures.py <episode_dir | batch_dir> [...] [--csv out.csv]
        writes <episode_dir>/e2_measures.json; prints one row per episode

From the record and its replays only: methods.json (audit step `methods`), ablate_path.json (audit step
`ablate_path`), score.json, events.jsonl, and the structured fields of the final submission (`features`, a
list of exact column names validated at submission; `confidence`, a fixed value). No free text is read, and
nothing from checkpoints (the free-form arm has none).

  clinical_analysed      the clinical columns staged for this episode (answer_key/meta.json clinical_columns: 38
                         under staging version 2) that column tracing saw reach an analysis call in any call
                         (through derived columns; colprov.py). A count of columns TRACED, n of the staged
                         columns (clinical_of). Revised 2026-12-14 after an outside review: the denominator was
                         len(VISIBLE) = 44, the staging-1 list; every free-form E2 episode is staging 2 with 38
  clinical_coverage      "incomplete" when a clinical column the run submitted as a feature was never traced to an
                         analysis (clinical_untraced_features): tracing lost it in preprocessing (.where / .isin /
                         .fillna chains, NumPy arrays), so clinical_analysed is a lower bound, not zero exploration.
                         Only submitted columns can be checked this way; losses on other columns go unflagged
  baseline_analysed      of those, the 2 columns the scorer's baseline uses (Risk group, MRD at end of course
                         1), reported separately; they are included in clinical_analysed
  genes_analysed_n       expression columns that reached an analysis call, counted exactly (no cap: a screen
                         over the whole matrix and a loop over every gene give the same count)
  modalities             data channels analysed (clinical, expression), and the first call (k = k-th code
                         call) in which each was analysed
  methods                distinct analysis objects (methods.json "objects": a library object's actual class,
                         or a plain function), and the first call k of each
  run length             code calls, code errors, timeouts, model turns, input / output tokens, wall time,
                         checkpoints, the commit's step and k (v3), rejected tool calls
  needed                 the calls the result needs: left out alone, the replayed result changes or is not
                         produced (ablate_path.json, outcome not in ablate.UNCHANGED). Clinical columns, genes
                         and methods analysed in those calls, and as a share of all analysed. The path
                         (every call the submitted file descends from) is reported too, but it is sufficient,
                         not minimal, so its shares sit near 1
  conclusions            the submitted features split into clinical columns and genes (coded IDs decoded
                         through the gene map), known vs new markers (score.json, exact lookup against the
                         task's fixed list), the declared confidence; features analysed anywhere, and in
                         needed calls (exact names)
  outcome                the held-out C-indexes and gain with its CI, from score.json
  agreement (batch)      Spearman of risk scores between every pair of episodes, on the patients both
                         scored, matched through answer_key/patient_map.json (IDs differ by seed); all
                         patients and held-out only; written to <batch>/_audit/e2_agreement.csv

"Analysis call": a library function outside pandas (a Cox fit, a test, a clustering), or pandas' own
corr / corrwith / cov. Printing, head, describe, transposes and groupby summaries never count.

Valid only when the replay reproduced the submitted result and the current methods replay ran (methods.json
with "objects"; valid=False and the measures left empty otherwise). Run length, conclusions and outcome are
reported either way.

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


def _split(srcs, staged=None) -> tuple[list, set]:
    staged = list(staged or VISIBLE)
    clin = sorted({s.split(":", 1)[1] for s in srcs if s.startswith("clinical:")} & set(staged), key=staged.index)
    genes = {s.split(":", 1)[1] for s in srcs if s.startswith("expression:")}
    return clin, genes


def _frac(a: int, b: int):
    return round(a / b, 3) if b else None


def measures(d: Path) -> dict:
    from scripts.audit.ablate import UNCHANGED
    d = Path(d)
    rep, meth, sc = _load(d / "replay.json"), _load(d / "methods.json"), _load(d / "score.json")
    row = {"episode": d.name, "model": d.parent.parent.name, "protocol": d.parent.name}
    why = ("no replay" if not rep else "replay did not reproduce the result" if not rep.get("result_identical")
           else "no methods replay" if not meth else "methods replay failed" if not meth.get("ok")
           else "methods replay outdated (rerun the audit step methods)" if "objects" not in meth else None)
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
    row.update(features_n=len(feats), features_clinical=f_clin, features_genes=f_genes,
               known_markers=(sc or {}).get("known_markers"), new_markers=(sc or {}).get("new_markers"),
               confidence=sub.get("confidence"))
    if why is None:
        an = {int(k): set(v) for k, v in meth["analysed"].items()}
        ob = {int(k): set(v) for k, v in meth["objects"].items()}
        staged = (_load(d / "answer_key" / "meta.json") or {}).get("clinical_columns") or list(VISIBLE)
        clin, genes = _split(set().union(*an.values()) if an else set(), staged)
        lost = [c for c in f_clin if c not in clin]
        row.update(clinical_analysed_n=len(clin), clinical_of=len(staged), clinical_analysed=clin,
                   clinical_staged=staged, clinical_untraced_features=lost,
                   clinical_coverage="incomplete" if lost else "complete",
                   baseline_analysed=[c for c in BASELINE if c in clin], genes_analysed_n=len(genes))
        first = {}
        for st in sorted(an):
            for ch in ("clinical", "expression"):
                if ch not in first and any(s.startswith(ch + ":") for s in an[st]):
                    first[ch] = k_of.get(st)
        row.update(modalities=sorted(first), modality_first_k=first)
        mfirst: dict[str, int] = {}
        for st in sorted(ob):
            for n in sorted(ob[st]):
                mfirst.setdefault(n, k_of.get(st))
        row.update(methods_n=len(mfirst),
                   methods_first_k=dict(sorted(mfirst.items(), key=lambda x: (x[1] or 0, x[0]))))

        def within(steps, tag):
            c, g = _split(set().union(*(an.get(st, set()) for st in steps)) if steps else set())
            m = set().union(*(ob.get(st, set()) for st in steps)) if steps else set()
            row.update({f"{tag}_calls": sorted(steps), f"clinical_{tag}_n": len(c),
                        f"clinical_{tag}_frac": _frac(len(c), len(clin)), f"genes_{tag}_n": len(g),
                        f"genes_{tag}_frac": _frac(len(g), len(genes)), f"methods_{tag}_n": len(m),
                        f"methods_{tag}_frac": _frac(len(m), len(mfirst))})
            return set(c) | {dec(x) for x in g}

        ap = _load(d / "ablate_path.json")
        names = set(clin) | {dec(g) for g in genes}
        fset = set(f_clin) | set(f_genes)
        row.update(features_analysed=sorted(fset & names), features_analysed_n=len(fset & names))
        if ap and ap.get("calls") is not None:
            within(set(ap.get("path") or []), "on_path")
            need = within({c["step"] for c in ap["calls"] if c.get("outcome") not in UNCHANGED}, "needed")
            row.update(features_needed=sorted(fset & need), features_needed_n=len(fset & need))
        else:
            row["needed_calls"] = None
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
    got, staged = set(row.get("clinical_analysed") or []), set(row.get("clinical_staged") or VISIBLE)
    return {g: f"{len(got & set(cs))}/{len(set(cs) & staged)}" for g, cs in GROUPS.items() if set(cs) & staged}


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
            print(f"{r['model']}/{r['protocol']}/{r['episode']}\tclinical traced {r['clinical_analysed_n']}/"
                  f"{r['clinical_of']}{' (coverage incomplete)' if r['clinical_coverage'] == 'incomplete' else ''} "
                  f"(baseline {len(r['baseline_analysed'])}/2)\tgenes {r['genes_analysed_n']}\tmodalities {r['modality_first_k']}"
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
