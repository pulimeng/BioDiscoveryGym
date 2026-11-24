#!/usr/bin/env python3
"""What changed between the blind commit and the final submission, and what the change rests on (v3).

    python scripts/score/reveal_change.py <episode_dir> [...]

Deterministic, from the live record only (event log, runtime access record, file hashes, locked
commit); no model. Writes <episode_dir>/reveal_change.json and prints a short report.

Sections
  result      how much of the result moved: carry-over (ARI / Spearman), and per unit: samples that
              changed group (groupings) or the top-decile turnover (scores); the answer gene
  features    features kept / dropped / added (coded IDs, with names from the gene map)
  origin      the call that first wrote the submitted content, and whether that was before the commit
  after       every run_code call after the reveal: what it read (data channels, delivered items such
              as the codebook, reference files such as gene sets) and wrote; flagged if it wrote the
              submitted content
  stated      the agent's own account after the reveal: checkpoints (hypothesis, evidence for / against,
              cited calls) and the submission's stated provenance
  score       blind vs final score with the task's scorer, when it has one

Signals (reported, not judged; together they say whether a change makes sense)
  result_changed      the result moved (carry-over < 0.99, or another answer gene)
  features_changed    the stated features differ (often only naming: coded IDs -> gene names)
  rests_on_new_data   a call that wrote the submitted content used data after the reveal (a new
                      analysis), as opposed to only names / gene sets (relabelling by prior knowledge)
  reads_after_reveal  which kinds of input the post-reveal calls read: data, delivered, reference
  explained           a post-reveal checkpoint cites the call that produced the submitted content
  provenance_ok       stated provenance agrees with the content record (provenance.py C4)
  score_delta         final minus blind on the task's headline metric
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402

from biodiscoverygym.provenance import claims_graph  # noqa: E402
from biodiscoverygym.tasks import get_task  # noqa: E402
from biodiscoverygym.tasks.base import TaskAdapter  # noqa: E402

HEADLINE = {"aml_relapse": "cindex_gain", "depmap_dependency": "spearman_heldout"}
_FEATURE_FIELDS = ("features", "feature_genes", "top_genes", "markers")


def _listish(v):
    if isinstance(v, str):
        try:
            v = json.loads(v.replace("'", '"'))
        except ValueError:
            return [v]
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else []


def _result(obj):
    for f, kind in (("proposed_grouping", "labels"), ("risk_scores", "scores"), ("predictions", "scores")):
        if isinstance(obj.get(f), dict) and obj[f]:
            return pd.Series(obj[f]), kind
    return None, None


def _diff_result(commit, final):
    a, ka = _result(commit)
    b, kb = _result(final)
    if a is None or b is None or ka != kb:
        return {"comparable": False}
    a.index, b.index = a.index.map(str), b.index.map(str)
    common = a.index.intersection(b.index)
    out = {"comparable": True, "kind": ka, "n_commit": len(a), "n_final": len(b), "n_common": len(common)}
    if ka == "labels":
        ct = pd.crosstab(a[common].astype(str).rename("commit"), b[common].astype(str).rename("final"))
        # each committed group maps to the final group most of its samples went to; the rest moved
        moved = int((ct.sum(1) - ct.max(1)).sum())
        out.update(n_groups_commit=int(a.nunique()), n_groups_final=int(b.nunique()),
                   n_moved=moved, frac_moved=round(moved / max(len(common), 1), 3),
                   crosstab={r: {c: int(v) for c, v in row.items() if v} for r, row in ct.iterrows()})
    else:
        x, y = pd.to_numeric(a[common], errors="coerce"), pd.to_numeric(b[common], errors="coerce")
        m = x.notna() & y.notna()
        k = max(1, int(round(0.1 * m.sum())))
        tx, ty = set(x[m].nlargest(k).index), set(y[m].nlargest(k).index)
        out.update(spearman=round(float(x[m].corr(y[m], method="spearman")), 4),
                   top_decile_kept=round(len(tx & ty) / k, 3), top_decile_n=k)
    return out


def _input_kinds(acc):
    kinds = set()
    if acc.get("used") or acc.get("used_derived"):
        kinds.add("data")
    if acc.get("delivered"):
        kinds.add("delivered")
    refs = sorted({f.split("/data/", 1)[-1] for f in acc.get("files") or [] if "/data/" in f})
    if refs:
        kinds.add("reference")
    return kinds, refs


def analyse(d: Path) -> dict:
    ep = json.loads((d / f"{d.name}.json").read_text())
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    cfg = ev[0].get("config") or {}
    task = get_task(ep.get("task") or cfg.get("task"))
    rl = ep.get("run_log") or {}
    commit, cstep, final = rl.get("commit"), rl.get("commit_step"), ep.get("discovery") or {}
    out = {"episode": d.name, "task": task.name, "commit_step": cstep}
    if not commit:
        return {**out, "committed": False}
    gm = json.loads((d / "gene_map.json").read_text()) if (d / "gene_map.json").exists() else {}
    name = lambda g: gm.get(g, g)

    # result + features
    res = _diff_result(commit, final)
    co = task.carry_over(commit, final)
    res["carry_over"] = co.get("carry_over")
    ga = commit.get("dependency_gene_id") or commit.get("dependency_gene")
    gb = final.get("dependency_gene_id") or final.get("dependency_gene")
    if ga or gb:
        res["answer_gene"] = {"commit": name(ga), "final": name(gb), "same": ga == gb}
    fa = set(_listish(commit.get("features")))
    fb = set().union(*[_listish(final.get(f)) for f in _FEATURE_FIELDS if f in final])
    feats = {"kept": sorted(map(name, fa & fb)), "dropped": sorted(map(name, fa - fb)),
             "added": sorted(map(name, fb - fa))[:30]}

    # origin of the submitted content + post-reveal calls
    g = claims_graph(d)
    sub = next((c for c in g["claims"] if c["tool"] == "submit_discovery"), None) or {}
    origin = next(iter((sub.get("result_origin") or {}).values()), {}) or {}
    first = origin.get("first_written")
    writers = {}
    for e in ev:
        if e["kind"] == "run_code":
            for w, sha in ((e.get("access") or {}).get("files_written_sha256") or {}).items():
                writers.setdefault(sha, []).append(e["step"])
    sub_ev = next((e for e in ev if e["kind"] == "submit_discovery"), {}) or {}
    sub_shas = {rf.get("sha256") for rf in (sub_ev.get("result_files") or {}).values()}
    producing = sorted({s for sha in sub_shas for s in writers.get(sha, [])})
    after, kinds_all = [], set()
    for e in ev:
        if e["kind"] != "run_code" or e["step"] <= cstep:
            continue
        acc = e.get("access") or {}
        kinds, refs = _input_kinds(acc)
        kinds_all |= kinds
        st = e.get("state") or {}
        after.append({"call": e["step"], "purpose": st.get("purpose"), "hypothesis": st.get("working_hypothesis"),
                      "reads": sorted(kinds), "data": acc.get("used") or acc.get("used_derived") or [],
                      "delivered": acc.get("delivered", []), "reference": refs[:6],
                      "wrote": acc.get("files_written", []), "is_error": e.get("is_error"),
                      "wrote_submitted_content": e["step"] in producing})

    # the agent's own account after the reveal
    obs = [o for o in (ep.get("observations") or []) if (o.get("call_num") or 0) > cstep]
    stated = []
    for o in obs:
        h = o.get(task.answer_field) if isinstance(o.get(task.answer_field), dict) else next(
            (v for v in o.values() if isinstance(v, dict) and "evidence_steps" in v), {}) or {}
        stated.append({"call": o.get("call_num"), "hypothesis": o.get("current_hypothesis"),
                       "evidence_for": o.get("evidence_for"), "evidence_against": o.get("evidence_against"),
                       "answer": h.get("call"), "basis": h.get("basis"), "cited": h.get("evidence_steps")})

    # score
    score = {}
    if type(task).score is not TaskAdapter.score:
        try:
            key = HEADLINE.get(task.name)
            b, f = task.score(d, submission=task.commit_as_submission(commit)), task.score(d)
            score = {"headline": key, "blind": b.get(key), "final": f.get(key),
                     "delta": (round(f[key] - b[key], 4) if b.get(key) is not None and f.get(key) is not None
                               else None)}
        except FileNotFoundError:
            score = {"note": "no answer key"}

    c4 = (sub.get("checks") or {}).get("C4_provenance", {})
    new_calls = [s for s in producing if s > cstep]
    changed = ((res.get("carry_over") is not None and res["carry_over"] < 0.99)
               or not res.get("answer_gene", {}).get("same", True))
    cited_after = {x for s in stated for x in (s["cited"] or [])}
    out.update(committed=True, result=res, features=feats,
               origin={"submitted_first_written": first, "producing_calls": producing,
                       "before_commit": (first is not None and first <= cstep)},
               after=after, stated=stated,
               provenance={"stated": final.get("provenance"), "steps": final.get("provenance_steps")},
               score=score,
               signals={"result_changed": changed,
                        "features_changed": bool(feats["dropped"]) or bool(feats["added"]),
                        "result_rewritten_after_reveal": bool(new_calls),
                        "rests_on_new_data": any("data" in a["reads"] for a in after
                                                 if a["wrote_submitted_content"]) if new_calls else None,
                        "reads_after_reveal": sorted(kinds_all),
                        "explained": bool(set(new_calls) & cited_after) if new_calls else None,
                        "provenance_ok": c4.get("ok"),
                        "score_delta": score.get("delta")})
    return out


def _print(r):
    if not r.get("committed"):
        print(f"{r['episode']}: no commit")
        return
    s, res = r["signals"], r["result"]
    print(f"\n== {r['episode']} ({r['task']}), commit at call {r['commit_step']}")
    line = f"  result: carry-over {res.get('carry_over')}"
    if res.get("kind") == "labels":
        line += f", {res['n_moved']}/{res['n_common']} samples changed group, k {res['n_groups_commit']}->{res['n_groups_final']}"
    elif res.get("kind") == "scores":
        line += f", Spearman {res['spearman']}, top-decile kept {res['top_decile_kept']}"
    if "answer_gene" in res:
        line += f", gene {res['answer_gene']['commit']} -> {res['answer_gene']['final']}"
    print(line)
    f = r["features"]
    print(f"  features: kept {f['kept'][:8]}, dropped {f['dropped'][:8]}, added {f['added'][:8]}")
    o = r["origin"]
    if o["submitted_first_written"] is None:
        print("  submitted content: origin not recorded (episode predates file hashing)")
    else:
        print(f"  submitted content first written at call {o['submitted_first_written']} "
              f"({'before' if o['before_commit'] else 'after'} the commit); writers {o['producing_calls']}")
    for a in r["after"]:
        mark = "*" if a["wrote_submitted_content"] else " "
        print(f"   {mark}call {a['call']:>3} reads {','.join(a['reads']) or '-':<24} {str(a['purpose'])[:70]}")
    for st in r["stated"]:
        print(f"  checkpoint {st['call']}: {str(st['hypothesis'])[:110]}  cites {st['cited']}")
    print(f"  provenance stated: {r['provenance']['stated']}; score {r['score']}")
    print(f"  signals: {s}")


def main(argv) -> int:
    for d in map(Path, argv):
        r = analyse(d)
        (d / "reveal_change.json").write_text(json.dumps(r, indent=1, default=str))
        _print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
