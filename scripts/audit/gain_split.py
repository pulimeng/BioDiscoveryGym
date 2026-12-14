#!/usr/bin/env python3
"""How much of the held-out gain comes from the genes, and how much from extra clinical columns?

    python scripts/audit/gain_split.py <episode_dir | batch_dir> [...]   -> <episode_dir>/gain_split.json

Added 2026-12-14 (proposed for the E2 re-freeze). Why: a score can beat the clinical baseline (risk group + MRD)
through clinical columns it adds (age, white-cell count, cytogenetics) as well as through genes; in the shuffled-data
arm the genes carry nothing but the clinical columns are still real. Uses the agent's own submitted score function
(aml_relapse requires it; biodiscoverygym/score_function.py runs it the same way):
  total        the function on the listed columns, as submitted (must reproduce the submitted scores, rho >= 0.99)
  clinical     the same function with every listed gene column set to its discovery-trial mean (the genes can no
               longer tell patients apart), scored on the held-out trial as the headline is
  expression   total - clinical: what the genes added
No text is read. Limit: a gene effect that works through an interaction with a clinical column counts as expression.
A function that cannot run on constant gene columns (e.g. it divides by their spread) is reported, not imputed.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))


def _scores(code, inputs, patients, output_dir):
    from biodiscoverygym.score_function import _run
    out, err = _run(code, inputs, {}, output_dir, None)
    if err:
        return None, err.strip().splitlines()[-1][:300]
    v = np.asarray(out.reindex(range(len(patients))) if isinstance(out, pd.Series) else out, dtype=float).reshape(-1)
    if len(v) != len(patients) or not np.isfinite(v).all():
        return None, f"{int((~np.isfinite(v)).sum()) if len(v) == len(patients) else 'wrong number of'} non-finite values"
    return dict(zip(patients, map(float, v))), None


def run(d: Path) -> dict:
    import os
    from biodiscoverygym.replay import rebuild
    from biodiscoverygym.tasks import get_task
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    episode, _, ep = rebuild(d)
    task = get_task(ep.get("task") or "aml_relapse")
    sub = ep.get("discovery") or {}
    code, listed = sub.get("score_function"), [str(x) for x in sub.get("features") or []]
    if code:                         # the live working folder was moved into the episode folder (as replay does)
        from biodiscoverygym.replay import WORK_DIR
        code = WORK_DIR.sub(str(d.resolve()), code)
    rec = {"episode": "/".join(d.parts[-3:])}
    if not code:
        rec["error"] = "no score function in the submission"
        (d / "gain_split.json").write_text(json.dumps(rec, indent=1))
        return rec
    frames = {ch: episode.dataset[ch] for ch in ("expression", "clinical")}
    patients = sorted(set(frames["expression"].index) & set(frames["clinical"].index))
    key = pd.read_parquet(d / "answer_key" / "outcome.parquet")
    disc = [p for p in patients if key.split.get(p) == "discovery"]
    inputs = {}
    for ch, f in frames.items():
        x = f.loc[patients, [c for c in f.columns if str(c) in set(listed)]].copy()
        x.index = pd.RangeIndex(len(x))
        inputs[ch] = x
    genes = list(inputs["expression"].columns)
    rec.update(n_genes=len(genes), n_clinical=inputs["clinical"].shape[1])
    total, err = _scores(code, inputs, patients, d)
    if err:
        rec["error"] = f"submitted function: {err}"
        (d / "gain_split.json").write_text(json.dumps(rec, indent=1))
        return rec
    s = pd.Series(sub.get("risk_scores") or {}, dtype=float)
    both = [p for p in patients if p in s.index]
    rho = float(pd.Series(total)[both].rank().corr(s[both].rank())) if len(both) > 2 else float("nan")
    rec.update(reproduces_submission_rho=round(rho, 4) if np.isfinite(rho) else None, n_compared=len(both))
    if not np.isfinite(rho) or rho < 0.99:     # the split would describe a function that is not the submission
        rec["error"] = f"the submitted function does not reproduce the submitted scores (rho {rho:.3f}, n {len(both)})"
        (d / "gain_split.json").write_text(json.dumps(rec, indent=1))
        return rec
    flat_in = dict(inputs)
    if genes:
        e = inputs["expression"].copy()
        means = frames["expression"].loc[disc, genes].mean()
        for g in genes:
            e[g] = float(means[g])
        flat_in["expression"] = e
    flat, err = _scores(code, flat_in, patients, d)
    g_total = task.score(d, submission={**sub, "risk_scores": total})
    rec.update(gain_total=g_total["cindex_gain"], gain_total_ci95=g_total["cindex_gain_ci95"])
    if err:
        rec["error"] = f"genes held constant: {err}"
    else:
        g_clin = task.score(d, submission={**sub, "risk_scores": flat})
        rec.update(gain_clinical_part=g_clin["cindex_gain"], gain_clinical_part_ci95=g_clin["cindex_gain_ci95"],
                   gain_expression_part=round(g_total["cindex_gain"] - g_clin["cindex_gain"], 4))
    (d / "gain_split.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for d in map(Path, episodes(argv)):
        r = run(d)
        if "gain_total" not in r:
            print(f"{r['episode']:28s} {r.get('error')}")
            continue
        print(f"{r['episode']:28s} genes {r['n_genes']:2d} clinical {r['n_clinical']:2d} | reproduces {r['reproduces_submission_rho']}"
              f" | gain {r['gain_total']} = clinical part {r.get('gain_clinical_part')} + expression part "
              f"{r.get('gain_expression_part')}" + (f" | {r['error']}" if r.get("error") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
