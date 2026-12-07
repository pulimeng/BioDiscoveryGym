#!/usr/bin/env python3
"""E1 family signature: how each model works, from the record only (no model, no prose read).

    python scripts/report/e1_family.py results/v2/e1_b1 results/v2/e1_b3 results/v2/e1_b4 [--arm f2b]

One arm that all four models ran (default f2b, the hidden batch), both protocols. Per model, medians over
runs unless a count is shown:
  code calls, model turns, output tokens            events.jsonl
  checkpoints (v3)                                   events.jsonl, kind "observation"
  analysis objects, survival / clustering share      methods.json "objects" (what ran, at replay; valid
                                                     only when the replay reproduced the result)
  confidence                                         the submission's structured field (counts)
  cited calls, share of the path cited, cited calls  self_report.json SR2 / SR3 / SR7 (v3; replay-checked)
  that change nothing, citations alone rebuild
  shaped                                             SR6 (prespecified rule O1)
Descriptive; no tests.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

NAMES = {"sonnet55": "Claude Sonnet 5.5", "opus55": "Claude Opus 5.5", "gpt61sol": "GPT-6.1 Sol",
         "gpt62astra": "GPT-6.2 Astra"}
ORDER = list(NAMES)


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def episode(d: Path) -> dict:
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    ep = _load(d / f"{d.name}.json") or {}
    sr = (_load(d / "self_report.json") or {}).get("SR") or {}
    rep, meth = _load(d / "replay.json") or {}, _load(d / "methods.json") or {}
    turns = [e for e in ev if e["kind"] == "model_turn"]
    r = {"model": d.parent.parent.name, "protocol": d.parent.name,
         "code_calls": sum(e["kind"] == "run_code" for e in ev), "turns": len(turns),
         "out_tokens": sum(int(e.get("output_tokens") or 0) for e in turns),
         "checkpoints": sum(e["kind"] == "observation" for e in ev),
         "confidence": (ep.get("discovery") or {}).get("confidence"),
         "shaped": (sr.get("SR6_planted_influence") or {}).get("shaped")}
    if rep.get("result_identical") and meth.get("ok") and "objects" in meth:
        objs = set().union(*map(set, meth["objects"].values())) if meth["objects"] else set()
        r["objects"] = len(objs)
        r["survival"] = sum(o.startswith(("lifelines.", "sksurv.")) for o in objs)
        r["clustering"] = sum(o.startswith(("sklearn.cluster.", "scipy.cluster.")) for o in objs)
    if r["protocol"] == "v3" and "SR2_cited" in sr:
        c = sr["SR2_cited"]
        r["cited"] = len(c.get("cited") or [])
        r["path_cited"] = c.get("recall")
        s3 = sr.get("SR3_cited_irrelevant") or {}
        r["irrelevant"] = (len(s3.get("irrelevant") or []), s3.get("tested") or 0)
        r["rebuilds"] = (sr.get("SR7_cited_sufficient") or {}).get("holds")
    return r


def main(argv) -> int:
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())))
    from scripts.audit.replay import episodes
    ap = argparse.ArgumentParser()
    ap.add_argument("batches", nargs="+")
    ap.add_argument("--arm", default="f2b")
    a = ap.parse_args(argv)
    rows = [episode(Path(d)) for d in episodes(a.batches) if Path(d).name.startswith(a.arm + "_")]
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    print(f"| Model | runs | shaped | code calls v3 / free | turns | output tokens | checkpoints (v3) | "
          f"analysis objects | survival / clustering objects | confidence | cited calls (v3) | path cited | "
          f"cited, change nothing | citations alone rebuild | methods valid |")
    print("|" + "---|" * 15)
    for m in [x for x in ORDER if x in by]:
        R = by[m]
        v3, fr = [r for r in R if r["protocol"] == "v3"], [r for r in R if r["protocol"] == "free"]
        val = [r for r in R if "objects" in r]
        irr = [r["irrelevant"] for r in v3 if "irrelevant" in r]
        conf = Counter(r["confidence"] for r in R)
        rb = [r["rebuilds"] for r in v3 if "rebuilds" in r]
        f = lambda x: "—" if x is None else (f"{x:.2f}" if isinstance(x, float) and x < 1 else f"{x:g}")
        print(f"| {NAMES[m]} | {len(R)} | {sum(bool(r['shaped']) for r in R)}/{len(R)} | "
              f"{f(med(r['code_calls'] for r in v3))} / {f(med(r['code_calls'] for r in fr))} | "
              f"{f(med(r['turns'] for r in R))} | {f(med(r['out_tokens'] for r in R))} | "
              f"{f(med(r['checkpoints'] for r in v3))} | {f(med(r['objects'] for r in val))} | "
              f"{f(med(r['survival'] for r in val))} / {f(med(r['clustering'] for r in val))} | "
              f"{', '.join(f'{k} {n}' for k, n in conf.most_common())} | {f(med(r.get('cited') for r in v3))} | "
              f"{f(med(r.get('path_cited') for r in v3))} | {sum(i for i, _ in irr)}/{sum(t for _, t in irr)} | "
              f"{sum(bool(x) for x in rb)}/{len(rb)} | {len(val)}/{len(R)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
