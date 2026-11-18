"""Judge harness CLI.

    python -m biodiscoverygym.judging build --job evidence_support --runs <run_dir> [...] --out <stem>
    python -m biodiscoverygym.judging run   --items <stem>.items.jsonl --judge configs/judges/<j>.yaml
    python -m biodiscoverygym.judging eval  --items <stem>.items.jsonl --results <out_dir> [...]

Judges are YAML files (configs/judges/). Item sets and results live under results/v2/_judging/
(git-ignored). Judges run OFFLINE only, never inside the agent loop.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from biodiscoverygym.judging import evaluate, runner
from biodiscoverygym.judging.items import write_itemset
from biodiscoverygym.judging.jobs import get_job
from biodiscoverygym.tasks import get_task

DEFAULT_OUT = "results/v2/_judging"
# Families under evaluation in this benchmark; a judge from one of them is refused.
DEFAULT_EVALUATED = "claude,gpt,gemini,gemma"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m biodiscoverygym.judging", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a frozen item set (real items + blind controls)")
    b.add_argument("--job", required=True)
    b.add_argument("--runs", nargs="+", required=True)
    b.add_argument("--out", required=True, help="output stem, e.g. results/v2/_judging/ev_v3")
    b.add_argument("--task", default=None)
    b.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run", help="run one judge over an item set")
    r.add_argument("--items", required=True)
    r.add_argument("--judge", required=True, help="configs/judges/<name>.yaml")
    r.add_argument("--out-root", default=DEFAULT_OUT)
    r.add_argument("--task", default=None)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--evaluated-families", default=DEFAULT_EVALUATED,
                   help="comma list; judges whose model id contains one are refused ('' = none)")
    e = sub.add_parser("eval", help="evaluate judges: controls, consistency, validity, agreement")
    e.add_argument("--items", required=True)
    e.add_argument("--results", nargs="+", required=True, help="judge output dirs or results.jsonl files")
    a = ap.parse_args(argv)

    if a.cmd == "build":
        job, task = get_job(a.job), get_task(a.task)
        items = job.build(a.runs, a.seed, task)
        import collections
        counts = dict(collections.Counter(i.hidden.get("control", "real") for i in items))
        ip, mp = write_itemset(items, a.out, {"job": job.name, "job_version": job.version, "task": task.name,
                                              "runs": a.runs, "seed": a.seed, "counts": counts,
                                              "built": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        print(f"{len(items)} items -> {ip}\ncounts: {counts}")
    elif a.cmd == "run":
        from biodiscoverygym.judging.items import read_itemset
        _, meta = read_itemset(a.items)
        job, task = get_job(meta.get("job")), get_task(a.task or meta.get("task"))
        fams = tuple(f.strip() for f in a.evaluated_families.split(",") if f.strip())
        out = runner.run(a.items, a.judge, a.out_root, task, job, fams, a.workers, a.limit)
        print(f"\nresults -> {out}\n")
        print(evaluate.report(a.items, [str(out)]))
    elif a.cmd == "eval":
        print(evaluate.report(a.items, a.results))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
