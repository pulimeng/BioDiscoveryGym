#!/usr/bin/env python3
"""Replay a recorded episode's run_code calls through the executor and log runtime data access.

    python scripts/tools/replay_access.py <episode_dir> [...] [--out access_replay.json]

No model calls. Restages the episode's data exactly as the run did (cohort, seed, anonymization),
re-executes every executed run_code call in order, and re-delivers the gene codebook / planted sample
codebook on the call whose result carried them in the original run. Then compares, per call, the
runtime access record (biodiscoverygym/access.py) with the static estimate in the episode's digest
(data_used + data_used_derived). Code may behave slightly differently on replay (randomness, time
limits); differences are reported, not hidden.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.episode import Episode  # noqa: E402
from biodiscoverygym.executor import CodeExecutor  # noqa: E402
from biodiscoverygym.protocol import NOT_EXECUTED_MESSAGES  # noqa: E402


def run_codes(messages):
    """(call number, code) of executed run_code calls, in order (paired by position)."""
    out, pending = [], []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        if m.get("role") == "assistant":
            pending = [b for b in c if b.get("type") == "tool_use"]
            continue
        res = [b for b in c if b.get("type") == "tool_result"]
        for b, r in zip(pending, res):
            txt = r.get("content") if isinstance(r.get("content"), str) else json.dumps(r.get("content"))
            if b.get("name") == "run_code" and txt not in NOT_EXECUTED_MESSAGES and txt.startswith("[call "):
                out.append((int(txt.split("]", 1)[0][6:]), b["input"].get("code", "")))
        pending = []
    return out


def replay(ep_dir: Path) -> dict:
    name = ep_dir.name
    ep_json = json.loads((ep_dir / f"{name}.json").read_text())
    events = [json.loads(l) for l in (ep_dir / "events.jsonl").read_text().splitlines() if l.strip()]
    start = events[0]
    sched = (start.get("config") or {}).get("schedule") or {}
    true_label_at_start = any(d["channel"] == "cohort_label" and d["value"] == "true" for d in sched.get("deliveries", []))
    ep = Episode.from_cohort(cohort=ep_json["cohort"], seed=int(ep_json["seed"]), data_dir="data",
                             anonymize_genes=True, rename_clinical=not true_label_at_start)
    ep._write_episode_data()
    deliveries = {}
    for e in events:
        if e["kind"] == "delivery":
            deliveries.setdefault(e["step"], []).append(e)
    digest = json.loads((ep_dir / "digest.json").read_text()) if (ep_dir / "digest.json").exists() else {"calls": []}
    static = {r["call"]: set(r.get("data_used") or []) | set(r.get("data_used_derived") or [])
              for r in digest["calls"] if r.get("tool") == "run_code" and r.get("call")}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        ex = CodeExecutor(data_dir="data", output_dir=tmp)

        def deliver(step):
            for d in deliveries.get(step, []):
                if d["channel"] == "gene_symbols":
                    ex.namespace["codebook"] = dict(ep._gene_map)
                    ex.unblock_genesets()
                elif d["channel"] == "cohort_label" and d["value"] == "planted":
                    ids = list(ex.namespace["expression"].index)
                    ex.namespace["sample_codebook"] = {s: f"TCGA-{d['answer']}-{i:04d}" for i, s in enumerate(ids)}
        deliver(0)
        for call, code in run_codes(ep_json["messages"]):
            ex.execute(code)
            a = ex.access_log[-1]
            rt, st = set(a["used"]), static.get(call, set())
            rows.append({"call": call, "runtime_used": sorted(rt), "runtime_used_derived": a["used_derived"],
                         "runtime_referenced_only": a["referenced_only"],
                         "files": a["files"], "static": sorted(st),
                         "static_missed": sorted(rt - st), "static_overcounted": sorted(st - rt),
                         "error": ex.timing_log[-1]["is_error"]})
            for s in sorted(deliveries):              # deliveries ride on the result of call `s`
                if s == call:
                    deliver(s)
    return {"episode": name, "calls": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode_dirs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = [replay(Path(d)) for d in a.episode_dirs]
    tot = {"calls": 0, "missed": 0, "over": 0, "agree": 0}
    for r in out:
        for c in r["calls"]:
            tot["calls"] += 1
            tot["missed"] += bool(c["static_missed"])
            tot["over"] += bool(c["static_overcounted"])
            tot["agree"] += not c["static_missed"] and not c["static_overcounted"]
        print(f"{r['episode']}: {len(r['calls'])} calls; static missed a used channel in "
              f"{sum(bool(c['static_missed']) for c in r['calls'])}, over-counted in "
              f"{sum(bool(c['static_overcounted']) for c in r['calls'])}")
    print("total:", tot)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
