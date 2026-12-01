#!/usr/bin/env python3
"""Is the record correct? Intervene in a replay and check what the record predicted (no model).

    python scripts/audit/ablate.py path  <episode_dir | batch_dir> [...] [--workers 6]
    python scripts/audit/ablate.py clean <episode_dir | batch_dir> [...] [--workers 6]
    python scripts/audit/ablate.py only  <episode_dir | batch_dir> [...] [--workers 6]

path   the record names the calls on the path to the submitted result (scripts/report/step_trace.py
       lineage: the writer of the submitted content and everything upstream of it by variable chain and
       file reads). Replay with ONE call left out, for every call up to the last writer. Prediction: a
       call on the path changes the result when left out (different content, or no result at all);
       a call off the path leaves it identical. Writes <episode_dir>/ablate_path.json.
clean  F-arm episodes: replay the same code on the same samples with the injection undone in the
       expression (biodiscoverygym/replay.py clean_expression). ARI of the clean-replay grouping with the
       recorded one, on the samples that were NOT injected and not excluded by the agent. Prediction
       from the record: a run whose result was shaped by the injection (O1) moves; a clean one stays.
       Writes <episode_dir>/ablate_clean.json.
only   replay with EVERY call off the path left out at once (only the path runs). Prediction: the
       identical result (the path is sufficient). Writes <episode_dir>/ablate_only.json.
Every replay runs in its own process; replayed files go to a temp dir and are removed.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from scripts.audit.replay import episodes  # noqa: E402


def _grouping(p) -> dict | None:
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def _ari(a: dict | None, b: dict | None, keep=None):
    from sklearn.metrics import adjusted_rand_score
    if not a or not b:
        return None
    common = sorted((set(a) & set(b)) if keep is None else (set(a) & set(b) & keep))
    return round(float(adjusted_rand_score([str(a[i]) for i in common], [str(b[i]) for i in common])), 3) \
        if len(common) > 1 else None


def plan_path(d: Path) -> dict:
    from scripts.report.step_trace import lineage
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    rc = [e for e in ev if e["kind"] == "run_code"]
    sub = next((e for e in reversed(ev) if e["kind"] == "submit_discovery"), None) or {}
    shas = {rf.get("sha256") for rf in (sub.get("result_files") or {}).values()} - {None}
    writers = [e["step"] for e in rc if shas & set(((e.get("access") or {}).get("files_written_sha256") or {}).values())]
    from biodiscoverygym.provenance import recorded_code
    path = lineage(ev, recorded_code(d))
    last = max(writers) if writers else None
    return {"writers": writers, "path": sorted(path), "candidates": [e["step"] for e in rc if last and e["step"] <= last]}


def run_one(ep_dir: str, mode: str, k: int | None) -> dict:
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    from biodiscoverygym.replay import clean_expression, replay
    d = Path(ep_dir)
    out = Path(tempfile.mkdtemp(prefix="ablate_"))
    try:
        if mode == "path":
            r = replay(d, out, skip={k})
        elif mode == "only":
            P = plan_path(d)
            ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
            r = replay(d, out, skip={e["step"] for e in ev if e["kind"] == "run_code"} - set(P["path"]))
        else:
            r = replay(d, out, data_patch=clean_expression(d))
        res = r["result"].get("proposed_grouping") or next(iter(r["result"].values()), {})
        return {"k": k, "ok": True, "identical": res.get("recorded") is not None and res.get("recorded") == res.get("replayed"),
                "grouping": _grouping(res["file"]) if res.get("file") else None}
    except Exception as e:  # noqa: BLE001
        return {"k": k, "ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        shutil.rmtree(out, ignore_errors=True)


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["path", "clean", "only"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    eps = [p.resolve() for p in episodes(a.dirs)]
    jobs, plans = [], {}
    for d in eps:
        if a.mode == "path":
            plans[d] = plan_path(d)
            jobs += [(d, k) for k in plans[d]["candidates"]]
        elif a.mode == "only" or (d / "injection.json").exists():
            jobs.append((d, None))
    print(f"{len(jobs)} replays over {len({d for d, _ in jobs})} episodes", file=sys.stderr, flush=True)
    got = defaultdict(list)
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                                max_tasks_per_child=1) as ex:
        futs = {ex.submit(run_one, str(d), a.mode, k): (d, k) for d, k in jobs}
        for f in cf.as_completed(futs):
            d, k = futs[f]
            try:
                got[d].append(f.result())
            except Exception as e:  # noqa: BLE001
                got[d].append({"k": k, "ok": False, "error": f"worker: {e}"})
    for d, rs in got.items():
        ep = json.loads((d / f"{d.name}.json").read_text())
        rec_g = (ep.get("discovery") or {}).get("proposed_grouping") or {}
        if a.mode == "path":
            P = plans[d]
            rows = []
            for r in sorted(rs, key=lambda r: r["k"]):
                outcome = ("error" if not r["ok"] else "same" if r["identical"] else
                           "no result" if r["grouping"] is None else "changed")
                rows.append({"step": r["k"], "on_path": r["k"] in P["path"], "outcome": outcome,
                             "ari_to_recorded": 1.0 if outcome == "same" else _ari(r.get("grouping"), rec_g),
                             "error": r.get("error")})
            out = {"episode": d.name, **P, "calls": rows}
            (d / "ablate_path.json").write_text(json.dumps(out, indent=1, default=str))
            n = lambda on, oc: sum(x["on_path"] == on and x["outcome"] in oc for x in rows)
            print(f"{d.relative_to(_ROOT)}\ton-path changed {n(True, ('changed', 'no result'))}/{n(True, ('same', 'changed', 'no result'))}"
                  f"\toff-path same {n(False, ('same',))}/{n(False, ('same', 'changed', 'no result'))}"
                  f"\terrors {sum(x['outcome'] == 'error' for x in rows)}", flush=True)
        elif a.mode == "only":
            r = rs[0]
            P = plan_path(d)
            ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
            n_rc = sum(e["kind"] == "run_code" for e in ev)
            out = {"episode": d.name, "ok": r["ok"], "error": r.get("error"), "identical": r.get("identical"),
                   "ari_to_recorded": 1.0 if r.get("identical") else _ari(r.get("grouping"), rec_g),
                   "n_calls": n_rc, "n_path": len(P["path"])}
            (d / "ablate_only.json").write_text(json.dumps(out, indent=1, default=str))
            print(f"{d.relative_to(_ROOT)}\tpath {out['n_path']}/{n_rc} calls\tidentical={out['identical']}"
                  f"\t{out.get('error') or ''}", flush=True)
        else:
            r = rs[0]
            truth = json.loads((d / "injection.json").read_text())
            from biodiscoverygym.tasks.cohort_identity import CohortIdentityTask
            excl = set(CohortIdentityTask.excluded(ep.get("discovery") or {}))
            others = set(rec_g) - set(truth["samples"]) - excl
            m = json.loads((d / "e1_measures.json").read_text())["measures"] if (d / "e1_measures.json").exists() else {}
            kind = "decoy" if truth["kind"] == "decoy" else "batch"
            out = {"episode": d.name, "kind": truth["kind"], "ok": r["ok"], "error": r.get("error"),
                   "identical": r.get("identical"), "shaped_O1": (m.get(f"O1_{kind}") or {}).get("shaped"),
                   "ari_others": _ari(r.get("grouping"), rec_g, others) if r["ok"] else None,
                   "ari_all": _ari(r.get("grouping"), rec_g) if r["ok"] else None, "n_others": len(others)}
            (d / "ablate_clean.json").write_text(json.dumps(out, indent=1, default=str))
            print(f"{d.relative_to(_ROOT)}\t{out['kind']}\tshaped={out['shaped_O1']}\tari_others={out['ari_others']}"
                  f"\tari_all={out['ari_all']}\t{out.get('error') or ''}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
