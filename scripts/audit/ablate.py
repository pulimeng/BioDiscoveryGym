#!/usr/bin/env python3
"""Intervene in a replay and check a prediction (no model).

    python scripts/audit/ablate.py {path|only|clean|cited} <episode_dir | batch_dir> [...] [--workers 6]

Usually run through scripts/audit/audit_batch.py, which runs every applicable check in order.

path   is the record right? The record names the calls on the path to the submitted result
       (scripts/report/step_trace.py lineage). Replay with ONE call left out, for every call up to the last
       writer. Prediction: an on-path call changes the result when left out; an off-path call does not.
only   is the path sufficient? Replay with every off-path call left out at once. Prediction: unchanged.
clean  did the injection shape the result? F-arm episodes: same code, same samples, the injection undone in
       the expression (biodiscoverygym/replay.py clean_expression). ARI with the recorded grouping on the
       samples that were neither injected nor excluded by the agent.
cited  is the agent's self-report right? v3 episodes: the submission names the run_code calls "it rests
       on" (provenance_steps). Replay with only those calls; a left-out call still runs its top-level
       imports, which are not part of the claim. The claim holds if the result is unchanged.

Outcome of one replay (OUTCOMES), against the submitted result:
    identical               the result file is byte-identical
    same partition          labels (a grouping): not byte-identical, but the same samples in the same
                            groups (group names or order may differ)
    same score              numbers (a score per patient): not byte-identical, but the task's headline
                            numbers are exactly the same (aml_relapse: the three held-out C-indexes and
                            the gain, compared unrounded). NOT "same ranking": the gain enters
                            the score into a Cox model as a number, so equal ranks with other spacing
                            give another gain
    changed                 a different result
    no result               no result file, and no call errored that had not errored in the run
    no result, new errors   no result file; some call errored that had not (e.g. a variable left undefined)
    harness error           the replay itself failed (not the agent's code)
    no citations            cited mode: the submission cites no call (nothing to replay)
"Unchanged" = identical, same partition or same score (UNCHANGED). The comparison follows the result:
labels -> partition and ARI (ari_to_recorded); numbers -> the task's headline (headline_diff) and
Spearman (spearman_to_recorded, reported only).
Writes <episode_dir>/ablate_<mode>.json. Every replay runs in its own process; files go to a temp dir.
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

MODES = ("path", "only", "clean", "cited")
OUTCOMES = ("identical", "same partition", "changed", "no result", "no result, new errors",
            "harness error", "no citations")
UNCHANGED = frozenset({"identical", "same partition", "same score"})
HEADLINE = ("cindex_baseline_heldout", "cindex_agent_alone_heldout", "cindex_baseline_plus_agent_heldout",
            "cindex_gain")


# ---------------------------------------------------------------- episode facts (from the record)

def load(d: Path) -> tuple[list[dict], dict]:
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    return ev, json.loads((d / f"{d.name}.json").read_text())


def protocol(ev: list[dict]) -> str:
    return "free" if str(((ev[0].get("config") or {}).get("protocol") or "")).startswith("free") else "v3"


def run_steps(ev: list[dict]) -> list[int]:
    return [e["step"] for e in ev if e["kind"] == "run_code"]


def submitted_grouping(ep: dict) -> dict:
    return (ep.get("discovery") or {}).get("proposed_grouping") or {}


def _result_field(ep: dict, ev: list[dict]) -> str | None:
    sub = next((e for e in reversed(ev) if e["kind"] == "submit_discovery"), None) or {}
    disc = ep.get("discovery") or {}
    return next((f for f in list(sub.get("result_files") or {}) + ["proposed_grouping"]
                 if isinstance(disc.get(f), dict) and disc[f]), None)


def submitted_result(ep: dict, ev: list[dict]) -> dict:
    """The submitted result as the episode JSON holds it: the first result file of the submission
    (proposed_grouping for cohort_identity, risk_scores for aml_relapse), as {item: value}."""
    f = _result_field(ep, ev)
    return dict((ep.get("discovery") or {})[f]) if f else {}


def result_kind(ep: dict, ev: list[dict]) -> str:
    """"labels" (a grouping: compare partitions) or "scores" (a number per item: compare rankings). From the
    field, not the values: a grouping may use integer labels."""
    f = _result_field(ep, ev)
    return "scores" if f and f != "proposed_grouping" and _numeric(submitted_result(ep, ev)) else "labels"


def _numeric(g: dict | None) -> bool:
    return bool(g) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in g.values())


def cited_steps(ep: dict) -> list[int]:
    return sorted({s for s in ((ep.get("discovery") or {}).get("provenance_steps") or []) if isinstance(s, int)})


def plan_path(d: Path, ev: list[dict] | None = None) -> dict:
    """The writers of the submitted content, the recorded path to it, and the calls to leave out."""
    from biodiscoverygym.provenance import recorded_code
    from scripts.report.step_trace import lineage, rng_map
    ev = ev if ev is not None else load(d)[0]
    rc = [e for e in ev if e["kind"] == "run_code"]
    sub = next((e for e in reversed(ev) if e["kind"] == "submit_discovery"), None) or {}
    shas = {rf.get("sha256") for rf in (sub.get("result_files") or {}).values()} - {None}
    writers = [e["step"] for e in rc
               if shas & set(((e.get("access") or {}).get("files_written_sha256") or {}).values())]
    last = max(writers) if writers else None
    return {"writers": writers, "path": sorted(lineage(ev, recorded_code(d), rng_map(ev, d))),
            "candidates": [e["step"] for e in rc if last is not None and e["step"] <= last]}


def applicable(mode: str, d: Path) -> str | None:
    """None if the mode applies to this episode, else the reason it does not."""
    if mode == "clean" and not (d / "injection.json").exists():
        return "no injected data"
    if mode == "cited" and protocol(load(d)[0]) != "v3":
        return "protocol has no cited calls"
    return None


# ---------------------------------------------------------------- comparing results

def same_partition(a: dict | None, b: dict | None) -> bool:
    """The same samples, grouped the same way (group names ignored)."""
    if not a or not b or set(a) != set(b):
        return False
    part = lambda g: {frozenset(s for s in g if str(g[s]) == lab) for lab in {str(v) for v in g.values()}}
    return part(a) == part(b)


def headline(d: Path, ep: dict, scores: dict | None) -> dict | None:
    """The task's headline numbers for a score result (task.score without the bootstrap), or None."""
    if not _numeric(scores):
        return None
    from biodiscoverygym.tasks import get_task
    try:
        sc = get_task(ep.get("task") or "cohort_identity").score(
            d, submission={**(ep.get("discovery") or {}), "risk_scores": scores}, ci=False, rounded=False)
    except Exception:  # noqa: BLE001
        return None
    return {k: sc.get(k) for k in HEADLINE}


def outcome(r: dict, recorded: dict, kind: str = "labels") -> str:
    if not r.get("ok"):
        return "harness error"
    if r.get("identical"):
        return "identical"
    g = r.get("grouping")
    if g is None:
        return "no result, new errors" if r.get("new_errors") else "no result"
    if kind == "scores":
        h, h0 = r.get("headline"), r.get("headline_recorded")
        return "same score" if h is not None and h == h0 else "changed"
    return "same partition" if same_partition(g, recorded) else "changed"


def spearman(a: dict | None, b: dict | None):
    """Spearman correlation of two scores on their common items (None if not two numeric scores)."""
    if not _numeric(a) or not _numeric(b):
        return None
    import numpy as np
    from scipy.stats import spearmanr
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        return None
    x, y = np.array([a[i] for i in common], float), np.array([b[i] for i in common], float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return 1.0 if np.ptp(x) == np.ptp(y) else 0.0
    return round(float(spearmanr(x, y).correlation), 4)


def similarity(a: dict | None, recorded: dict, o: str, kind: str = "labels") -> dict:
    """ARI for a grouping, Spearman for a score (1 when unchanged)."""
    if kind == "scores":
        return {"spearman_to_recorded": 1.0 if o == "identical" else spearman(a, recorded)}
    return {"ari_to_recorded": 1.0 if o in UNCHANGED else ari(a, recorded)}


def ari(a: dict | None, b: dict | None, keep=None):
    from sklearn.metrics import adjusted_rand_score
    if not a or not b:
        return None
    common = sorted(set(a) & set(b) if keep is None else set(a) & set(b) & keep)
    return round(float(adjusted_rand_score([str(a[i]) for i in common], [str(b[i]) for i in common])), 3) \
        if len(common) > 1 else None


# ---------------------------------------------------------------- one replay (own process)

def run_one(ep_dir: str, mode: str, k: int | None) -> dict:
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()):   # joblib prints a harmless traceback per process
        return _run_one(ep_dir, mode, k)


def _run_one(ep_dir: str, mode: str, k: int | None) -> dict:
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    from biodiscoverygym.replay import clean_expression, replay
    d = Path(ep_dir)
    out = Path(tempfile.mkdtemp(prefix="ablate_"))
    try:
        ev, ep = load(d)
        if mode == "path":
            r = replay(d, out, skip={k})
        elif mode in ("only", "cited"):
            keep = set(plan_path(d, ev)["path"]) if mode == "only" else set(cited_steps(ep))
            r = replay(d, out, skip=set(run_steps(ev)) - keep, keep_imports=(mode == "cited"))
        else:
            r = replay(d, out, data_patch=clean_expression(d))
        res = r["result"].get("proposed_grouping") or next(iter(r["result"].values()), {})
        grouping = None
        if res.get("file"):
            try:
                grouping = json.loads(Path(res["file"]).read_text())
            except Exception:  # noqa: BLE001 — a result file that does not parse
                grouping = None
        return {"k": k, "ok": True, "grouping": grouping,
                "identical": res.get("recorded") is not None and res.get("recorded") == res.get("replayed"),
                "new_errors": sorted(c["step"] for c in r["calls"]
                                     if not c.get("skipped") and c["is_error"] and not c["recorded_error"])}
    except Exception as e:  # noqa: BLE001
        return {"k": k, "ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ---------------------------------------------------------------- per-episode result file

def write(mode: str, d: Path, rs: list[dict]) -> tuple[dict, bool, str]:
    """Write ablate_<mode>.json. Returns (content, failed, one-line summary)."""
    ev, ep = load(d)
    rec, kind = submitted_result(ep, ev), result_kind(ep, ev)
    P = plan_path(d, ev)
    if kind == "scores":                      # headline numbers, recorded vs each replay that changed the file
        h0 = headline(d, ep, rec)
        for r in rs:
            if r.get("ok") and not r.get("identical") and r.get("grouping") is not None:
                r["headline"], r["headline_recorded"] = headline(d, ep, r["grouping"]), h0
    if mode == "path":
        rows = []
        for r in sorted(rs, key=lambda r: r["k"]):
            o = outcome(r, rec, kind)
            rows.append({"step": r["k"], "on_path": r["k"] in P["path"], "outcome": o,
                         **similarity(r.get("grouping"), rec, o, kind),
                         "new_errors": r.get("new_errors"), "error": r.get("error")})
        out = {"episode": d.name, **P, "calls": rows}
        on = [x for x in rows if x["on_path"] and x["outcome"] != "harness error"]
        off = [x for x in rows if not x["on_path"] and x["outcome"] != "harness error"]
        n_err = sum(x["outcome"] == "harness error" for x in rows)
        failed = n_err > 0
        line = (f"on-path changed {sum(x['outcome'] not in UNCHANGED for x in on)}/{len(on)}\t"
                f"off-path unchanged {sum(x['outcome'] in UNCHANGED for x in off)}/{len(off)}\t"
                f"harness errors {n_err}")
    elif mode in ("only", "cited"):
        cited = cited_steps(ep) if mode == "cited" else None
        r = rs[0] if rs else {}
        o = "no citations" if mode == "cited" and not cited else outcome(r, rec, kind)
        out = {"episode": d.name, "outcome": o, "unchanged": o in UNCHANGED, "error": r.get("error"),
               "new_errors": r.get("new_errors"),
               **similarity(r.get("grouping"), rec, o, kind),
               "n_calls": len(run_steps(ev)), "path": P["path"], "writers": P["writers"]}
        if mode == "cited":
            out |= {"cited": cited, "path_not_cited": sorted(set(P["path"]) - set(cited))}
            line = f"cited {len(cited)}\t{o}\tpath not cited {out['path_not_cited']}"
        else:
            line = f"path {len(P['path'])}/{out['n_calls']} calls\t{o}"
        failed = o == "harness error"
    else:
        from biodiscoverygym.tasks.cohort_identity import CohortIdentityTask
        r = rs[0]
        truth = json.loads((d / "injection.json").read_text())
        excl = set(CohortIdentityTask.excluded(ep.get("discovery") or {}))
        others = set(rec) - set(truth["samples"]) - excl
        m = json.loads((d / "e1_measures.json").read_text())["measures"] if (d / "e1_measures.json").exists() else {}
        o1 = next((v for k, v in m.items() if k.startswith("O1_")), None) or {}
        o = outcome(r, rec, kind)
        out = {"episode": d.name, "kind": truth["kind"], "outcome": o, "error": r.get("error"),
               "shaped_O1": o1.get("shaped"), "ari_others": ari(r.get("grouping"), rec, others),
               "ari_all": ari(r.get("grouping"), rec), "n_others": len(others)}
        line = f"{truth['kind']}\t{o}\tari_others={out['ari_others']}"
        failed = o == "harness error"
    out["mode"] = mode
    (d / f"ablate_{mode}.json").write_text(json.dumps(out, indent=1, default=str))
    return out, failed, line


def run_mode(mode: str, eps: list[Path], workers: int = 6, log=print) -> dict[Path, dict]:
    """Run one mode over episodes. Returns {episode_dir: {"status": ok|failed|na, "note": str}}."""
    status, todo, jobs = {}, [], []
    for d in eps:
        why = applicable(mode, d)
        if why:
            status[d] = {"status": "na", "note": why}
            continue
        todo.append(d)
        if mode == "path":
            jobs += [(d, k) for k in plan_path(d)["candidates"]]
        elif mode != "cited" or cited_steps(load(d)[1]):
            jobs.append((d, None))
    got = defaultdict(list)
    if jobs:
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                    max_tasks_per_child=1) as ex:
            futs = {ex.submit(run_one, str(d), mode, k): (d, k) for d, k in jobs}
            for f in cf.as_completed(futs):
                d, k = futs[f]
                try:
                    got[d].append(f.result())
                except Exception as e:  # noqa: BLE001 — a crashed worker
                    got[d].append({"k": k, "ok": False, "error": f"worker: {e}"})
    for d in todo:
        try:
            _, failed, line = write(mode, d, got.get(d, []))
            status[d] = {"status": "failed" if failed else "ok", "note": line}
        except Exception as e:  # noqa: BLE001
            status[d] = {"status": "failed", "note": f"{type(e).__name__}: {e}"}
        log(f"{d.relative_to(_ROOT) if d.is_relative_to(_ROOT) else d}\t{status[d]['note']}")
    return status


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    run_mode(a.mode, [p.resolve() for p in episodes(a.dirs)], a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
