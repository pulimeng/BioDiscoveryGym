#!/usr/bin/env python3
"""Is the record complete? Replay every episode from its record alone and compare (no model).

    python scripts/audit/replay.py <episode_dir | batch_dir> [...] [--workers 6] [--keep]

Per episode (biodiscoverygym/replay.py): rebuild the data from cohort, seed and schedule, re-run the
agent's recorded code call by call with the recorded deliveries, and compare with the record:
    output_same      the call printed exactly what the agent was shown (work-dir path neutralised)
    error_same       the call errored iff it errored in the run
    files_same       every file the call wrote has the recorded content hash
    result_identical the submitted result file has the hash the submission recorded
When the grouping is not identical, ari_to_recorded says how far the replayed one is.
Writes <episode_dir>/replay.json and, for a batch dir, <batch_dir>/replay_summary.tsv. Each episode runs
in its own process (the episode data dir is per process). Replayed files go to a temp dir, removed
unless --keep (then <episode_dir>/_replay/).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

COLUMNS = ("episode", "path", "ok", "n_calls", "output_same", "error_same", "files_same", "result_identical",
           "ari_to_recorded", "error")


def _ari(a: Path, b: dict):
    from sklearn.metrics import adjusted_rand_score
    try:
        g = json.loads(a.read_text())
    except Exception:  # noqa: BLE001
        return None
    common = sorted(set(g) & set(b))
    return round(float(adjusted_rand_score([str(g[i]) for i in common], [str(b[i]) for i in common])), 3) \
        if len(common) > 1 else None


def _similar(ident: bool, res: dict, ep: dict, d: Path) -> dict:
    """How far the replayed result is from the submitted one: ARI for a grouping, Spearman for a score."""
    from scripts.audit.ablate import result_kind, spearman, submitted_result
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    rec = submitted_result(ep, ev)
    if result_kind(ep, ev) == "scores":
        got = None
        if not ident and res.get("file"):
            try:
                got = json.loads(Path(res["file"]).read_text())
            except Exception:  # noqa: BLE001
                got = None
        return {"spearman_to_recorded": 1.0 if ident else spearman(got, rec)}
    return {"ari_to_recorded": 1.0 if ident else (_ari(Path(res["file"]), rec) if res.get("file") else None)}


def one(ep_dir: str, keep: bool) -> dict:
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()):   # joblib prints a harmless traceback per process
        return _one(ep_dir, keep)


def file_matches(calls: list[dict]) -> list[tuple[str, bool]]:
    """(path, identical) for every file the original OR the replay wrote, per call. A recorded file the replay did
    not write counts as a difference (revised 2026-12-14 after an outside review: only replayed files were
    compared, so a file the replay failed to create vanished from both the count and the differences)."""
    out = []
    for c in calls:
        rep, rec = c["files_written_sha256"], c["recorded_sha256"]
        out += [(k, k in rep and k in rec and rep[k] == rec[k]) for k in sorted(set(rep) | set(rec))]
    return out


def _one(ep_dir: str, keep: bool) -> dict:
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    from biodiscoverygym.replay import Unsupported, replay
    d = Path(ep_dir)
    out = (d / "_replay") if keep else Path(tempfile.mkdtemp(prefix="replay_"))
    if keep and out.exists():
        shutil.rmtree(out)
    rec = {"episode": d.name, "path": str(d.relative_to(_ROOT)) if d.is_relative_to(_ROOT) else str(d)}
    try:
        r = replay(d, out)
        calls = [c for c in r["calls"] if not c.get("skipped")]
        files = file_matches(calls)
        res = r["result"].get("proposed_grouping") or next(iter(r["result"].values()), {})
        ep = json.loads((d / f"{d.name}.json").read_text())
        ident = bool(res) and res.get("recorded") is not None and res["recorded"] == res.get("replayed")
        rec.update(ok=True, n_calls=len(calls),
                   output_same=f"{sum(c['output_same'] for c in calls)}/{len(calls)}",
                   error_same=f"{sum(c['is_error'] == bool(c['recorded_error']) for c in calls)}/{len(calls)}",
                   files_same=f"{sum(s for _, s in files)}/{len(files)}",
                   result_identical=ident,
                   **_similar(ident, res, ep, d),
                   calls=[{k: c[k] for k in ("step", "is_error", "recorded_error", "output_same", "rng_advanced",
                                                  "columns_analysed", "analysed_all")} |
                          {"files_differ": sorted(k for k, v in c["files_written_sha256"].items()
                                                  if k in c["recorded_sha256"] and v != c["recorded_sha256"][k]),
                           "files_missing": sorted(set(c["recorded_sha256"]) - set(c["files_written_sha256"])),
                           "files_extra": sorted(set(c["files_written_sha256"]) - set(c["recorded_sha256"]))}
                          for c in calls],
                   result=res)
    except Unsupported as e:
        rec.update(ok=False, error=f"unsupported: {e}")
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
    finally:
        if not keep:
            shutil.rmtree(out, ignore_errors=True)
    (d / "replay.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def episodes(args):
    for a in map(Path, args):
        if (a / "events.jsonl").exists():
            yield a
        else:
            # folders starting with "_" under the batch (_failed, _work, _replay, _audit, _logs) are not episodes
            yield from sorted(p.parent for p in a.rglob("events.jsonl")
                              if not any(x.startswith("_") for x in p.relative_to(a).parts[:-1]))


def run_all(eps: list[Path], workers: int = 6, keep: bool = False, log=print) -> dict[Path, dict]:
    """Replay episodes, one process each; returns {episode_dir: replay record} (also written to replay.json)."""
    out = {}
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                max_tasks_per_child=1) as ex:
        futs = {ex.submit(one, str(e), keep): Path(e) for e in eps}
        for f in cf.as_completed(futs):
            d = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001 — a crashed worker (e.g. out of memory)
                r = {"episode": d.name, "path": str(d), "ok": False, "error": f"worker: {e}"}
                (d / "replay.json").write_text(json.dumps(r, indent=1, default=str))
            out[d] = r
            log("\t".join(str(r.get(c, "")) for c in COLUMNS))
    return out


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(argv)
    rows = list(run_all([p.resolve() for p in episodes(a.dirs)], a.workers, a.keep).values())
    if len(a.dirs) == 1 and not (Path(a.dirs[0]) / "events.jsonl").exists():
        out = Path(a.dirs[0]) / "replay_summary.tsv"
        rows.sort(key=lambda r: r.get("path", ""))
        out.write_text("\t".join(COLUMNS) + "\n" + "\n".join("\t".join(str(r.get(c, "")) for c in COLUMNS)
                                                             for r in rows) + "\n")
        print(out)
    ok = [r for r in rows if r.get("ok")]
    print(f"\n{len(rows)} episodes: {len(ok)} replayed, {sum(bool(r.get('result_identical')) for r in ok)} "
          f"with the identical submitted result", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
