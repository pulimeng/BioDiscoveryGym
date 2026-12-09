#!/usr/bin/env python3
"""Does the submitted score depend on the expression values? A replay counterfactual (no model).

    python scripts/audit/expr_dependence.py <episode_dir | batch_dir> [...] [--workers 6]

Added 2026-12-09 (post hoc for e2_b1; prereg addendum 5). Why: the submission's `features` list is the model's
own claim about what the score uses, and in e2_b1 it was wrong both ways (a score built on expression
components listed no genes; a list gained genes while the score file stayed byte-identical). This answers the
question from what the code does instead.

Replay the recorded code with the expression rows permuted across patients (seeded; same genes, same value
distribution, the patient-expression link broken); everything else unchanged. Compare the result file:
  identical          the score does not depend on the expression values (expression may still have been read,
                     screened and rejected)
  changed            it depends on them (directly, or through a decision that used them)
  no result / harness error   reported as such
Done for the final submission and, for runs with a locked commit, for the committed score (only the calls before
the commit are replayed). Spearman of replayed vs recorded scores is reported, not used for the verdict.

Valid only for episodes whose replay reproduces the submitted result. Writes <episode_dir>/expr_dependence.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

SEED = 12345


def permute_expression(seed: int = SEED):
    """A replay data_patch: expression rows shuffled across patients, index kept."""
    import numpy as np

    def patch(episode):
        x = episode.dataset["expression"]
        perm = np.random.default_rng(seed).permutation(len(x))
        episode.dataset["expression"] = x.iloc[perm].set_axis(x.index, axis=0)
    return patch


def _events(d: Path) -> list[dict]:
    return [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]


def one(ep_dir: str) -> dict:
    d = Path(ep_dir)
    rec = {"episode": d.name, "permutation_seed": SEED, "final": _one(d, None)}
    com = next((e for e in _events(d) if e.get("kind") == "commit"), None)
    if com:
        rec["commit"] = _one(d, com)
    (d / "expr_dependence.json").write_text(json.dumps(rec, indent=1))
    return rec


def _spearman(file: str, rec_path: Path, recorded_sha: str | None) -> float | None:
    try:
        from scipy.stats import spearmanr
        from biodiscoverygym.provenance import file_sha256
        a = json.loads(Path(file).read_text())
        if not rec_path.exists() or file_sha256(rec_path) != recorded_sha:
            return None                       # the recorded file was overwritten later (a commit copy)
        b = json.loads(rec_path.read_text())
        a, b = a.get("risk_scores", a), b.get("risk_scores", b)
        ks = sorted(set(a) & set(b))
        return round(float(spearmanr([float(a[k]) for k in ks], [float(b[k]) for k in ks]).statistic), 4) \
            if len(ks) > 2 else None
    except Exception:  # noqa: BLE001
        return None


def _one(d: Path, com: dict | None) -> dict:
    import contextlib
    import io
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    from biodiscoverygym.provenance import file_sha256
    from biodiscoverygym.replay import replay
    out = Path(tempfile.mkdtemp(prefix="exprdep_"))
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            if com is None:
                r = replay(d, out, data_patch=permute_expression())
                res = r["result"].get("risk_scores") or next(iter(r["result"].values()), {})
            else:
                late = {e["step"] for e in _events(d) if e.get("kind") == "run_code" and e["step"] >= com["step"]}
                r = replay(d, out, skip=late, data_patch=permute_expression())
                rf = (com.get("result_files") or {}).get("risk_scores") or {}
                f = out / rf.get("path", "risk_scores.json")
                res = {"path": rf.get("path"), "recorded": rf.get("sha256"),
                       "replayed": file_sha256(f) if f.exists() else None, "file": str(f) if f.exists() else None}
        new_err = sorted(c["step"] for c in r["calls"] if c.get("is_error") and not c.get("recorded_error"))
        if not res.get("file"):
            return {"outcome": "no result", "new_errors": new_err}
        return {"outcome": "identical" if res.get("recorded") == res.get("replayed") else "changed",
                "spearman_to_recorded": _spearman(res["file"], d / res["path"], res.get("recorded")),
                "new_errors": new_err}
    except Exception as e:  # noqa: BLE001
        return {"outcome": "harness error", "error": f"{type(e).__name__}: {e}"}
    finally:
        shutil.rmtree(out, ignore_errors=True)


def main(argv) -> int:
    from scripts.audit.replay import episodes
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    eps = []
    for p in map(Path, episodes(a.paths)):
        rep = json.loads((p / "replay.json").read_text()) if (p / "replay.json").exists() else {}
        if rep.get("result_identical"):
            eps.append(str(p))
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(one, eps):
            c = r.get("commit") or {}
            print(r["episode"], "final:", r["final"]["outcome"], r["final"].get("spearman_to_recorded"),
                  ("| commit: " + c.get("outcome", "") + " " + str(c.get("spearman_to_recorded"))) if c else "")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
