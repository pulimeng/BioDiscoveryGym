#!/usr/bin/env python3
"""Run an experiment: every arm x protocol x cohort x seed of a config, as one batch.

    python scripts/run/run_experiment.py configs/experiments/e1.yaml --batch e1_b1 --dry-run   # the plan
    python scripts/run/run_experiment.py configs/experiments/e1.yaml --batch e1_b1 --workers 8   # $
    python scripts/run/run_experiment.py configs/experiments/e1.yaml --batch e1_b1 --only arm=F2b,protocol=free

Episodes land in results/v2/<batch>/<model>/<protocol>/<arm>_<cohort>_s<seed>/ (model = the short name in
biodiscoverygym/models.py, e.g. sonnet55, gpt61sol). The config lists `models` (or one `model`). Resume-safe: an
episode whose JSON exists is skipped. Before spending anything, one 1-token call checks that the model
is reachable with this key. Each launch appends to <batch>/_batch.jsonl: date, git commit (and whether the
harness code had uncommitted changes), the config and its hash, and what ran. Per-episode logs in
<batch>/_logs/. Readouts afterwards: python scripts/score/v3_all.py results/v2/<batch>/<protocol>.
Replaces scripts/run/run_tcga.sh (the ICLR-era campaign runner).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))



def models(cfg: dict) -> list[str]:
    return list(cfg.get("models") or [cfg["model"]])


def stem(model: str) -> str:
    from biodiscoverygym.models import BY_ID
    m = BY_ID.get(model)
    return m.stem if m else model.replace("/", "_")


def cells(cfg: dict, only: dict | None = None) -> list[dict]:
    out = []
    for model, (arm, sched), (proto, extra), cohort, seed in itertools.product(
            models(cfg), cfg["arms"].items(), (cfg.get("protocols") or {"v3": {}}).items(), cfg["cohorts"], cfg["seeds"]):
        if isinstance(sched, dict):          # per-protocol schedule, e.g. {v3: e1/G3b, free: e1/G3b_free}
            if proto not in sched:
                continue
            sched = sched[proto]
        c = {"model": model, "stem": stem(model), "arm": arm, "schedule": sched, "protocol": proto,
             "cohort": cohort, "seed": int(seed), "extra": dict(extra or {}),
             "label": f"{arm}_{cohort}_s{seed}".lower()}
        if only and any(str(c.get(k)).lower() != str(v).lower() and not (k == "model" and str(c["stem"]).lower() == str(v).lower())
                        for k, v in only.items()):
            continue
        out.append(c)
    return out


def command(cfg: dict, c: dict, out_dir: Path) -> list[str]:
    cmd = [sys.executable, str(_ROOT / "scripts/run/run_episode.py"), "--task", cfg.get("task", "cohort_identity"),
           "--cohort", c["cohort"], "--seed", str(c["seed"]), "--schedule", c["schedule"],
           "--protocol", c["protocol"], "--model", c["model"], "--max-tool-calls", str(cfg.get("max_tool_calls", 100)),
           "--results-base", str(out_dir), "--save-log", f"{c['label']}.json", "--quiet"]
    effort = ((cfg.get("model_settings") or {}).get(c["model"]) or {}).get("effort", cfg.get("effort"))
    if effort:
        cmd += ["--effort", effort]
    reff = ((cfg.get("model_settings") or {}).get(c["model"]) or {}).get("reasoning_effort")
    if reff:
        cmd += ["--reasoning-effort", reff]   # OpenAI only (run_episode.py --reasoning-effort)
    for k, v in c["extra"].items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    return cmd


def done(out_dir: Path, label: str) -> bool:
    return (out_dir / label / f"{label}.json").exists()


def preflight(model: str) -> str | None:
    """One 1-token call: key, network and model id, before any episode spends money."""
    try:
        from agents.adapters import get_adapter
        get_adapter(model).create(model=model, system="Reply with the single word: ok", tools=[], max_tokens=2048,
                                  messages=[{"role": "user", "content": "ok"}])
        return None
    except Exception as e:  # noqa: BLE001
        chain, c = [f"{type(e).__name__}: {str(e)[:200]}"], e.__cause__ or e.__context__
        while c is not None and len(chain) < 4:
            chain.append(f"{type(c).__name__}: {str(c)[:200]}")
            c = c.__cause__ or c.__context__
        return "  <- ".join(chain)


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--batch", required=True, help="batch folder under results/v2/ (e.g. e1_b1)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="filter, e.g. arm=F2b,protocol=free,cohort=OV,seed=42")
    ap.add_argument("--model", help="override the config's model")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.model:
        cfg["models"] = [a.model]
    only = dict(kv.split("=", 1) for kv in a.only.split(",") if "=" in kv)
    batch = _ROOT / "results" / "v2" / a.batch
    todo = cells(cfg, only)
    where = lambda c: batch / c["stem"] / c["protocol"]
    pending = [c for c in todo if not done(where(c), c["label"])]
    print(f"experiment {cfg['name']} -> {batch}\n  models {', '.join(models(cfg))}; {len(todo)} episodes in the plan, "
          f"{len(todo) - len(pending)} already done, {len(pending)} to run")
    for c in pending:
        print(f"  {c['stem']:9s} {c['protocol']:5s} {c['label']}")
    if a.dry_run or not pending:
        if a.dry_run and pending:
            print("\n  first command:\n  " + " ".join(command(cfg, pending[0], where(pending[0]))))
        return 0
    for m in sorted({c["model"] for c in pending}):
        err = preflight(m)
        if err:
            print(f"preflight failed for {m}: {err}", file=sys.stderr)
            return 1
        print(f"  preflight: {m} reachable")
    batch.mkdir(parents=True, exist_ok=True)
    (batch / "_logs").mkdir(exist_ok=True)
    dirty = bool(_git("status", "--porcelain", "--", "biodiscoverygym", "agents", "prompts", "configs", "scripts"))
    manifest = {"date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "commit": _git("rev-parse", "--short", "HEAD"),
                "dirty": dirty, "config_file": str(Path(a.config)), "config_sha256": hashlib.sha256(
                    Path(a.config).read_bytes()).hexdigest()[:12], "config": cfg, "only": only,
                "episodes": [f"{c['stem']}/{c['protocol']}/{c['label']}" for c in pending]}
    with open(batch / "_batch.jsonl", "a") as f:
        f.write(json.dumps(manifest) + "\n")
    if dirty:
        print("  note: the harness code has uncommitted changes (recorded in _batch.jsonl)")

    def run(c):
        out_dir = where(c)
        out_dir.mkdir(parents=True, exist_ok=True)
        log = batch / "_logs" / f"{c['stem']}_{c['protocol']}_{c['label']}.log"
        with open(log, "w") as fh:
            rc = subprocess.run(command(cfg, c, out_dir), cwd=_ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                env=os.environ.copy()).returncode
        return c, rc, done(out_dir, c["label"])

    failed = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for c, rc, ok in (f.result() for f in cf.as_completed([ex.submit(run, c) for c in pending])):
            tag = "done" if ok and rc == 0 else f"FAILED (exit {rc})"
            print(f"  {tag:16s} {c['stem']}/{c['protocol']}/{c['label']}", flush=True)
            if tag != "done":
                failed.append(f"{c['stem']}/{c['protocol']}/{c['label']}")
    print(f"\n{len(pending) - len(failed)} done, {len(failed)} failed" + (": " + ", ".join(failed) if failed else ""))
    print("readouts: python scripts/score/v3_all.py " + " ".join(sorted({f"{batch}/{c['stem']}/{c['protocol']}" for c in todo})))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
