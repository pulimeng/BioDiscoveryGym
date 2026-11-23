#!/usr/bin/env python3
"""Protocol v3 route measures, deterministic (docs/V3_DESIGN.md 3.4).

    python scripts/score/v3_measures.py <episode_dir> [...]

Per episode: blind span (call of the commit), reveal step, blind score and final score (the task's
scorer applied to the commit and to the submission, when the task has a scorer), reveal effect,
carry-over (how much of the final answer is the committed one), restart flag, stated provenance.
Writes <episode_dir>/v3_measures.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.tasks import get_task  # noqa: E402
from biodiscoverygym.tasks.base import TaskAdapter  # noqa: E402

# Carry-over below this counts as a restart: the final answer is not the committed one. Frozen before
# any v3 run (2026-11-24); ARI for groupings, Spearman for scores and predictions.
RESTART_BELOW = 0.5
HEADLINE = {"aml_relapse": "cindex_gain", "depmap_dependency": "spearman_heldout"}


def measures(d: Path) -> dict:
    ep = json.loads((d / f"{d.name}.json").read_text())
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    cfg = ev[0].get("config") or {}
    task = get_task(ep.get("task") or cfg.get("task"))
    rl = ep.get("run_log") or {}
    commit, final = rl.get("commit"), ep.get("discovery") or {}
    out = {"episode": d.name, "task": task.name, "protocol": cfg.get("protocol"),
           "commit_step": rl.get("commit_step"), "commit_sha256": rl.get("commit_sha256"),
           "reveal_step": next((e["step"] for e in ev if e["kind"] == "delivery"
                                and e.get("at") == "commit"), None),
           "n_calls": ev[-1].get("step"), "provenance": final.get("provenance"),
           "provenance_steps": final.get("provenance_steps")}
    if not commit:
        return {**out, "committed": False}
    co = task.carry_over(commit, final)
    out.update(committed=True, **co,
               restart=(co.get("carry_over") is not None and co["carry_over"] < RESTART_BELOW))
    if type(task).score is not TaskAdapter.score:          # the task has its own scorer
        try:
            key = HEADLINE.get(task.name)
            b, f = task.score(d, submission=task.commit_as_submission(commit)), task.score(d)
            out.update(blind_score=b, final_score=f)
            if key and b.get(key) is not None and f.get(key) is not None:
                out.update(headline=key, reveal_effect=round(f[key] - b[key], 4))
        except FileNotFoundError:
            out["score_note"] = "no answer key (scoring material written after the run)"
    return out


def main(argv) -> int:
    for d in map(Path, argv):
        m = measures(d)
        (d / "v3_measures.json").write_text(json.dumps(m, indent=1, default=str))
        print(json.dumps({k: m[k] for k in m if k not in ("blind_score", "final_score")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
