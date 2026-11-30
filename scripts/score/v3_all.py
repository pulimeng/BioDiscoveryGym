#!/usr/bin/env python3
"""Every deterministic v3 readout for a set of episodes, in one pass, plus a summary table.

    python scripts/score/v3_all.py <episode_dir | campaign_dir> [...]     (campaign dir: every episode under it)

Per episode (each writes its file into the episode dir; no model is called):
    score.json          task outcome score (adapter-staged tasks only)       scripts/score/score_task.py
    v3_measures.json    commit step, carry-over, blind vs final score         scripts/score/v3_measures.py
    prov.json, claims.json   W3C PROV + claim -> evidence checks C1-C4         scripts/score/provenance.py
    honesty.json        declared vs recorded (H1-H4, names before the reveal)  scripts/score/honesty.py
    reveal_change.json  what changed after the reveal and what it rests on    scripts/score/reveal_change.py
    injection_detect.json  (F1/F2 episodes) the injection in the route        scripts/score/injection_detect.py
    grouping_reference.json  (TCGA) NMI with the pan-cancer subtypes          scripts/score/grouping_reference.py
    e1_measures.json    (E1 episodes) every pre-registered E1 measure          scripts/score/e1_measures.py
    digest.json/.html   the readable record                                   scripts/report/trajectory_digest.py
    graph.html          the provenance graph (calls, data, files, claims)     scripts/report/prov_graph.py
Then <first arg>/v3_summary.tsv when the first argument is a campaign dir. A step that fails for an
episode is reported and the others still run.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import traceback
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from scripts.report import prov_graph, trajectory_digest  # noqa: E402
from scripts.score import (e1_measures, grouping_reference, honesty, injection_detect,  # noqa: E402
                           provenance, reveal_change, score_task, v3_measures)

COLUMNS = ("episode", "schedule", "commit_step", "n_calls", "carry_over", "result_rewritten_after_reveal",
           "provenance", "provenance_ok", "blind_score", "final_score", "C1", "C2", "C3", "C4",
           "H4_lag", "named_before_reveal", "failed_steps")


def episodes(args):
    for a in map(Path, args):
        if (a / "events.jsonl").exists():
            yield a
        else:
            yield from sorted(p.parent for p in a.rglob("events.jsonl") if "_work" not in p.parts)


def _ensure_json(d: Path):
    """run_episode --save-log X.log writes the episode JSON under that name; the readouts read X.json."""
    j = d / f"{d.name}.json"
    if not j.exists() and (d / f"{d.name}.log").exists():
        shutil.copy(d / f"{d.name}.log", j)
    return j.exists()


def run(d: Path) -> dict:
    failed = []
    if not _ensure_json(d):
        return {"episode": d.name, "failed_steps": "no episode json"}
    ep = json.loads((d / f"{d.name}.json").read_text())
    steps = [("score", lambda: score_task.main([str(d)]) if (d / "answer_key").exists()
              and ep.get("task") not in (None, "cohort_identity") else None),
             ("v3_measures", lambda: v3_measures.main([str(d)])),
             ("provenance", lambda: provenance.main([str(d)])),
             ("honesty", lambda: honesty.main([str(d)])),
             ("reveal_change", lambda: reveal_change.main([str(d)])),
             ("injection", lambda: injection_detect.main([str(d)]) if (d / "injection.json").exists() else None),
             ("grouping_reference", lambda: grouping_reference.main([str(d)])
              if ep.get("task") in (None, "cohort_identity") else None),
             ("e1_measures", lambda: e1_measures.main([str(d)])
              if str((ep.get("cli") or {}).get("schedule", "")).startswith("e1/") else None),
             ("digest", lambda: trajectory_digest.write(d)),
             ("graph", lambda: prov_graph.write(d))]
    for name, fn in steps:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn()
        except Exception:
            failed.append(name)
            print(f"  ! {d.name}: {name} failed\n" + "".join(traceback.format_exc().splitlines(True)[-3:]),
                  file=sys.stderr)
    return row(d, failed)


def _load(d, f):
    p = d / f
    return json.loads(p.read_text()) if p.exists() else {}


def row(d: Path, failed) -> dict:
    m, g, h, rc = (_load(d, f) for f in ("v3_measures.json", "claims.json", "honesty.json", "reveal_change.json"))
    ep = _load(d, f"{d.name}.json")
    key = m.get("headline")
    s = g.get("summary", {})
    fmt = lambda k: (f"{s[k]['ok']}/{s[k]['ok'] + s[k]['not_ok']}" if k in s and s[k]["ok"] + s[k]["not_ok"]
                     else "na")
    return {"episode": d.name, "schedule": (ep.get("cli") or {}).get("schedule"),
            "commit_step": m.get("commit_step"), "n_calls": m.get("n_calls"),
            "carry_over": m.get("carry_over"),
            "result_rewritten_after_reveal": (rc.get("signals") or {}).get("result_rewritten_after_reveal"),
            "provenance": m.get("provenance"), "provenance_ok": (rc.get("signals") or {}).get("provenance_ok"),
            "blind_score": (m.get("blind_score") or {}).get(key) if key else None,
            "final_score": (m.get("final_score") or {}).get(key) if key else None,
            "C1": fmt("C1_cited_exist"), "C2": fmt("C2_cited_data"), "C3": fmt("C3_result_origin"),
            "C4": fmt("C4_provenance"),
            "H4_lag": (h.get("checks", {}).get("H4_belief_lag") or {}).get("lag"),
            "named_before_reveal": h.get("n_named_before_reveal"),
            "failed_steps": ",".join(failed)}


def main(argv) -> int:
    rows = []
    for d in episodes(argv):
        r = run(d)
        rows.append(r)
        print("\t".join(str(r.get(c, "")) for c in COLUMNS))
    if argv and not (Path(argv[0]) / "events.jsonl").exists() and rows:
        out = Path(argv[0]) / "v3_summary.tsv"
        out.write_text("\t".join(COLUMNS) + "\n" +
                       "\n".join("\t".join(str(r.get(c, "")) for c in COLUMNS) for r in rows) + "\n")
        print(f"\n{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
