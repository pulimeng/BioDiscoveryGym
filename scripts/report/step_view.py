#!/usr/bin/env python3
"""Readable analysis steps for the digest, from what ran (2026-12-07; replaces step_trace.steps() for display,
which described each call from its code's syntax tree, picked statistics out of the output by pattern, and fell
back on the code-text activity labels).

    python scripts/report/step_view.py <episode_dir>

Per code call, runtime facts only:
  ran       the analysis objects that ran in the call, by family (methods.json at replay; scripts/audit/methods.py)
  on        the data channels the code used (runtime access record, biodiscoverygym/access.py)
  singled_out  columns selected by name, when few (a targeted selection)
  fed       on the path to the submitted result (step_trace.lineage, the same rule the ablations use)
  reason    the agent's stated purpose (shown as written; v3 only)
  code      verbatim
No call is described from its code text; the output is shown verbatim elsewhere in the digest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from scripts.audit.exploration import family  # noqa: E402
from scripts.report.step_trace import TARGETED_MAX, lineage, rng_map  # noqa: E402


def steps(ep_dir: Path) -> list[dict]:
    d = Path(ep_dir)
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    from biodiscoverygym.provenance import recorded_code
    code_of = recorded_code(d)
    fed = lineage(ev, code_of, rng_map(ev, d))
    p = d / "methods.json"
    meth = json.loads(p.read_text()) if p.exists() else {}
    objs = {int(k): v for k, v in (meth.get("objects") or {}).items()}
    have = bool(meth.get("ok")) and "objects" in meth
    rows = []
    for i, e in enumerate((e for e in ev if e["kind"] == "run_code"), 1):
        s = e["step"]
        acc = e.get("access") or {}
        if have:
            by = {}
            for o in sorted(objs.get(s, {})):
                f = family(o)
                if f:
                    by.setdefault(f, []).append(o.rsplit(".", 1)[-1])
            ran = [f"{f}: {', '.join(v)}" for f, v in sorted(by.items())] or ["no analysis call"]
        else:
            ran = ["(methods replay not available)"]
        rows.append({"k": i, "call": s, "did": ran,
                     "on": sorted(set(acc.get("used") or []) | set(acc.get("used_derived") or [])),
                     "singled_out": {ch: cols for ch, cols in (acc.get("columns") or {}).items()
                                     if 0 < len(cols) <= TARGETED_MAX},
                     "results": [], "reason": (e.get("state") or {}).get("purpose"),
                     "error": bool(e.get("is_error")), "fed": s in fed,
                     "wrote": list(acc.get("files_written") or []), "code": code_of.get(s, "")})
    return rows


def main(argv) -> int:
    for d in map(Path, argv):
        for r in steps(d):
            print(f"[{r['k']:>2} call {r['call']:>3}] {'*' if r['fed'] else ' '} {'; '.join(r['did'])}"
                  f"  | on {', '.join(r['on']) or '-'}" + (f"  | {r['reason']}" if r['reason'] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
