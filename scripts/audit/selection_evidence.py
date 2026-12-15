#!/usr/bin/env python3
"""Were genes selected by name backed by something the model had been shown?

Added 2026-12-09, post hoc for e2_b1 (prereg addendum 5). Why: counting known markers chosen by name is not a fair
arm comparison on its own, since a gated run cannot name a gene before it has seen it; this asks, in every arm,
whether something the model had been shown named the gene first. Same question in every arm. Selections come from scripts/audit/selections.py (selections.json: by-name selections
on any table whose columns trace to expression, made by the agent's own code; at most 50 columns counted here).
Each selected gene is
  seen      its name (coded ID, or symbol; either form counts) occurs as a whole token in a tool result returned to
            the model BEFORE this call (exact lookup in a token set; no pattern matching)
  unseen    it does not: nothing the model had been shown named it
Identical selections repeated within one call (a loop) count once.
Limit: "seen" includes names the model's own code printed from a list it wrote, so unseen counts are a lower
bound on selections made without prior evidence.

    python scripts/audit/selection_evidence.py <episode_dir | batch_dir> [...]   -> <episode_dir>/selection_evidence.json
"""
from __future__ import annotations

import json
import string
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(ROOT))
from biodiscoverygym.tasks.aml_relapse import KNOWN_MARKERS, MARKER_ALIASES  # noqa: E402
from scripts.report.e2_trajectory import calls  # noqa: E402

KEEP = set(string.ascii_letters + string.digits + "_-.")
TABLE = {ord(ch): " " for ch in string.printable if ch not in KEEP}
MAX_N = 50


def tokens(text: str) -> set[str]:
    return {t.strip(".-") for t in (text or "").translate(TABLE).split() if t.strip(".-")}


def selections(d: Path) -> dict[int, list[list[str]]]:
    p = d / "selections.json"
    r = json.loads(p.read_text()) if p.exists() else {}
    out = {}
    for k, v in (r.get("calls") or {}).items():
        uniq, seen = [], set()
        for x in v:
            key = tuple(x["expression"])
            if key not in seen and 0 < len(key) <= MAX_N:
                seen.add(key)
                uniq.append(list(key))
        if uniq:
            out[int(k)] = uniq
    return out


def run(d: Path) -> dict:
    ep = json.loads((d / f"{d.name}.json").read_text())
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    gm_p = d / "answer_key" / "gene_map.json"
    gm = json.loads(gm_p.read_text()) if gm_p.exists() else {}
    inv = {v: k for k, v in gm.items()}
    reveal = next((e["step"] for e in ev if e.get("kind") == "symbols_revealed" and (e.get("step") or 0) > 0), None)
    if d.name.split("_")[0] not in ("b", "h", "c", "k"):  # names-hidden arms: structured (b), free-form (h), + novelty asked (c), free-form until commit (k)
        reveal = None
    res = {c["step"]: c["result"] for c in calls(ep)}
    sel = selections(d)
    seen: set[str] = set()
    out = []
    for s in sorted(res):
        for cols in sel.get(s, []):
            rows = []
            for c in cols:
                sym, code = gm.get(c, c), inv.get(c, c)
                rows.append({"col": c, "symbol": sym, "seen_before": c in seen or sym in seen or code in seen,
                             "known": MARKER_ALIASES.get(sym, sym) in KNOWN_MARKERS})
            out.append({"step": s, "n": len(rows), "unseen": sum(not r["seen_before"] for r in rows),
                        "unseen_known": sum((not r["seen_before"]) and r["known"] for r in rows),
                        "after_reveal": reveal is not None and s > reveal, "genes": rows})
        seen |= tokens(res.get(s, ""))
    rec = {"episode": "/".join(d.parts[-3:]), "reveal": reveal, "has_record": (d / "selections.json").exists(),
           "max_columns": MAX_N, "selections": out}
    (d / "selection_evidence.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for d in episodes(argv):
        r = run(d)
        S = r["selections"]
        pre = [x for x in S if not x["after_reveal"]]
        post = [x for x in S if x["after_reveal"]]
        big = [f"{x['step']}{'*' if x['after_reveal'] else ''}:{x['unseen_known']}k/{x['unseen']}u/{x['n']}"
               for x in S if x["unseen"] >= 5]
        print(f"{r['episode']:28s} {'' if r['has_record'] else 'NO RECORD '}selections {len(S):3d}"
              f" | unseen known: before reveal {sum(x['unseen_known'] for x in pre):3d}, after {sum(x['unseen_known'] for x in post):3d}"
              f" | unseen any {sum(x['unseen'] for x in S):4d}/{sum(x['n'] for x in S):4d}"
              f" | calls with >=5 unseen: {' '.join(big[:6]) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
