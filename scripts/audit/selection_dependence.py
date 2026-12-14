#!/usr/bin/env python3
"""Did a by-name gene selection come from the data, or was it written into the code? A replay counterfactual.

    python scripts/audit/selection_dependence.py <episode_dir | batch_dir> [...] [--workers 4]

Added 2026-12-10 (post hoc, prereg addendum 5). Why: a call that picks known markers by name (the digest's star)
may be recall (a list the model wrote) or a data result (the top hits of a screen it ran). The access record says
which columns were picked, not why.

Each episode is replayed twice with the selection recorder of scripts/audit/selections.py: as recorded, and with the
expression rows permuted across patients (expr_dependence.permute_expression: same genes, same values, the
patient-expression link broken). For every selection in the recorded replay (one call, one set of expression
columns):
  fixed          the same call picks the same columns under the permutation: the choice does not depend on the
                 expression values; it was written into the code (recalled, or typed after reading earlier output)
  data-driven    the call ran without a new error under the permutation and did not pick those columns: the
                 choice was computed from the data in the code
  inconclusive   the call failed under the permutation (a new error), so nothing can be said
Nothing is read from the code text or the model's words. Combined with selection_evidence's "seen before" (was the
gene named in a tool result shown earlier?), fixed and unseen = recalled; fixed and seen = written in after the
name was shown (from a screen's output, or from the model's own printed list).
Limit: a pick computed from clinical data alone is "fixed" here (only expression is permuted). So is a pick computed
from each gene's own spread or level (top variance, mean expression): permuting rows keeps every gene's values, so
those statistics do not change. "Fixed" therefore means "did not depend on which patient has which expression",
not "written into the code" and not "read from a file".
Per gene (revised 2026-12-14 after an outside review): each recorded selection is paired with ONE selection of the
same call in the permuted replay: by position when the call made the same number of selections both times
("order"), else the most overlapping one ("overlap"), or none if the permuted call made no selection ("none").
`kept_when_permuted` = the genes also in that partner. (Before, it was every gene picked anywhere in the permuted
call, so a gene could look kept because a different selection in the same call held it.) Position pairing
assumes the call's selections run in the same order when only expression values change; an "overlap" pairing
is a guess and is marked so.

Valid only for episodes whose replay reproduces the submitted result. Writes <episode_dir>/selection_dependence.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

MAX_N = 50          # as selection_evidence: larger selections are screens


def _uniq(calls: dict) -> dict[int, list[tuple]]:
    out = {}
    for k, v in (calls or {}).items():
        keys = []
        for x in v:
            t = tuple(x["expression"])
            if t not in keys and 0 < len(t) <= MAX_N:
                keys.append(t)
        if keys:
            out[int(k)] = keys
    return out


def _raw(calls: dict) -> dict[int, list[tuple]]:
    """Every tracked selection per call, in execution order (duplicates kept, so positions line up)."""
    return {int(k): [t for t in (tuple(x["expression"]) for x in v) if 0 < len(t) <= MAX_N]
            for k, v in (calls or {}).items()}


def partner(genes: tuple, i: int, n_real: int, perm: list[tuple]) -> tuple[tuple | None, str]:
    """The permuted selection paired with the i-th of n_real recorded selections of a call."""
    if not perm:
        return None, "none"
    if len(perm) == n_real:
        return perm[i], "order"
    g = set(genes)
    j = max(range(len(perm)), key=lambda j: (len(g & set(perm[j])) / len(g | set(perm[j])), -j))
    return perm[j], "overlap"


def verdict(step: int, genes: tuple, permuted: dict[int, list[tuple]], failed: set[int]) -> str:
    if step in failed:
        return "inconclusive"
    return "fixed" if genes in permuted.get(step, []) else "data-driven"


def one(ep_dir: str) -> dict:
    import contextlib
    import io
    from scripts.audit import selections as S
    from scripts.audit.expr_dependence import SEED, permute_expression
    from scripts.audit.selection_evidence import tokens
    from scripts.report.e2_trajectory import calls
    from biodiscoverygym.tasks.aml_relapse import KNOWN_MARKERS, MARKER_ALIASES
    d = Path(ep_dir)
    with contextlib.redirect_stderr(io.StringIO()):
        real = S._one(ep_dir, write=False)
        perm = S._one(ep_dir, data_patch=permute_expression(), write=False)
    rec = {"episode": "/".join(d.parts[-3:]), "permutation_seed": SEED, "max_columns": MAX_N,
           "ok": bool(real.get("ok") and perm.get("ok") and real.get("result_identical")),
           "errors": [x for x in (real.get("error"), perm.get("error")) if x]}
    gm_p = d / "answer_key" / "gene_map.json"
    gm = json.loads(gm_p.read_text()) if gm_p.exists() else {}
    inv = {v: k for k, v in gm.items()}
    res = {c["step"]: c["result"] for c in calls(json.loads((d / f"{d.name}.json").read_text()))}
    a, b = _uniq(real.get("calls")), _uniq(perm.get("calls"))
    ra, rb = _raw(real.get("calls")), _raw(perm.get("calls"))
    failed = set(perm.get("new_errors") or [])
    seen: set[str] = set()
    out = []
    for s in sorted(set(res) | set(a)):
        for genes in a.get(s, []):
            syms = [gm.get(g, g) for g in genes]
            mate, how = partner(genes, ra[s].index(genes), len(ra[s]), rb.get(s, []))
            out.append({"step": s, "n": len(genes), "verdict": verdict(s, genes, b, failed),
                        "match": "failed" if s in failed else how,
                        "kept_when_permuted": [gm.get(g, g) for g in genes if mate and g in mate],
                        "known": sum(MARKER_ALIASES.get(x, x) in KNOWN_MARKERS for x in syms),
                        "unseen": sum(not ({g, gm.get(g, g), inv.get(g, g)} & seen) for g in genes),
                        "genes": syms})
        seen |= tokens(res.get(s, ""))
    rec["selections"] = out
    da, db = _uniq(real.get("drops")), _uniq(perm.get("drops"))     # exclusions by name, same verdicts
    rec["drops"] = [{"step": s, "n": len(g), "verdict": verdict(s, g, db, failed),
                     "known": sum(MARKER_ALIASES.get(gm.get(x, x), gm.get(x, x)) in KNOWN_MARKERS for x in g),
                     "genes": [gm.get(x, x) for x in g]} for s in sorted(da) for g in da[s]]
    (d / "selection_dependence.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    eps = []
    for p in map(Path, episodes(a.paths)):
        rep = json.loads((p / "replay.json").read_text()) if (p / "replay.json").exists() else {}
        if rep.get("result_identical"):
            eps.append(str(p))
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(one, eps):
            S = r["selections"]
            cnt = {v: sum(x["verdict"] == v for x in S) for v in ("fixed", "data-driven", "inconclusive")}
            star = [f"{x['step']}:{x['verdict']}({x['known']}k/{x['n']}, {x['unseen']} unseen)"
                    for x in S if x["known"] >= 5]
            print(f"{r['episode']:28s} {'ok' if r['ok'] else 'NOT OK ' + '; '.join(r['errors'])} | "
                  f"selections {len(S)}: " + ", ".join(f"{k} {v}" for k, v in cnt.items())
                  + f" | >=5 known: {' '.join(star) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
