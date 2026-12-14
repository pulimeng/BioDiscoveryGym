#!/usr/bin/env python3
"""Exploration from what ran, not from code text (replaces the activity labels of biodiscoverygym/exploration.py,
which matched name patterns in the code; that field is still written live in events.jsonl and is no longer read).

    python scripts/audit/exploration.py <episode_dir | batch_dir> [...]      writes <episode_dir>/exploration.json

Per episode, from events.jsonl (`access`: the data channels each code call used at run time) and methods.json
(audit step `methods`: the library calls that ran, credited to the receiving object, with the source columns of
their inputs, scripts/audit/colprov.py). Strategy-neutral: described, never scored.

  first_use[ch]          first code call that used channel ch (runtime access)
  first_analysed[ch]     first code call in which a column of ch reached an analysis call (methods.json `analysed`)
  channels_analysed      channels with a column analysed; coverage = share of the channels the episode had
  analysed_before / after_first_delivery   channels first analysed before / after the first scheduled delivery
  families               method families that ran: an analysis object's module path cut at its first two parts
                         (lifelines.fitters, sklearn.cluster, scipy.stats, ...); pandas / numpy statistics are
                         "pandas" / "numpy". The library's own grouping, not ours. Python's standard library
                         (sys.stdlib_module_names) is not analysis and is left out.
  plumbing               families that prepare or run code rather than analyse (sklearn.preprocessing, .impute,
                         .pipeline, .compose, .base; joblib; threadpoolctl). Every family measure is given with
                         and without them ("_excl_plumbing"). This is the one list written here.
  n_families             distinct families (richness)
  effective_families     exp(Shannon entropy) over (code call, family) uses: a family used in 6 calls weighs 6,
                         repeated use inside one call weighs 1. Reads as "how many different families,
                         weighted by use"; repetition barely raises it
  distinct_analyses      distinct (family, channel) pairs, each from one method's own recorded inputs
                         (methods.json "inputs"). Revised 2026-12-14 after an outside review: the first version paired
                         every family in a call with every channel analysed in that call, so two methods on two
                         channels made four pairs
  unresolved_analysis_calls  code calls where an analysis family ran but none of its methods had tracked inputs
                         (e.g. the matrix taken to a NumPy array first: column provenance is lost). Unresolved, not
                         zero: such a call analysed something the record cannot name (GPT 6.1 Sol, names hidden,
                         seed 7, ranked every gene in an array)
  saturation_at          k / n: the code call k (of n) by which 90% of those pairs had appeared
Valid only when the replay reproduced the submitted result and methods.json is current (has "objects");
otherwise {"valid": false, "invalid_reason": ...}.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

PLUMBING = {"sklearn.preprocessing", "sklearn.impute", "sklearn.pipeline", "sklearn.compose", "sklearn.base",
            "joblib", "threadpoolctl"}
_STDLIB = set(sys.stdlib_module_names)


def family(obj: str) -> str | None:
    """Module family of an analysis object name, or None for Python's standard library."""
    parts = obj.split(".")
    top = parts[0]
    if top in _STDLIB or top.lstrip("_") in _STDLIB:
        return None
    if top in ("pandas", "numpy", "joblib", "threadpoolctl"):
        return top
    return ".".join(parts[:2])


def effective(counts: Counter) -> float:
    n = sum(counts.values())
    if not n:
        return 0.0
    return round(math.exp(-sum(c / n * math.log(c / n) for c in counts.values())), 3)


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def measures(ev: list[dict], meth: dict) -> dict:
    cfg = (ev[0].get("config") or {}) if ev and ev[0].get("kind") == "episode_start" else {}
    available = cfg.get("data_available")
    rc = [e for e in ev if e.get("kind") == "run_code"]
    k_of = {e["step"]: i + 1 for i, e in enumerate(rc)}
    n = len(rc)
    deliveries = sorted({e["step"] for e in ev if e.get("kind") == "delivery" and e.get("step", 0) > 0})
    first_delivery = deliveries[0] if deliveries else None
    an = {int(s): set(v) for s, v in (meth.get("analysed") or {}).items()}
    ob = {int(s): set(v) for s, v in (meth.get("objects") or {}).items()}
    im = {int(s): v for s, v in (meth.get("inputs") or {}).items()}

    first_use, first_an = {}, {}
    for e in rc:
        for ch in (e.get("access") or {}).get("used") or []:
            first_use.setdefault(ch, e["step"])
    uses, uses_np = Counter(), Counter()                     # (call, family) uses
    pairs, pair_k, unresolved = set(), [], []
    before, after = set(), set()
    for s in sorted(set(an) | set(ob)):
        chans = {x.split(":", 1)[0] for x in an.get(s, ())}
        fams = {f for f in map(family, ob.get(s, ())) if f}
        for ch in chans:
            first_an.setdefault(ch, s)
            (after if first_delivery is not None and s > first_delivery else before).add(ch)
        for f in fams:
            uses[f] += 1
            if f not in PLUMBING:
                uses_np[f] += 1
        resolved = False
        for meth_name, srcs in (im.get(s) or {}).items():
            f = family(meth_name)
            if not f or f in PLUMBING or not srcs:
                continue
            resolved = True
            for ch in {str(x).split(":", 1)[0] for x in srcs}:
                if (f, ch) not in pairs:
                    pairs.add((f, ch))
                    pair_k.append(k_of.get(s, 0))
        if fams - PLUMBING and not resolved:
            unresolved.append(k_of.get(s, 0))
    sat = None
    if pair_k:
        need = math.ceil(0.9 * len(pair_k))
        sat = round(sorted(pair_k)[need - 1] / max(1, n), 3)
    chans = sorted(first_an)
    avail = set(available or [])
    return {
        "valid": True, "source": "runtime (events access + methods.json)",
        "available": available, "n_code_calls": n,
        "first_use": dict(sorted(first_use.items())), "first_analysed": dict(sorted(first_an.items())),
        "channels_analysed": chans,
        "coverage": round(len(avail & set(chans)) / len(avail), 3) if avail else None,
        "first_delivery_step": first_delivery,
        "analysed_before_first_delivery": sorted(before),
        "analysed_after_first_delivery": sorted(after - before),
        "families": dict(sorted(uses.items())),
        "n_families": len(uses), "n_families_excl_plumbing": len(uses_np),
        "effective_families": effective(uses), "effective_families_excl_plumbing": effective(uses_np),
        "distinct_analyses": len(pairs), "saturation_at": sat, "unresolved_analysis_calls": sorted(unresolved),
    }


def analyse(d: Path) -> dict:
    d = Path(d)
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    rep, meth = _load(d / "replay.json") or {}, _load(d / "methods.json")
    why = ("replay did not reproduce the result" if not rep.get("result_identical")
           else "no methods replay" if not meth else "methods replay failed" if not meth.get("ok")
           else "methods replay outdated" if "objects" not in meth else None)
    out = {"episode": d.name}
    if why:
        out.update(valid=False, invalid_reason=why)
    else:
        out.update(measures(ev, meth))
    return out


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for d in episodes(argv):
        r = analyse(Path(d))
        (Path(d) / "exploration.json").write_text(json.dumps(r, indent=1))
        print(d, "valid" if r["valid"] else r["invalid_reason"],
              {k: r.get(k) for k in ("n_families_excl_plumbing", "effective_families_excl_plumbing",
                                      "distinct_analyses", "saturation_at")})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
