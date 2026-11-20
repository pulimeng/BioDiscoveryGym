"""Two judges, then a human: the consensus policy (docs/V2_DESIGN_GOALS.md 3.3).

1. A judge's votes count only if it passed the blind controls on THIS item set (thresholds below;
   provisional, reported with every result).
2. Each judge saw every item in every presentation (e.g. both evidence orders); a verdict that changes
   with the presentation is "unstable" and is never used.
3. Verdicts are compared on three coarse classes: support (supports, partly), no_support (mixed,
   does_not_support), against (contradicts). Qualified judges agreeing on the class, all stable, means
   ACCEPTED; the final verdict is the most conservative of their fine labels.
4. Anything else goes to a HUMAN: an unstable or invalid verdict, disagreement on the class, or fewer
   qualified judges than required. A deterministic sample of accepted items (default 10%) also goes
   to a human, as an audit of the machine consensus (two models can share a bias).
5. Human labels use the same results format as a judge. They decide routed items and are compared
   with the consensus on audit items. Every final verdict records its source.

Deterministic: same inputs, same output.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from biodiscoverygym.judging.evaluate import evaluate_one, load_results
from biodiscoverygym.judging.items import read_itemset

COARSE = {"supports": "support", "partly": "support", "mixed": "no_support",
          "does_not_support": "no_support", "contradicts": "against"}
# Most conservative first (least support for the claim).
CONSERVATIVE = ("contradicts", "does_not_support", "mixed", "partly", "supports")
# Provisional control thresholds (rate correct). Set from data later; always reported.
THRESHOLDS = {"positive": 0.90, "unrelated": 0.85, "contradict": 0.75, "repeat": 0.85}


def qualify(items, results, thresholds=THRESHOLDS) -> dict:
    ev = evaluate_one(items, results)
    checks = {}
    for ctl, thr in thresholds.items():
        c = ev["controls"].get(ctl)
        rate = None if c is None else (c.get("contradicts_or_mixed") if ctl == "contradict" else c.get("rate"))
        checks[ctl] = {"rate": rate, "threshold": thr, "ok": rate is not None and rate >= thr}
    return {"qualified": all(v["ok"] for v in checks.values()), "checks": checks,
            "n_unstable": ev["n_unstable"], "n_invalid": ev["n_invalid"]}


def _audit(item_id: str, rate: float, seed: int) -> bool:
    h = int(hashlib.sha1(f"{seed}|{item_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def decide(items_path: str, judge_paths: list[str], *, human_paths: list[str] = (),
           min_judges: int = 2, audit_rate: float = 0.10, seed: int = 0,
           thresholds: dict = THRESHOLDS) -> dict:
    items, meta = read_itemset(items_path)
    judges = {Path(p).name if Path(p).is_dir() else Path(p).parent.name: load_results(p) for p in judge_paths}
    quals = {n: qualify(items, r, thresholds) for n, r in judges.items()}
    use = [n for n in judges if quals[n]["qualified"]]
    human = {}
    for p in human_paths:
        for k, r in load_results(p).items():
            if r.get("status") == "ok":
                human[k] = r
    out, counts = [], {}
    for it in items:
        if it.hidden.get("control", "real") != "real":
            continue
        votes = {n: judges[n].get(it.item_id, {}) for n in use}
        labels = {n: (v.get("label") if v.get("status") == "ok" else "invalid") for n, v in votes.items()}
        rec = {"item_id": it.item_id, "judges": labels, "judges_used": use}
        bad = [n for n, l in labels.items() if l in ("unstable", "invalid", None)]
        classes = {COARSE.get(l) for l in labels.values() if l in COARSE}
        if len(use) < min_judges:
            route, reason = "human", f"{len(use)} qualified judge(s), {min_judges} required"
        elif bad:
            route, reason = "human", f"unstable or invalid: {', '.join(sorted(bad))}"
        elif len(classes) != 1:
            route, reason = "human", "judges disagree (" + ", ".join(f"{n}={l}" for n, l in sorted(labels.items())) + ")"
        else:
            route, reason = "accepted", "qualified judges agree"
        consensus = (next(c for c in CONSERVATIVE if c in labels.values()) if route == "accepted" else None)
        audit = route == "accepted" and _audit(it.item_id, audit_rate, seed)
        h = human.get(it.item_id)
        if route == "human":
            final, source = (h["label"], "human") if h else (None, "human_pending")
        else:
            final, source = consensus, "consensus"
        rec.update(route=route, reason=reason, consensus=consensus, audit=audit, final=final, source=source,
                   human=h["label"] if h else None)
        if audit and h:
            rec["audit_agrees"] = COARSE.get(h["label"]) == COARSE.get(consensus)
        out.append(rec)
        counts[source] = counts.get(source, 0) + 1
    audits = [r for r in out if r["audit"]]
    done = [r for r in audits if "audit_agrees" in r]
    return {
        "items": items_path, "itemset_hash": meta.get("itemset_hash"), "judges": quals,
        "policy": {"min_judges": min_judges, "audit_rate": audit_rate, "seed": seed,
                   "thresholds": thresholds, "coarse": COARSE},
        "n_real": len(out), "by_source": counts,
        "n_to_human": sum(r["route"] == "human" for r in out) + len(audits),
        "audit": {"n": len(audits), "labelled": len(done),
                  "agree_rate": round(sum(r["audit_agrees"] for r in done) / len(done), 3) if done else None},
        "decisions": out,
    }


def human_queue(decision: dict) -> list[str]:
    """Item ids a human must label: routed items plus the audit sample, in a fixed order."""
    ids = [r["item_id"] for r in decision["decisions"] if r["route"] == "human" or r["audit"]]
    return sorted(ids, key=lambda k: hashlib.sha1(k.encode()).hexdigest())


def write(decision: dict, out_stem: str) -> tuple[Path, Path]:
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    jp, sp = Path(f"{stem}.consensus.jsonl"), Path(f"{stem}.consensus_summary.json")
    jp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in decision["decisions"]))
    sp.write_text(json.dumps({k: v for k, v in decision.items() if k != "decisions"}, indent=1, sort_keys=True) + "\n")
    return jp, sp
