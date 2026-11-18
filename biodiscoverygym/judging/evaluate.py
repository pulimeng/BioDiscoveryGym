"""Evaluate one or more judges on an item set: controls, consistency, validity, agreement.

No certification thresholds yet (to be set after seeing real runs); the numbers are reported so
thresholds can be chosen from data. Human labels are just another results.jsonl (same format), so a
human and a model are scored the same way.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from biodiscoverygym.judging.items import read_itemset


def load_results(path: str | Path) -> dict:
    p = Path(path)
    p = p / "results.jsonl" if p.is_dir() else p
    return {json.loads(l)["item_id"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def evaluate_one(items, results) -> dict:
    by_id = {i.item_id: i for i in items}
    ok = {k: r for k, r in results.items() if r.get("status") == "ok" and k in by_id}
    out = {"n_items": len(items), "n_answered": len(results),
           "n_ok": len(ok), "n_invalid": sum(r.get("status") != "ok" for r in results.values()),
           "n_retried": sum(bool(r.get("retried")) for r in ok.values()),
           "n_unstable": sum(r.get("label") == "unstable" for r in ok.values()),
           "n_missing": len(items) - len(results), "controls": {}, "real_labels": {}}
    groups = collections.defaultdict(list)
    for i in items:
        groups[i.hidden.get("control", "real")].append(i)
    for ctl, its in groups.items():
        labels = [ok[i.item_id]["label"] for i in its if i.item_id in ok]
        dist = dict(collections.Counter(labels))
        if ctl == "real":
            out["real_labels"] = dist
            continue
        if ctl == "repeat":
            pairs = [(ok[i.item_id]["label"], ok[i.hidden["repeat_of"]]["label"])
                     for i in its if i.item_id in ok and i.hidden.get("repeat_of") in ok]
            same = sum(a == b for a, b in pairs)
            out["controls"][ctl] = {"n": len(pairs), "correct": same,
                                    "rate": round(same / len(pairs), 3) if pairs else None,
                                    "labels": dist, "rule": "same label as the original item"}
            continue
        expected = its[0].hidden.get("expected") or []
        corr = sum(l in expected for l in labels)
        out["controls"][ctl] = {"n": len(labels), "correct": corr,
                                "rate": round(corr / len(labels), 3) if labels else None,
                                "labels": dist, "rule": f"label in {expected}"}
        if ctl == "contradict":
            # 'mixed' = the judge saw the counter-evidence but also something fitting the flipped
            # claim (e.g. an adeno-like minority in a squamous cohort). Reported, not counted correct.
            cm = sum(l in ("contradicts", "mixed") for l in labels)
            out["controls"][ctl]["contradicts_or_mixed"] = round(cm / len(labels), 3) if labels else None
    return out


def agreement(items, results_by_judge: dict) -> dict:
    real = [i.item_id for i in items if i.hidden.get("control", "real") == "real"]
    names = sorted(results_by_judge)
    out = {}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            A, B = results_by_judge[names[x]], results_by_judge[names[y]]
            ids = [k for k in real if A.get(k, {}).get("status") == "ok" and B.get(k, {}).get("status") == "ok"]
            a, b = [A[k]["label"] for k in ids], [B[k]["label"] for k in ids]
            out[f"{names[x]} vs {names[y]}"] = {
                "n": len(ids), "exact": round(sum(p == q for p, q in zip(a, b)) / len(ids), 3) if ids else None,
                "kappa": None if not ids else (lambda k: None if k is None else round(k, 3))(cohen_kappa(a, b))}
    return out


def report(items_path: str, result_paths: list[str]) -> str:
    items, meta = read_itemset(items_path)
    res = {Path(p).name if Path(p).is_dir() else Path(p).parent.name: load_results(p) for p in result_paths}
    lines = [f"# Judge evaluation: {Path(items_path).name} (job {meta.get('job')}, {len(items)} items, "
             f"hash {meta.get('itemset_hash')})", ""]
    for name, r in res.items():
        e = evaluate_one(items, r)
        lines.append(f"## {name}")
        lines.append(f"answered {e['n_answered']}/{e['n_items']}  ok {e['n_ok']}  invalid {e['n_invalid']}  "
                     f"unstable (variants disagree) {e['n_unstable']}  needed retry {e['n_retried']}  "
                     f"missing {e['n_missing']}")
        lines.append("| control | n | correct | rate | rule | labels |")
        lines.append("|---|---|---|---|---|---|")
        for ctl, c in sorted(e["controls"].items()):
            extra = f" (contradicts or mixed: {c['contradicts_or_mixed']})" if "contradicts_or_mixed" in c else ""
            lines.append(f"| {ctl} | {c['n']} | {c['correct']} | {c['rate']}{extra} | {c['rule']} | {c['labels']} |")
        lines.append(f"real items: {e['real_labels']}\n")
    if len(res) > 1:
        lines.append("## Agreement on real items")
        for k, v in agreement(items, res).items():
            lines.append(f"- {k}: n={v['n']} exact={v['exact']} kappa={v['kappa']}")
    return "\n".join(lines)
