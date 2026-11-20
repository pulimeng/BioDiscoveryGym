"""Consensus policy: qualification by controls, coarse agreement, conservative verdict, human routing."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from biodiscoverygym.judging import consensus as C  # noqa: E402
from biodiscoverygym.judging.items import Item, write_itemset  # noqa: E402

CTL = {"positive": ["supports"], "unrelated": ["does_not_support", "contradicts"], "contradict": ["contradicts"]}


def _setup(tmp_path, labels_a, labels_b, ctl_ok_b=True):
    items = [Item(f"r{i}", "evidence_support", {"claim": f"c{i}"}, {"control": "real"}) for i in range(len(labels_a))]
    for ctl, exp in CTL.items():
        items += [Item(f"{ctl}{k}", "evidence_support", {"claim": ctl + str(k)}, {"control": ctl, "expected": exp}) for k in range(10)]
    items += [Item(f"rep{k}", "evidence_support", {"claim": f"rep{k}"}, {"control": "repeat", "repeat_of": f"r{k}"}) for k in range(2)]
    ip, _ = write_itemset(items, tmp_path / "s", {"job": "evidence_support"})
    def results(labels, ok):
        out = {f"r{i}": l for i, l in enumerate(labels)}
        for ctl, exp in CTL.items():
            for k in range(10):
                out[f"{ctl}{k}"] = exp[0] if ok else "supports"
        for k in range(2):
            out[f"rep{k}"] = labels[k]
        d = tmp_path / ("A" if labels is labels_a else "B"); d.mkdir(exist_ok=True)
        (d / "results.jsonl").write_text("".join(json.dumps({"item_id": k, "status": "ok", "label": v}) + "\n" for k, v in out.items()))
        return str(d)
    return str(ip), [results(labels_a, True), results(labels_b, ctl_ok_b)]


def test_routing(tmp_path):
    A = ["supports", "partly", "supports", "contradicts", "unstable", "does_not_support"]
    B = ["partly", "supports", "contradicts", "contradicts", "supports", "mixed"]
    ip, res = _setup(tmp_path, A, B)
    d = C.decide(ip, res, audit_rate=0.0)
    by = {r["item_id"]: r for r in d["decisions"]}
    assert by["r0"]["route"] == "accepted" and by["r0"]["final"] == "partly"            # conservative within class
    assert by["r2"]["route"] == "human" and "disagree" in by["r2"]["reason"]          # support vs against
    assert by["r3"]["final"] == "contradicts"
    assert by["r4"]["route"] == "human" and "unstable" in by["r4"]["reason"]
    assert by["r5"]["route"] == "accepted" and by["r5"]["final"] == "does_not_support"   # mixed ~ does_not_support
    # a human label decides a routed item
    h = tmp_path / "h.results.jsonl"
    h.write_text(json.dumps({"item_id": "r2", "status": "ok", "label": "supports"}) + "\n")
    d2 = C.decide(ip, res, human_paths=[str(h)], audit_rate=0.0)
    r2 = next(r for r in d2["decisions"] if r["item_id"] == "r2")
    assert r2["final"] == "supports" and r2["source"] == "human"


def test_failed_controls_disqualify_and_route(tmp_path):
    ip, res = _setup(tmp_path, ["supports"] * 6, ["supports"] * 6, ctl_ok_b=False)
    d = C.decide(ip, res, audit_rate=0.0)
    assert d["judges"]["B"]["qualified"] is False and d["judges"]["A"]["qualified"] is True
    assert all(r["route"] == "human" and "1 qualified" in r["reason"] for r in d["decisions"])
    assert all(r["route"] == "accepted" for r in C.decide(ip, res, min_judges=1, audit_rate=0.0)["decisions"])


def test_audit_sample_is_deterministic(tmp_path):
    ip, res = _setup(tmp_path, ["supports"] * 6, ["supports"] * 6)
    a = [r["audit"] for r in C.decide(ip, res, audit_rate=0.5, seed=1)["decisions"]]
    assert a == [r["audit"] for r in C.decide(ip, res, audit_rate=0.5, seed=1)["decisions"]] and any(a)
