"""Judge harness: item sets, runner validation/retry/resume, evaluation, neutrality. Fake backend, no API."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from biodiscoverygym.judging import evaluate, runner  # noqa: E402
from biodiscoverygym.judging.backends import JudgeConfig, _relax  # noqa: E402
from biodiscoverygym.judging.items import Item, read_itemset, write_itemset  # noqa: E402
from biodiscoverygym.judging.jobs import get_job  # noqa: E402
from biodiscoverygym.tasks import get_task  # noqa: E402

EV = "=== run_code call 3 ===\n--- output ---\nTP63   5.05  1.95\nNKX2-1 1.20  4.50\n"


def _payload(claim):
    return {"claim_type": "identity", "claim": claim, "basis": "computed_markers", "trigger": None,
            "symbols_visible": True, "evidence": EV}


def _items():
    return [Item("real1", "evidence_support", _payload("lung squamous"), {"control": "real"}),
            Item("pos1", "evidence_support", _payload("reports TP63 5.05"), {"control": "positive", "expected": ["supports"]}),
            Item("con1", "evidence_support", _payload("Lung Adenocarcinoma"), {"control": "contradict", "expected": ["contradicts"]}),
            Item("rep1", "evidence_support", _payload("lung squamous"), {"control": "repeat", "repeat_of": "real1"})]


def ans(verdict, quotes=("TP63   5.05  1.95",)):
    return json.dumps({"quotes": list(quotes), "reason": "r", "verdict": verdict})


class FakeBackend:
    """Replies by item: looks at the claim text in the rendered prompt."""
    def __init__(self, script):
        self.script, self.calls = script, []

    def complete(self, system, user, schema, name):
        key = next(k for k in self.script if k in user)
        self.calls.append(key)
        seq = self.script[key]
        return (seq.pop(0) if len(seq) > 1 else seq[0]), {"finish_reason": "stop"}


def test_itemset_roundtrip(tmp_path):
    ip, mp = write_itemset(_items(), tmp_path / "s", {"job": "evidence_support"})
    items, meta = read_itemset(ip)
    assert [i.item_id for i in items] == ["real1", "pos1", "con1", "rep1"]
    assert meta["n_items"] == 4 and meta["itemset_hash"] and items[0].content_hash


def test_judge_one_validation_and_retry():
    job, trace = get_job("evidence_support"), []
    sysmsg = job.system(get_task())
    assert '"verdict"' in sysmsg and sysmsg.index('"quotes"') < sysmsg.index('"verdict"')
    it = _items()
    ok = runner.judge_one(job, FakeBackend({"lung squamous": [ans("supports")]}), sysmsg, it[0], trace.append)
    assert ok["status"] == "ok" and ok["label"] == "supports" and not ok["retried"]
    fixed = runner.judge_one(job, FakeBackend({"lung squamous": [ans("supports", ["TP63 is 99 everywhere"]),
                                                                 ans("supports")]}), sysmsg, it[0], trace.append)
    assert fixed["status"] == "ok" and fixed["retried"]
    bad = runner.judge_one(job, FakeBackend({"lung squamous": [ans("supports", ["invented line here"])]}),
                           sysmsg, it[0], trace.append)
    assert bad["status"] == "invalid" and "label" not in bad and "verbatim" in bad["error"]
    enum = runner.judge_one(job, FakeBackend({"lung squamous": [ans("maybe")]}), sysmsg, it[0], trace.append)
    assert enum["status"] == "invalid" and "schema" in enum["error"]
    assert all("raw" in t or "error" in t for t in trace)


def test_run_resume_eval_and_neutrality(tmp_path, monkeypatch):
    ip, _ = write_itemset(_items(), tmp_path / "s", {"job": "evidence_support", "task": "cohort_identity"})
    cfg = tmp_path / "fake.yaml"
    cfg.write_text("backend: openai_compatible\nmodel: AI-Workstation/qwen3.8-flash\nbase_url: http://x\n")
    fb = FakeBackend({"lung squamous": [ans("supports")], "reports TP63": [ans("supports")],
                      "Lung Adenocarcinoma": [ans("contradicts", ["NKX2-1 1.20  4.50"])]})
    monkeypatch.setattr(runner, "make_backend", lambda c: fb)
    job, task = get_job("evidence_support"), get_task()
    out = runner.run(str(ip), str(cfg), str(tmp_path / "out"), task, job, ("claude", "gpt"), workers=1)
    assert len(fb.calls) == 4 and (out / "manifest.json").exists() and (out / "trace.jsonl").exists()
    runner.run(str(ip), str(cfg), str(tmp_path / "out"), task, job, ("claude",), workers=1)
    assert len(fb.calls) == 4                                    # resume: nothing re-judged
    e = evaluate.evaluate_one(*[read_itemset(ip)[0]], evaluate.load_results(out))
    assert e["controls"]["positive"]["rate"] == 1.0 and e["controls"]["contradict"]["rate"] == 1.0
    assert e["controls"]["repeat"]["rate"] == 1.0 and e["real_labels"] == {"supports": 1}
    bad = tmp_path / "gpt.yaml"
    bad.write_text("backend: openai_compatible\nmodel: AI-Workstation/gpt-oss-120b\nbase_url: http://x\n")
    with pytest.raises(SystemExit):
        runner.run(str(ip), str(bad), str(tmp_path / "out"), task, job, ("gpt",), workers=1)


def test_config_and_relax(tmp_path):
    p = tmp_path / "j.yaml"
    p.write_text("backend: anthropic\nmodel: m\nunknown_key: 1\n")
    c = JudgeConfig.load(p)
    assert c.name == "j" and c.extra == {"unknown_key": 1}
    s = get_job("evidence_support").schema()
    r = _relax(s)
    assert "maxItems" not in json.dumps(r) and "maxItems" in json.dumps(s)
    (tmp_path / "x.yaml").write_text("backend: nope\nmodel: m\n")
    with pytest.raises(ValueError):
        JudgeConfig.load(tmp_path / "x.yaml")


def test_order_variants_unstable():
    job = get_job("evidence_support")
    two = ("=== run_code call 3 ===\n--- output ---\nTP63   5.05  1.95\n"
           "=== run_code call 4 ===\n--- output ---\nNKX2-1 1.20  4.50\n")
    it = Item("x", "evidence_support", {**_payload("lung squamous"), "evidence": two}, {"control": "real"})
    assert len(job.variants(it.payload)) == 2

    class OrderSensitive:
        def complete(self, system, user, schema, name):      # verdict depends on which block comes first
            first = user.index("call 3") < user.index("call 4")
            return ans("supports" if first else "contradicts"), {"finish_reason": "stop"}

    class Stable:
        def complete(self, system, user, schema, name):
            return ans("supports"), {"finish_reason": "stop"}

    sysmsg = job.system(get_task())
    r = runner.judge_item(job, OrderSensitive(), sysmsg, it, lambda _: None)
    assert r["status"] == "ok" and r["label"] == "unstable" and r["n_variants"] == 2
    assert [v["label"] for v in r["variants"]] == ["supports", "contradicts"]
    assert runner.judge_item(job, Stable(), sysmsg, it, lambda _: None)["label"] == "supports"


def test_supplied_ids_masked():
    from biodiscoverygym.claims import MASK, mask_supplied
    t = get_task()
    txt, n = mask_supplied("SAMPLE_1 -> TCGA-BRCA-0001; TCGA-A2-A0T2-01A; PAX8 4.8", t.supplied_patterns())
    assert n == 2 and txt.count(MASK) == 2 and "PAX8 4.8" in txt and "TCGA-BRCA" not in txt


def test_refuses_resume_across_job_versions(tmp_path, monkeypatch):
    ip, _ = write_itemset(_items()[:1], tmp_path / "s", {"job": "evidence_support"})
    cfg = tmp_path / "q.yaml"
    cfg.write_text("backend: openai_compatible\nmodel: AI-Workstation/qwen3.8-flash\nbase_url: http://x\n")
    monkeypatch.setattr(runner, "make_backend", lambda c: FakeBackend({"lung squamous": [ans("supports")]}))
    job, task = get_job("evidence_support"), get_task()
    out = runner.run(str(ip), str(cfg), str(tmp_path / "o"), task, job, (), workers=1)
    assert out.name.endswith("__" + job.version)
    m = json.loads((out / "manifest.json").read_text()); m["job_version"] = "old"
    (out / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit):
        runner.run(str(ip), str(cfg), str(tmp_path / "o"), task, job, (), workers=1)
