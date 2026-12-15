"""Free-form with a commit (2026-12-15): a schedule delivery `at: commit` gives free-form the commit tool and nothing
else of the structured protocol. Scripted fake model through the real agent loop, staged AML data, no API.

Checks: tools and prompt (free-form prompt + the COMMIT paragraph only; nothing on what the commit triggers); R6
(submit before the commit is not executed); the reveal fires on the commit; R7 (second commit rejected); R8
(provenance); no checkpoints, structure rules or offline protocol check; free-form without such a delivery unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "data/target/processed/aml/expression.parquet").exists(), reason="no AML")

from tests.test_v3_commit import Scripted  # noqa: E402


def _setup(schedule):
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    task = get_task("aml_relapse")
    sched = Schedule.load(schedule, task, true_answer=None)
    ep = Episode.from_task(task, cohort="AML", seed=4, data_dir="data", disclosed=task.disclosed(sched))
    return task, sched, ep


def _agent(ca, ep, sched):
    return ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=30, data_dir="data", verbose=False,
                          gene_map=ep._gene_map, schedule=sched, cohort="AML", task="aml_relapse",
                          staged=ep.staged, protocol="free")


def test_free_commit_prompt_is_free_plus_commit_paragraph(monkeypatch):
    import agents.cohort_agent as ca
    from biodiscoverygym.commit import PROMPT_V3
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: Scripted([]))
    task, s_commit, ep = _setup("v3/AML_G2_free_commit")
    _, s_call9, ep9 = _setup("v3/AML_G2_free")
    a, b = _agent(ca, ep, s_commit), _agent(ca, ep9, s_call9)
    assert [t["name"] for t in b._tools] == ["run_code", "submit_discovery"]          # unchanged without the delivery
    assert [t["name"] for t in a._tools] == ["run_code", "submit_discovery", "commit_findings"]
    assert "provenance" in a._submit_schema["required"]
    para = PROMPT_V3.replace("{commit_description}", task.commit_description)
    # the commit prompt is the free-form prompt with exactly the COMMIT paragraph and the tool named in BUDGET
    back = a._system_prompt.replace("\n" + para, "", 1).replace("(run_code + commit_findings + submit_discovery)",
                                                                "(run_code + submit_discovery)", 1)
    tools_a, tools_b = a._system_prompt.split("TOOLS\n")[0], b._system_prompt.split("TOOLS\n")[0]
    assert back.split("TOOLS\n")[0] == tools_b and para in tools_a
    sp = a._system_prompt.lower()
    assert "checkpoint" not in sp and "record_observation" not in sp
    assert "reveal" not in para.lower() and "gene name" not in para.lower()      # never says what the commit triggers


def test_free_commit_episode(tmp_path, monkeypatch):
    import agents.cohort_agent as ca
    from biodiscoverygym.protocol import check_events
    task, sched, ep = _setup("v3/AML_G2_free_commit")
    score = lambda col, sign: ("import json\n"
                               f"json.dump({{p: {sign}float(v) for p, v in expression[expression.columns[{col}]].items()}}, "
                               "open(output_dir / 'risk_scores.json', 'w'))\nprint('ok')")
    fn = lambda g, sign="": f"def score(expression, clinical):\n    return {sign}expression[{g!r}]\n"
    sub = {"risk_scores": "risk_scores.json", "features": ["GENE_00002"], "rule": "r", "mechanism_hypothesis": "m",
           "confidence": "low", "next_experiment": "e", "score_function": fn("GENE_00002", "-")}
    commit = {"risk_scores": "risk_scores.json", "features": ["GENE_00000"], "score_function": fn("GENE_00000"),
              "evidence_steps": [1], "confidence": "low"}
    script = [
        ("run_code", {"code": score(0, "")}),                                               # 1
        ("submit_discovery", dict(sub, provenance="blind", provenance_steps=[1])),          # R6: not executed
        ("commit_findings", commit),                                                        # 2 commit -> names
        ("commit_findings", commit),                                                        # 3 rejected (R7)
        ("run_code", {"code": score(2, "-")}),                                              # 4
        ("submit_discovery", dict(sub, provenance="new_after_reveal", provenance_steps=[1])),  # 5 rejected (R8)
        ("submit_discovery", dict(sub, provenance="new_after_reveal", provenance_steps=[4])),  # 6 accepted
    ]
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: Scripted(script))
    agent = _agent(ca, ep, sched)
    res = ep.run(agent, results_base=tmp_path, subdir="k_aml_s4")
    out = Path(res.output_dir)
    ev = [json.loads(l) for l in (out / "events.jsonl").read_text().splitlines()]
    kinds = lambda k: [e["step"] for e in ev if e["kind"] == k]
    cfg = ev[0]["config"]
    assert cfg["protocol"].startswith("free") and cfg["protocol"].endswith("+ commit")
    assert [e.get("rule") for e in ev if e["kind"] == "call_not_executed"] == ["R6"]
    assert kinds("commit") == [2] and kinds("symbols_revealed") == [2]
    assert kinds("tool_rejected") == [3, 5]
    assert kinds("submit_discovery") == [6]
    sub_ev = next(e for e in ev if e["kind"] == "submit_discovery")
    assert sub_ev["provenance"] == "new_after_reveal" and sub_ev["provenance_steps"] == [4]
    assert res.run_log["commit_step"] == 2 and res.run_log["commit_sha256"]
    assert (Path(getattr(agent, "harness_dir", None) or out) / "commit_locked.json").exists() or \
        (out / "commit_locked.json").exists()
    assert check_events(ev)["status"] == "not_applicable"                   # no structure rules in free-form
    # the commit's tool result carries the codebook; nothing before it named the real genes
    assert next(e for e in ev if e["kind"] == "symbols_revealed")["vis"]["symbols_visible"]
