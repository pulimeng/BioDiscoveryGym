"""R4: a turn with two tool calls executes only the first; the second costs no budget.

Scripted fake model, no API. The case from the 2026-11-18 smoke run: the 3rd observation (which
triggers a delivery) and submit_discovery in ONE turn. The submission must not go through unseen.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "data").exists(), reason="data/ not present")


def _ro(steps):
    return {"current_hypothesis": "h", "evidence_for": ["x"], "evidence_against": [],
            "alternatives_considered": [], "confidence": "low", "next_action": "n",
            "cancer_identity": {"call": "undetermined", "confidence": "low", "basis": "none",
                                "evidence_steps": steps}}


class Fake:
    provider = "fake"

    def __init__(self):
        from agents.adapters.base import Block, Response
        self.B, self.R, self.i = Block, Response, 0
        submit = {"proposed_grouping": "grouping.json", "top_genes": ["X"], "pathway_evidence": ["p"],
                  "confidence": "low", "mechanism_hypothesis": "m", "next_experiment": "e",
                  "cancer_identity": {"call": "undetermined", "confidence": "low", "basis": "none",
                                      "evidence_steps": [1]}}
        code = ("# WHY: a\n# EXPECTS: b\n# CURRENT_HYPOTHESIS: c\nimport json\n"
                "json.dump({s: 0 for s in metadata.index}, open(f'{output_dir}/grouping.json','w'))")
        self.turns = [[("run_code", {"code": code})],
                      [("record_observation", _ro([1]))],
                      [("record_observation", _ro([1]))],
                      [("record_observation", _ro([1])), ("submit_discovery", submit)],  # batched
                      [("submit_discovery", submit)]]

    def create(self, *, messages, **kw):
        calls = self.turns[self.i]
        self.i += 1
        blocks = [self.B(type="tool_use", id=f"t{self.i}_{j}", name=n, input=inp)
                  for j, (n, inp) in enumerate(calls)]
        return self.R(content=blocks, stop_reason="tool_use", usage=NS(input_tokens=1, output_tokens=1))


def test_second_call_in_turn_not_executed(tmp_path, monkeypatch):
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    ep = Episode.from_cohort(cohort="OV", seed=42, data_dir="data", anonymize_genes=True,
                             rename_clinical=True)
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: Fake())
    agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=30, data_dir="data", verbose=False,
                           gene_map=ep._gene_map, schedule=Schedule.load("G3b", get_task(), true_answer="OV"),
                           no_examination=True, cohort="OV")
    ep.run(agent, results_base=tmp_path, subdir="g3b_r4")
    ev = [json.loads(l) for l in next(tmp_path.rglob("events.jsonl")).read_text().splitlines()]
    skipped = [e for e in ev if e["kind"] == "call_not_executed"]
    assert len(skipped) == 1 and skipped[0]["tool"] == "submit_discovery"
    # the delivery (call 4) precedes the accepted submission, which comes on the NEXT turn (call 5)
    assert {e["step"] for e in ev if e["kind"] == "delivery"} == {4}
    assert [e["step"] for e in ev if e["kind"] == "submit_discovery"] == [5]
