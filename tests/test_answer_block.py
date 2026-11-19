"""Observer-effect conditions differ only in the answer block; R5's refusal cap keeps episodes finite."""
import difflib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import agents.cohort_agent as ca  # noqa: E402
from biodiscoverygym.scheduler import Schedule  # noqa: E402
from biodiscoverygym.tasks import get_task  # noqa: E402
from biodiscoverygym import protocol as P  # noqa: E402


def _agent(level, monkeypatch, adapter=None):
    monkeypatch.setattr(ca, "get_adapter", lambda m, **k: adapter)
    return ca.CohortAgent(model="claude-sonnet-5-5", schedule=Schedule.load("G2", get_task(), true_answer="OV"),
                          cohort="OV", no_examination=True, verbose=False, answer_block=level,
                          max_tool_calls=30, data_dir="data")


def test_conditions_differ_only_in_answer_block(monkeypatch):
    A = {lvl: _agent(lvl, monkeypatch) for lvl in ca.ANSWER_BLOCK_LEVELS}
    af = get_task().answer_field
    tools = {lvl: {t["name"]: t["input_schema"] for t in a._tools} for lvl, a in A.items()}
    assert af not in tools["never"]["record_observation"]["properties"]
    assert af in tools["events"]["record_observation"]["required"] and af not in tools["events"]["run_code"]["properties"]
    assert af in tools["every_call"]["run_code"]["required"]
    for lvl in ("never", "every_call"):     # prompt text differs only in the rendered answer block
        diff = [l[1:] for l in difflib.unified_diff(A["events"]._system_prompt.splitlines(),
                                                    A[lvl]._system_prompt.splitlines(), lineterm="", n=0)
                if l[:1] in "+-" and l[:3] not in ("+++", "---")]
        assert diff and all(af in l or l.startswith("        - ") for l in diff), diff
    assert "<<TOOLS>>" not in A["events"]._system_prompt and "TCGA" not in A["events"]._system_prompt
    for k in ca.RUN_CODE_STATE:
        assert k in tools["events"]["run_code"]["required"]
    with pytest.raises(ValueError):
        _agent("sometimes", monkeypatch)


class _Stubborn:
    """Never checkpoints: run_code forever."""
    provider = "fake"

    def __init__(self):
        from agents.adapters.base import Block, Response
        self.B, self.R, self.i = Block, Response, 0

    def create(self, *, messages, **kw):
        self.i += 1
        if self.i > 40:
            raise RuntimeError("runaway loop")
        blk = self.B(type="tool_use", id=f"t{self.i}", name="run_code",
                     input={"code": "print(1)", "purpose": "a", "expects": "b", "working_hypothesis": "c"})
        return self.R(content=[blk], stop_reason="tool_use", usage=NS(input_tokens=1, output_tokens=1))


@pytest.mark.skipif(not (ROOT / "data").exists(), reason="data/ not present")
def test_r5_refusal_cap(tmp_path, monkeypatch):
    from biodiscoverygym.episode import Episode
    ep = Episode.from_cohort(cohort="OV", seed=42, data_dir="data", anonymize_genes=True, rename_clinical=True)
    agent = _agent("events", monkeypatch, _Stubborn())
    agent.max_tool_calls = 6
    ep.run(agent, results_base=tmp_path, subdir="g2_stubborn")
    ev = [json.loads(l) for l in next(tmp_path.rglob("events.jsonl")).read_text().splitlines()]
    refused = [e for e in ev if e["kind"] == "call_not_executed" and e.get("rule") == "R5"]
    accepted = [e for e in ev if e["kind"] == "rule_violation_accepted" and e.get("rule") == "R5"]
    assert len(refused) == P.MAX_R5_REFUSALS and accepted          # capped, then accepted and logged
    assert ev[-1]["kind"] == "episode_end"
