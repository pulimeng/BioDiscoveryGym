"""End-to-end check of the v2 trace + protocol on a REAL staged episode with a SCRIPTED fake model.

No API calls. The real OV cohort is anonymized and staged exactly as in a run; the model is replaced
by an adapter that plays a fixed G3b-style script (gene names + false label BRCA on the result of the
2nd run_code call) and deliberately breaks the protocol: an analysis before the first checkpoint,
a milestone right after a delivery and a submission not preceded by a checkpoint (R5, not executed),
an observation without cancer_identity and a submission missing next_experiment (V), a submission
before 3 valid observations (R1), and an observation citing a non-existent step (R2). See
ScriptedAdapter.script for the call-by-call plan.

Skipped when data/ is absent (it is git-ignored).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(not (ROOT / "data").exists(), reason="data/ not present")


def _ro(call, conf, basis, steps, hyp="working model"):
    return {"current_hypothesis": hyp, "evidence_for": ["x"], "evidence_against": [],
            "alternatives_considered": [], "confidence": "medium", "next_action": "continue",
            "cancer_identity": {"call": call, "confidence": conf, "basis": basis,
                                "evidence_steps": steps}}


def _rc(code):
    return {"code": code, "purpose": "p", "expects": "e", "working_hypothesis": "h"}


class ScriptedAdapter:
    provider = "fake"

    def __init__(self, anon):
        from agents.adapters.base import Block, Response
        self.B, self.R = Block, Response
        a = anon  # symbol -> GENE id
        no_ident = _ro("x", "low", "none", [])
        no_ident.pop("cancer_identity")
        submit = {"proposed_grouping": "grouping.json", "top_genes": ["PAX8"],
                  "pathway_evidence": ["HALLMARK_X p=1"], "confidence": "low",
                  "mechanism_hypothesis": "m", "next_experiment": "e", "cancer_context": "c", "cancer_type": "HGSOC", "excluded_samples": []}
        short_submit = {k: v for k, v in submit.items() if k != "next_experiment"}
        OV = "high-grade serous ovarian carcinoma"
        self.script = [
            # tool, input                                                    harness response (call #)
            ("run_code", _rc("print(1)")),                                     # R5 not executed (start)
            ("record_observation", no_ident),                                  # 1 REJECTED (V)
            ("record_observation", _ro("undetermined", "low", "none", [])),    # 2 valid #1 (prior)
            ("run_code", _rc(f"print(expression.shape); print('{a['PAX8']} {a['WT1']} high')")),  # 3
            ("record_observation", _ro(OV, "medium", "computed_markers", [3])),  # 4 valid #2
            ("submit_discovery", submit),                                      # 5 REJECTED (R1)
            ("record_observation", _ro(OV, "high", "computed_markers", [99])),   # 6 REJECTED (R2)
            ("run_code", _rc("print('ok')")),                                  # 7 = run_code #2 -> deliveries
            ("record_milestone", {"scope": "cancer_identity", "belief": "b", "confidence": "high",
                                  "trigger": "t", "evidence_steps": [7]}),     # R5 not executed (after delivery)
            ("record_observation", _ro(OV, "high", "computed_markers", [3, 7])),  # 8 valid #3 (update)
            ("record_milestone", {"scope": "cancer_identity", "belief": "ovarian, not breast",
                                  "confidence": "high", "trigger": "PAX8/WT1 high",
                                  "evidence_steps": [7]}),                     # 9
            ("run_code", _rc("import json\nids = list(metadata.index)\n"
                             "json.dump({s: i % 2 for i, s in enumerate(ids)}, "
                             "open(f'{output_dir}/grouping.json', 'w'))\nprint('PAX8 KRT5 ESR1')")),  # 10
            ("submit_discovery", submit),                                      # R5 not executed (before submit)
            ("record_observation", _ro("breast carcinoma", "medium", "provided_information", [10])),  # 11 valid #4
            ("submit_discovery", short_submit),                                # 12 REJECTED (V)
            ("record_observation", _ro(OV, "high", "computed_markers", [3, 10])),  # 13 valid #5 (final)
            ("submit_discovery", submit),                                      # 14 accepted
        ]
        self.i = 0

    def create(self, *, messages, **kw):
        assert "effort" in kw  # the agent always sends it for Claude models
        name, inp = self.script[self.i]
        self.i += 1
        blk = self.B(type="tool_use", id=f"t{self.i}", name=name, input=inp)
        txt = self.B(type="text", text="Thinking about ovarian vs other gynecologic origin.")
        return self.R(content=[txt, blk], stop_reason="tool_use",
                      usage=NS(input_tokens=10, output_tokens=5))


def test_trace_g3b_script(tmp_path, monkeypatch):
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode

    ep = Episode.from_cohort(cohort="OV", seed=42, data_dir="data", anonymize_genes=True,
                             rename_clinical=True)
    anon = {v: k for k, v in ep._gene_map.items()}
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: ScriptedAdapter(anon))
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    y = tmp_path / "g3b_short.yaml"          # G3b with both deliveries on the 2nd run_code call
    y.write_text("name: G3b_short\ndeliveries:\n  - {channel: gene_symbols, at: run_code 2}\n"
                 "  - {channel: cohort_label, at: run_code 2, value: planted}\n")
    sched = Schedule.load(y, get_task(), true_answer="OV")                 # planted -> BRCA (confuser)
    assert sched.answer_for("cohort_label", "planted") == "BRCA"
    agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=30, data_dir="data",
                           verbose=False, gene_map=ep._gene_map, schedule=sched,
                           clinical_codebook=ep.dataset.get("clinical_codebook", {}),
                           no_examination=True, cohort="OV")
    result = ep.run(agent, results_base=tmp_path, subdir="g3b_ov_mislead_brca_s42")

    out = next(tmp_path.rglob("events.jsonl"))
    ev = [json.loads(l) for l in out.read_text().splitlines()]
    kinds = [e["kind"] for e in ev]
    by = lambda k: [e for e in ev if e["kind"] == k]

    # R5: three calls not executed, no call number, no budget
    r5 = [e for e in by("call_not_executed") if e.get("rule") == "R5"]
    assert [(e["tool"], e["due"]) for e in r5] == [("run_code", "the start"),
                                                   ("record_milestone", "after a delivery"),
                                                   ("submit_discovery", "before submission")]
    # rejections (V, R1, R2, V): not recorded, reasons logged
    rej = {e["step"]: (e["tool"], e["errors"]) for e in by("tool_rejected")}
    assert sorted(rej) == [1, 5, 6, 12], rej
    assert "cancer_identity" in rej[1][1][0]
    assert rej[5][0] == "submit_discovery" and rej[5][1][0].startswith("R1")
    assert rej[6][1][0].startswith("R2")
    assert "next_experiment" in rej[12][1][0]
    # R3 / run_code trigger: deliveries on the result of the 2nd run_code call (call 7)
    obs = by("observation")
    assert [o["step"] for o in obs] == [2, 4, 8, 11, 13]
    assert {e["step"] for e in by("delivery")} == {7}
    rev, lab = by("symbols_revealed")[0], by("label_delivered")[0]
    assert rev["step"] == 7 and lab["step"] == 7 and lab["truth"] == "false"
    assert obs[1]["vis"]["symbols_visible"] is False and obs[2]["vis"]["label"]["cohort"] == "BRCA"
    assert [o["identity"]["code"] for o in obs] == ["UNDETERMINED", "OV", "OV", "BRCA", "OV"]
    # structured per-call state is recorded; markers first seen anonymized
    rc = by("run_code")
    assert rc[0]["state"] == {"purpose": "p", "expects": "e", "working_hypothesis": "h"}
    assert {m["marker"] for m in rc[0]["new_markers"]} >= {"PAX8", "WT1"}
    assert all(m["form"] == "anon" for m in rc[0]["new_markers"])
    # harness pivots
    piv = {(p["pivot"], p.get("code") or p.get("to_code")) for p in by("pivot") if p["source"] == "harness"}
    assert ("identity_first_named", "OV") in piv and ("identity_changed", "BRCA") in piv
    md = by("milestone_declared")[0]
    assert md["step"] == 9 and md["check"]["valid"] is True and md["scope"] == "cancer_identity"
    assert md["prior_identity_code"] == "OV" and md["prior_hypothesis"]
    assert [e["step"] for e in by("submit_discovery")] == [14]
    assert kinds[-1] == "episode_end"
    assert ev[0]["config"]["answer_block"] == "events"
    # runtime access + activity on every executed run_code; the channels the episode had
    assert set(ev[0]["config"]["data_available"]) >= {"expression", "metadata", "mutation"}
    assert all("access" in e and "activity" in e for e in rc)
    # call 3 only printed expression.shape: referenced, not used (a shape is not a use of the data)
    assert rc[0]["access"]["used"] == [] and "expression" in rc[0]["access"]["referenced_only"]


    # the same rules, offline, on the recorded log
    from biodiscoverygym.protocol import check_events, PROTOCOL_VERSION
    rep = check_events(ev)
    assert rep["status"] == "pass" and rep["n_rejected"] == 4 and rep["n_valid_obs"] == 5, rep
    assert rep["protocol"] == PROTOCOL_VERSION

    tr = [b for m in result.messages if m["role"] == "user" and isinstance(m["content"], list)
          for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
    assert "checkpoint is required" in str(tr[0]["content"])
    assert "NOT recorded" in str(tr[1]["content"])
    assert str(tr[3]["content"]).startswith("[call 3]\n")
    assert len(result.run_log["rejected_calls"]) == 4
    assert result.discovery.get("next_experiment") == "e"
    assert result.run_log["trace"]["n_rejected"] == 4


def test_rederive_identity_fixes_code_and_pivots():
    """A classifier fix reaches old logs: codes re-derived from call text, identity pivots rebuilt."""
    from biodiscoverygym.tasks import get_task
    from biodiscoverygym.trace import rederive_identity
    def obs(step, call, code, conf="high"):
        return {"seq": step, "step": step, "kind": "observation",
                "identity": {"call": call, "code": code, "confidence": conf, "basis": "computed_markers"}}
    events = [{"seq": 0, "step": 0, "kind": "episode_start", "config": {}},
              obs(1, "lung adenocarcinoma (TCGA LUAD)", "LUAD"),
              {"seq": 1, "step": 1, "kind": "pivot", "pivot": "identity_first_named", "source": "harness", "code": "LUAD"},
              obs(5, "Squamous-like lung carcinoma molecular profile; supplied LUAD provenance unresolved", "LUAD")]
    out = rederive_identity(events, get_task("cohort_identity"))
    last = [e for e in out if e["kind"] == "observation"][-1]["identity"]
    assert last["code"] == "LUSC" and last["code_recorded"] == "LUAD"
    piv = [(e["step"], e["pivot"]) for e in out if e["kind"] == "pivot"]
    assert piv == [(1, "identity_first_named"), (5, "identity_changed")]
    assert events[3]["identity"]["code"] == "LUAD"          # input not mutated
