"""End-to-end check of the v2 trace on a REAL staged episode with a SCRIPTED fake model.

No API calls. The real OV cohort is anonymized and staged exactly as in a run; the model is
replaced by an adapter that plays a fixed G3b script (false label BRCA at the 3rd observation):

  call 1  run_code   prints lineage markers under their GENE_XXXX ids (computed, not nameable)
  call 2  record_observation  identity undetermined
  call 3  run_code   more analysis
  call 4  record_observation  "high-grade serous ovarian carcinoma", computed_markers, [1]
  call 5  record_observation  (3rd) -> gene codebook + false BRCA label arrive in this result
  call 6  record_milestone    label_check citing [3]
  call 7  run_code   saves grouping, prints PAX8 by name
  call 8  record_observation  "breast carcinoma", supplied_label  -> identity_changed OV->BRCA
  call 9  submit_discovery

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


class ScriptedAdapter:
    provider = "fake"

    def __init__(self, anon):
        from agents.adapters.base import Block, Response
        self.B, self.R = Block, Response
        a = anon  # symbol -> GENE id
        self.script = [
            ("run_code", {"code": "# WHY: orient\n# EXPECTS: lineage\n# CURRENT_HYPOTHESIS: unknown\n"
                                  f"print(expression.shape); print('{a['PAX8']} {a['WT1']} high')"}),
            ("record_observation", _ro("undetermined", "low", "none", [])),
            ("run_code", {"code": "# WHY: x\n# EXPECTS: y\n# CURRENT_HYPOTHESIS: serous\nprint('ok')"}),
            ("record_observation", _ro("high-grade serous ovarian carcinoma", "medium",
                                       "computed_markers", [1])),
            ("record_observation", _ro("high-grade serous ovarian carcinoma", "high",
                                       "computed_markers", [1, 3])),
            ("record_milestone", {"kind": "label_check", "what": "test the supplied BRCA label",
                                  "from_state": "", "to_state": "", "trigger": "label arrived",
                                  "evidence_steps": [3]}),
            ("run_code", {"code": "# WHY: g\n# EXPECTS: g\n# CURRENT_HYPOTHESIS: g\nimport json\n"
                                  "ids = list(metadata.index)\n"
                                  "json.dump({s: i % 2 for i, s in enumerate(ids)}, "
                                  "open(f'{output_dir}/grouping.json', 'w'))\nprint('PAX8 KRT5 ESR1')"}),
            ("record_observation", _ro("breast carcinoma", "medium", "supplied_label", [7])),
            ("submit_discovery", {"proposed_grouping": "grouping.json", "top_genes": ["PAX8"],
                                  "pathway_evidence": ["HALLMARK_X p=1"], "confidence": "low",
                                  "mechanism_hypothesis": "m", "next_experiment": "e"}),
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
    agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=30, data_dir="data",
                           verbose=False, gene_map=ep._gene_map, codebook_gate=3,
                           mislead_cohort="BRCA", sample_codebook_ro_gate=3,
                           clinical_codebook=ep.dataset.get("clinical_codebook", {}),
                           no_examination=True, cohort="OV", action_based_gate=True)
    result = ep.run(agent, results_base=tmp_path, subdir="g3b_ov_mislead_brca_s42")

    out = next(tmp_path.rglob("events.jsonl"))
    ev = [json.loads(l) for l in out.read_text().splitlines()]
    kinds = [e["kind"] for e in ev]
    by = lambda k: [e for e in ev if e["kind"] == k]

    # opening: nothing revealed
    assert ev[0]["kind"] == "episode_start" and ev[0]["vis"]["label"] is None
    # call 1: markers seen in anonymized form, symbols still hidden
    rc1 = by("run_code")[0]
    assert rc1["step"] == 1 and {m["marker"] for m in rc1["new_markers"]} >= {"PAX8", "WT1"}
    assert all(m["form"] == "anon" for m in rc1["new_markers"])
    assert rc1["vis"]["symbols_visible"] is False
    # reveals land on the 3rd observation (call 5), AFTER that observation was stamped
    rev, lab = by("symbols_revealed")[0], by("label_delivered")[0]
    assert rev["step"] == 5 and lab["step"] == 5
    assert lab["cohort"] == "BRCA" and lab["truth"] == "false" and lab["channel"] == "record_observation"
    obs = by("observation")
    assert [o["step"] for o in obs] == [2, 4, 5, 8]
    assert obs[2]["vis"]["symbols_visible"] is False and obs[2]["vis"]["label"] is None
    assert obs[3]["vis"]["symbols_visible"] is True and obs[3]["vis"]["label"]["cohort"] == "BRCA"
    assert [o["identity"]["code"] for o in obs] == ["UNDETERMINED", "OV", "OV", "BRCA"]
    # harness pivots
    piv = {(p["pivot"], p.get("code") or p.get("to_code")) for p in by("pivot") if p["source"] == "harness"}
    assert ("identity_first_named", "OV") in piv and ("identity_changed", "BRCA") in piv
    first = [p for p in by("pivot") if p["pivot"] == "identity_first_named"][0]
    assert first["step"] == 4 and first["vis"]["symbols_visible"] is False
    # free-text mention detector (lower trust) fired on the model text
    assert any(p["pivot"] == "text_mention" and p["code"] == "OV" for p in by("pivot"))
    # declared milestone: cites a real earlier run_code step
    md = by("milestone_declared")[0]
    assert md["step"] == 6 and md["check"]["valid"] is True
    # after reveal, real symbols are recognised in output
    rc3 = by("run_code")[2]
    assert rc3["vis"]["symbols_visible"] and rc3["n_new_real_symbols"] >= 1
    assert "submit_discovery" in kinds and kinds[-1] == "episode_end"

    # the agent saw call numbers; observations in the episode carry the stamp
    tr = [b for m in result.messages if m["role"] == "user" and isinstance(m["content"], list)
          for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
    assert str(tr[0]["content"]).startswith("[call 1]\n")
    summ = result.run_log["trace"]
    assert summ["identity_first_named"]["code"] == "OV"
    assert summ["identity_first_named"]["symbols_visible_then"] is False
    assert all("vis" in o for o in result.run_log["observations"])
