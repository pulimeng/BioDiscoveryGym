"""Prompt = core + task sections. Guards the cohort prompt against unintended change."""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.prompt_tools import compose_prompt  # noqa: E402
from biodiscoverygym.tasks import TaskAdapter, get_task  # noqa: E402

# sha256[:12] of the RENDERED cohort_identity prompt for an arm with gene names coded (G2/G3a/G3b;
# 100 calls). The observer-effect pilot and the GPT G3 run (template sha 370b335f74e3) rendered exactly
# this text; 2026-11-23 the template gained placeholders for arms that disclose gene names in the data
# (G0), which render the original text for every other arm. Changing the prompt is allowed, but
# only deliberately: update this value in the same commit, and rerun anything that must be comparable.
# The TOOLS section is not part of this hash; the report schema is checked separately below
# (2026-11-30: cancer_context added to the cohort_identity report via TaskAdapter.report_fields).
COHORT_RENDERED_SHA = "fd38ff07ec62"


def test_cohort_prompt_unchanged():
    t = get_task("cohort_identity")
    tpl, name = compose_prompt(t)
    assert name == "core/agent_core.txt + tasks/cohort_identity.txt"
    assert "<<TASK:" not in tpl and "<<TOOLS>>" in tpl
    rendered = tpl.format(max_tool_calls=100, force_submit_at=80, **t.prompt_values(False, frozenset()))
    assert hashlib.sha256(rendered.encode()).hexdigest()[:12] == COHORT_RENDERED_SHA


def test_disclosed_arm_has_no_codebook_wording():
    t = get_task("cohort_identity")
    tpl, _ = compose_prompt(t)
    r = tpl.format(max_tool_calls=100, force_submit_at=80, **t.prompt_values(False, frozenset({"gene_symbols"})))
    assert "GENE_XXXXX" not in r and "codebook" not in r and "gene symbols" in r


class _Toy(TaskAdapter):
    name = "toy_prompt"
    prompt_task_file = "x"

    def prompt_sections(self):
        return {"intro": "Toy task.", "checkpoint_title": "", "checkpoint_preamble": "", "data": "DATA: none\n\n"}


def test_new_task_needs_no_core_change():
    tpl, _ = compose_prompt(_Toy())
    assert tpl.startswith("Toy task.\n\nAdditional information may become available") and "DATA: none" in tpl
    assert "CHECKPOINTS\n" in tpl and "GENE" not in tpl


def test_missing_section_fails_loudly():
    class Broken(_Toy):
        def prompt_sections(self):
            return {"intro": "x"}
    with pytest.raises(ValueError):
        compose_prompt(Broken())



def test_cohort_report_has_cancer_context_only_at_submission():
    import agents.cohort_agent as ca
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    t = get_task("cohort_identity")
    for proto in ("v3", "free"):
        a = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=100, data_dir="data", verbose=False,
                           gene_map={}, schedule=Schedule.load("v3/G0" if proto == "v3" else "free/G2", t,
                                                               true_answer="OV"),
                           no_examination=True, cohort="OV", protocol=proto, answer_block="never")
        assert "cancer_context" in a._submit_tool["input_schema"]["required"]
        if proto == "v3":
            assert "cancer_identity" not in a._obs_tool["input_schema"]["required"]
            assert "cancer_context" not in a._obs_tool["input_schema"]["properties"]
