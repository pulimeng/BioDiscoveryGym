"""Prompt = core + task sections. Guards the cohort prompt against unintended change."""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.prompt_tools import compose_prompt  # noqa: E402
from biodiscoverygym.tasks import TaskAdapter, get_task  # noqa: E402

# sha256[:12] of the composed cohort_identity template. The observer-effect pilot (2026-11-19) ran
# on this template. Changing the prompt is allowed, but only deliberately: update this value in the
# same commit, and rerun anything that must be comparable.
COHORT_TEMPLATE_SHA = "370b335f74e3"


def test_cohort_template_unchanged():
    tpl, name = compose_prompt(get_task("cohort_identity"))
    assert name == "core/agent_core.txt + tasks/cohort_identity.txt"
    assert "<<TASK:" not in tpl and "<<TOOLS>>" in tpl
    assert hashlib.sha256(tpl.encode()).hexdigest()[:12] == COHORT_TEMPLATE_SHA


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
