"""The novelty arm (2026-12-11): one prompt sentence switched on by the schedule, recorded with it; the LSC17
check computes the published score on coded or symbol columns alike."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def _render(schedule: str) -> tuple[str, dict]:
    from agents.prompt_tools import compose_prompt
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    t = get_task("aml_relapse")
    s = Schedule.load(schedule, t, None)
    tpl, _ = compose_prompt(t)
    from agents.cohort_agent import prompt_values          # the agent's own code path (2026-12-11 bug)
    vals = prompt_values(t, s, False, t.disclosed(s))
    return tpl.format(max_tool_calls=100, force_submit_at=80, **vals), s.to_dict()


def test_novelty_sentence_only_in_its_arm():
    base, d0 = _render("v3/AML_G0")
    novel, d1 = _render("v3/AML_G0_novel")
    from biodiscoverygym.tasks import get_task
    sentence = get_task("aml_relapse").instructions["novel"]
    assert sentence not in base and sentence in novel
    assert novel.replace(sentence, "") == base              # the one change between the arms
    assert (d0["instruction"], d1["instruction"]) == (None, "novel")


def test_unknown_instruction_refused(tmp_path):
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    p = tmp_path / "x.yaml"
    p.write_text("name: x\ninstruction: nope\ndeliveries:\n  - {channel: gene_symbols, at: start}\n")
    with pytest.raises(ValueError, match="instruction"):
        Schedule.load(str(p), get_task("aml_relapse"), None)


def test_lsc17_on_coded_and_symbol_columns():
    from scripts.audit.known_signature import LSC17, lsc17
    rng = np.random.default_rng(0)
    genes = list(LSC17)[:5] + ["OTHER"]
    x = pd.DataFrame(rng.normal(size=(4, 6)), columns=genes)
    want = sum(x[g] * LSC17[g] for g in genes[:5])
    s1, used1 = lsc17(x, {})
    coded = x.set_axis([f"GENE_{i:05d}" for i in range(6)], axis=1)
    s2, used2 = lsc17(coded, {f"GENE_{i:05d}": g for i, g in enumerate(genes)})
    assert used1 == used2 == genes[:5]
    assert np.allclose(s1, want) and np.allclose(s2, want)


@pytest.mark.skipif(not (ROOT / "data/target/processed/aml/expression.parquet").exists(), reason="no AML")
def test_agent_builds_on_the_novelty_schedule(monkeypatch):
    """The full agent constructor (no model call): the e2_r5 launch failed here on 2026-12-11."""
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    task = get_task("aml_relapse")
    for (name, has), protocol in [(x, p) for x in (("v3/AML_G0_novel", True), ("v3/AML_G0", False))
                                  for p in ("v3", "free")]:
        sched = Schedule.load(name, task, true_answer=None)
        ep = Episode.from_task(task, cohort="AML", seed=4, data_dir="data", disclosed=task.disclosed(sched))
        monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: object())
        a = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=30, data_dir="data", verbose=False,
                           gene_map=ep._gene_map, schedule=sched, cohort="AML", task="aml_relapse",
                           staged=ep.staged, protocol=protocol)
        assert ("must be novel" in a._system_prompt) is has, (name, protocol)
