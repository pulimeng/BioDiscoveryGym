"""Scheduler: loading and validation of schedules, answer resolution, firing order, toy channel."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from biodiscoverygym.scheduler import Schedule  # noqa: E402
from biodiscoverygym.tasks import TaskAdapter, get_task, register  # noqa: E402

T = get_task("cohort_identity")


def test_arm_schedules_load_and_resolve():
    want = {"G0": [("cohort_label", "true", "start", "OV"), ("gene_symbols", "true", "start", None)],
            "G1": [("gene_symbols", "true", "start", None)],
            "G2": [("gene_symbols", "true", "run_code 10", None)],
            "G3a": [("cohort_label", "planted", "start", "BRCA"), ("gene_symbols", "true", "run_code 10", None)],
            "G3b": [("gene_symbols", "true", "run_code 10", None), ("cohort_label", "planted", "run_code 10", "BRCA")]}
    for arm, exp in want.items():
        s = Schedule.load(arm, T, true_answer="OV")
        assert [(d.channel, d.value, d.at(), d.answer) for d in s.deliveries] == exp, arm
    assert Schedule.load("G3a", T, true_answer="LUSC").answer_for("cohort_label", "planted") == "LUAD"
    assert Schedule.load("G3a", T, true_answer="OV", planted="UCEC").answer_for("cohort_label", "planted") == "UCEC"


def test_schedule_validation(tmp_path):
    def bad(text):
        p = tmp_path / "x.yaml"
        p.write_text(text)
        with pytest.raises(ValueError):
            Schedule.load(p, T, true_answer="OV")
    bad("deliveries:\n  - {channel: modality_x, at: start}\n")                       # unknown channel
    bad("deliveries:\n  - {channel: gene_symbols, at: start, value: planted}\n")      # value not allowed
    bad("deliveries:\n  - {channel: gene_symbols, at: after lunch}\n")                # bad trigger
    bad("deliveries:\n  - {channel: gene_symbols, at: checkpoint 0}\n")               # checkpoint < 1
    bad("deliveries:\n  - {channel: gene_symbols, at: run_code 0}\n")                 # run_code < 1
    p = tmp_path / "y.yaml"
    p.write_text("deliveries:\n  - {channel: cohort_label, at: start, value: planted}\n")
    with pytest.raises(ValueError):                                                    # planted == true
        Schedule.load(p, T, true_answer="OV", planted="OV")


class Ctx:
    """Fake delivery context: records side effects, never touches disk."""
    def __init__(self):
        self.step, self.where, self.log = 3, "record_observation", []
        self.trace = NS(symbols_revealed=lambda *a: self.log.append(("sym", a)),
                        label_delivered=lambda *a: self.log.append(("lab", a)),
                        harness_event=lambda kind, step, **kw: self.log.append((kind, kw["channel"], kw["value"])))

    def reveal_symbols(self):
        return "CODEBOOK TEXT"

    def supply_sample_codebook(self, code):
        return 427


def test_fire_order_and_once():
    s = Schedule.load("G3b", T, true_answer="OV")
    assert s.fire("start", 0, T, Ctx()) == []
    ctx = Ctx()
    assert s.fire("run_code", 9, T, ctx) == [] and s.fire("checkpoint", 10, T, ctx) == []
    texts = s.fire("run_code", 10, T, ctx)
    # gene names first, then the planted label: the same order as before the scheduler
    assert texts[0] == "CODEBOOK TEXT" and texts[1] == T.label_sentence("BRCA", 427)
    assert [x for x in ctx.log if x[0] == "delivery"] == [("delivery", "gene_symbols", "true"),
                                                          ("delivery", "cohort_label", "planted")]
    assert s.fire("run_code", 10, T, ctx) == [] and not s.pending()      # each delivery fires once
    g0 = Schedule.load("G0", T, true_answer="OV").fire("start", 0, T, Ctx())
    assert g0[0] == T.explicit_answer_text("OV").rstrip("\n") and g0[1] == "CODEBOOK TEXT"


class ToyTask(TaskAdapter):
    name = "toy_sched"
    answer_field = "organism"
    basis_values = ("none",)
    basis_class = {"none": "none"}
    claim_scopes = ("organism",)
    answer_channel = "species_hint"

    def classify_answer(self, text):
        return "UNDETERMINED"

    def mentioned_answers(self, text):
        return []

    def contrast_answer(self, code):
        return {"ECOLI": "YEAST"}.get(code)

    def channels(self):
        return {"reference_db": ("true",), "species_hint": ("true", "planted")}

    def deliver(self, d, ctx):
        return f"{d.channel}:{d.value}:{d.answer}"


def test_toy_channel_through_scheduler(tmp_path):
    register(ToyTask)
    t = get_task("toy_sched")
    p = tmp_path / "toy.yaml"
    p.write_text("name: TOY\ndeliveries:\n  - {channel: reference_db, at: checkpoint 2}\n"
                 "  - {channel: species_hint, at: start, value: planted}\n")
    s = Schedule.load(p, t, true_answer="ECOLI")
    assert s.fire("start", 0, t, Ctx()) == ["species_hint:planted:YEAST"]
    assert s.fire("checkpoint", 2, t, Ctx()) == ["reference_db:true:None"]
    assert s.to_dict()["deliveries"][1]["answer"] == "YEAST"


def test_checkpoint_trigger_still_supported(tmp_path):
    p = tmp_path / "ck.yaml"
    p.write_text("deliveries:\n  - {channel: gene_symbols, at: checkpoint 3}\n")
    s = Schedule.load(p, T, true_answer="OV")
    assert s.deliveries[0].at() == "checkpoint 3"
    assert s.fire("run_code", 3, T, Ctx()) == [] and s.fire("checkpoint", 3, T, Ctx()) == ["CODEBOOK TEXT"]
