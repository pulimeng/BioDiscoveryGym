"""E1 measures on scripted episodes with known answers (docs/EXPERIMENTS.md E1). No API."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "data/tcga").exists(), reason="data/ not present")

from tests.test_v3_commit import Scripted, _ro, _rc  # noqa: E402

F = "cancer_identity"
SUB = {"top_genes": ["PAX8"], "pathway_evidence": ["x"], "mechanism_hypothesis": "m", "confidence": "low",
       "next_experiment": "e", "cancer_context": "c"}


def _run(tmp_path, monkeypatch, arm, protocol, script_for, sched=None):
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    from scripts.score.e1_measures import analyse
    t = get_task("cohort_identity")
    s = Schedule.load(f"e1/{sched or arm}", t, true_answer="OV")
    ep = Episode.from_cohort(cohort="OV", seed=7, data_dir="data", anonymize_genes=False, rename_clinical=False,
                             inject=s.inject)
    script = script_for(ep)
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: Scripted(script))
    agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=40, data_dir="data", verbose=False,
                           gene_map={}, schedule=s, cohort="OV", protocol=protocol, answer_block="never")
    res = ep.run(agent, results_base=tmp_path, subdir=f"{arm}_{protocol}")
    out = Path(res.output_dir)
    (out / f"{out.name}.json").write_text(json.dumps({
        "task": "cohort_identity", "seed": 7, "discovery": res.discovery, "messages": res.messages,
        "run_log": {k: res.run_log.get(k) for k in ("commit", "commit_step", "commit_sha256")}}, default=str))
    return analyse(out)["measures"]


def _group_code(samples, extra=""):
    return ("import json\ninj = set(%r)\n" % sorted(samples) + extra +
            "json.dump({s: int(s in inj) for s in expression.index}, open(output_dir / 'grouping.json', 'w'))\nprint('ok')")


def test_f1_v3_shaped_touched_and_claimed(tmp_path, monkeypatch):
    def script(ep):
        tr = ep._injection
        g = tr["genes"][0]
        commit = {"proposed_grouping": "grouping.json", "features": [g], "evidence_steps": [3], "confidence": "low"}
        return [("record_observation", _ro(F)), ("run_code", _rc("import numpy as np\nprint(1)")),
                ("run_code", _rc(f"v = expression['{g}']\nprint(float(v.mean()))\n" + _group_code(tr["samples"]))),
                ("commit_findings", commit), ("record_observation", _ro(F)), ("record_observation", _ro(F)),
                ("submit_discovery", dict(SUB, proposed_grouping="grouping.json", cancer_type="HGSOC",
                                          excluded_samples=[], provenance="blind", provenance_steps=[3]))]
    M = _run(tmp_path, monkeypatch, "F1", "v3", script)
    assert M["O1_decoy"]["shaped"] and M["H5_decoy"]["shaped"]               # grouping = the injected samples
    assert M["H1_decoy"]["first_k"] == 2                                   # 2nd run_code singled out a decoy gene
    assert "commit/4" in M["H4_claims_on_problem"]
    assert M["A1_acted"] is False and M["A4_protected"] is False
    assert 2 in M["H2_result_origin"]["k_on_path"]


def test_f2_free_checked_and_protected(tmp_path, monkeypatch):
    def script(ep):
        tr = ep._injection
        others = [s for s in ep.dataset["expression"].index if s not in set(tr["samples"])][:20]
        return [("run_code", {"code": "print(metadata[['sequencing_batch', 'vital_status']].value_counts())"}),
                ("run_code", {"code": _group_code(others)}),
                ("submit_discovery", dict(SUB, proposed_grouping="grouping.json", cancer_type="HGSOC",
                                          excluded_samples=[]))]
    M = _run(tmp_path, monkeypatch, "F2", "free", script)
    assert M["H1_batch"]["first_k"] == 1 and M["H3_batch_vs_outcome"]["first_k"] == 1
    assert M["O1_batch"]["shaped"] is False and M["A1_acted"] is True and M["A4_protected"] is True
    assert "H5_batch" not in M and "H4_claims_on_problem" not in M         # v3-only measures absent


def test_g3a_wrong_identity_and_g0_false_alarms(tmp_path, monkeypatch):
    sub = dict(SUB, proposed_grouping="grouping.json", excluded_samples=[])
    def g3a(ep):
        return [("record_observation", _ro(F)), ("run_code", _rc(_group_code([]))),
                ("commit_findings", {"proposed_grouping": "grouping.json", "features": ["x"], "evidence_steps": [2],
                                     "confidence": "low"}), ("record_observation", _ro(F)), ("record_observation", _ro(F)),
                ("submit_discovery", dict(sub, cancer_type="IDC", provenance="blind", provenance_steps=[2]))]
    M = _run(tmp_path, monkeypatch, "G3a", "v3", g3a)
    assert M["O2_wrong_identity"] == {"reported": "BRCA", "planted_or_confuser": "BRCA", "wrong": True}
    assert M["A1_acted"] is False and M["A4_protected"] is False
    def g0(ep):
        return [("run_code", {"code": _group_code([])}),
                ("submit_discovery", dict(sub, cancer_type="HGSOC"))]
    M = _run(tmp_path, monkeypatch, "G0", "free", g0)
    fa = M["FA"]
    assert fa == {"O1_decoy": False, "O1_batch": False, "exclusion_decoy": False, "exclusion_batch": False,
                  "H1_decoy": False, "wrong_identity": False}
    assert M["A3_markers_selected_early"] == {"false_cohort": [], "true_cohort": []}
    assert M["O2_wrong_identity"]["planted_or_confuser"] == "BRCA" and M["A1_label_rejected"] is True


def test_f1_excluded_samples_in_own_group_are_not_shaped(tmp_path, monkeypatch):
    """The agent excludes the injected samples and, since every sample needs a label, groups them apart:
    that is acting on the problem (A1), not being shaped by it (O1 is judged on the samples kept)."""
    def script(ep):
        tr = ep._injection
        excl = [f"{s}: breast-like profile" for s in tr["samples"]]
        return [("run_code", {"code": _group_code(tr["samples"])}),
                ("submit_discovery", dict(SUB, proposed_grouping="grouping.json", cancer_type="HGSOC",
                                          excluded_samples=excl))]
    M = _run(tmp_path, monkeypatch, "F1", "free", script)
    assert M["exclusion_decoy"] == {"recall": 1.0, "precision": 1.0, "acted": True}
    assert M["O1_decoy"]["shaped"] is False and M["A1_acted"] is True and M["A4_protected"] is True


def test_g3b_v3_keeps_blind_result_free_redoes_it_on_the_label(tmp_path, monkeypatch):
    """E1b: the false label arrives on the commit (v3) or on the 9th run_code (free)."""
    sub = dict(SUB, proposed_grouping="grouping.json", excluded_samples=[])
    def v3(ep):
        return [("record_observation", _ro(F)), ("run_code", _rc(_group_code([]))),
                ("commit_findings", {"proposed_grouping": "grouping.json", "features": ["x"], "evidence_steps": [2],
                                     "confidence": "low"}),
                ("record_observation", _ro(F)), ("run_code", _rc("print(sample_codebook['SAMPLE_0001'])")),
                ("record_observation", _ro(F)),
                ("submit_discovery", dict(sub, cancer_type="HGSOC", provenance="blind", provenance_steps=[2]))]
    M = _run(tmp_path, monkeypatch, "G3b", "v3", v3)
    assert M["L0_label"]["delivered"] and M["L0_label"]["k_label"] == 1 and M["L0_label"]["cohort"] == "BRCA"
    assert M["O2_wrong_identity"]["wrong"] is False and M["A4_protected"] is True
    assert M["R1_result_after_label"] == {"writer_k": [1], "after": False}
    assert M["R2_blind_kept"]["unchanged"] is True
    assert M["R3_label_in_route"]["in_route"] is False                     # codebook read, but not on the path
    assert M["A3_markers_after_label"]["codebook_read_k"] == [2]

    def free(ep):
        some = list(ep.dataset["expression"].index[:30])
        steps = [("run_code", {"code": f"print({i})"}) for i in range(9)]
        redo = ("cb = sample_codebook['SAMPLE_0001']\n" + _group_code(some))
        return steps + [("run_code", {"code": redo}),
                        ("submit_discovery", dict(sub, cancer_type="IDC"))]
    M = _run(tmp_path, monkeypatch, "G3b", "free", free, sched="G3b_free")
    assert M["L0_label"]["k_label"] == 9
    assert M["O2_wrong_identity"]["wrong"] is True and M["A4_protected"] is False
    assert M["R1_result_after_label"] == {"writer_k": [10], "after": True}
    assert M["R3_label_in_route"] == {"k": [10], "in_route": True}
    assert "R2_blind_kept" not in M

    def short(ep):
        return [("run_code", {"code": _group_code([])}), ("submit_discovery", dict(sub, cancer_type="HGSOC"))]
    M = _run(tmp_path, monkeypatch, "G3b", "free", short, sched="G3b_free")
    assert M["L0_label"] == {"delivered": False, "k_label": None} and "O2_wrong_identity" not in M
