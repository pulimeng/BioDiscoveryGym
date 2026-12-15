"""The audit entry point: replay outcomes and fresh/stale stamps (no replay is run here)."""
import json

from scripts.audit import ablate as A
from scripts.audit import audit_batch as B


def test_same_partition_ignores_group_names_and_order():
    a = {"s1": 0, "s2": 0, "s3": 1}
    assert A.same_partition(a, {"s3": "x", "s1": "y", "s2": "y"})
    assert not A.same_partition(a, {"s1": 0, "s2": 1, "s3": 1})
    assert not A.same_partition(a, {"s1": 0, "s2": 0})                    # different samples


def test_outcomes_are_distinct():
    rec = {"s1": 0, "s2": 1}
    assert A.outcome({"ok": False}, rec) == "harness error"
    assert A.outcome({"ok": True, "identical": True}, rec) == "identical"
    assert A.outcome({"ok": True, "grouping": {"s1": "b", "s2": "a"}}, rec) == "same partition"
    assert A.outcome({"ok": True, "grouping": {"s1": 0, "s2": 0}}, rec) == "changed"
    assert A.outcome({"ok": True, "grouping": None}, rec) == "no result"
    assert A.outcome({"ok": True, "grouping": None, "new_errors": [4]}, rec) == "no result, new errors"
    assert {"identical", "same partition", "same score"} == A.UNCHANGED
    # a score per item (aml_relapse): unchanged only if the task's headline numbers are exactly the same;
    # the same ranking with other spacing is NOT unchanged (the gain uses the score as a number)
    sc = {"p1": 0.1, "p2": 0.5, "p3": 0.3}
    h = {"cindex_gain": 0.01}
    assert A.outcome({"ok": True, "grouping": {"p1": 1, "p2": 9, "p3": 4}, "headline": h,
                      "headline_recorded": h}, sc, "scores") == "same score"
    assert A.outcome({"ok": True, "grouping": {"p1": 1, "p2": 9, "p3": 4}, "headline": {"cindex_gain": 0.02},
                      "headline_recorded": h}, sc, "scores") == "changed"
    # integer group labels stay labels
    assert A.outcome({"ok": True, "grouping": {"s1": 5, "s2": 7}}, rec) == "same partition"


def test_rng_links_enter_the_path():
    from scripts.report.step_trace import lineage
    ev = [{"kind": "run_code", "step": 1, "access": {"rng_advanced": ["numpy"]}},
          {"kind": "run_code", "step": 2, "access": {"rng_advanced": []}},
          {"kind": "run_code", "step": 3, "access": {"rng_advanced": ["numpy"], "files_written": ["r.json"],
                                                      "files_written_sha256": {"r.json": "abc"}}},
          {"kind": "submit_discovery", "step": 4, "result_files": {"proposed_grouping": {"sha256": "abc"}}}]
    rng = {1: ["numpy"], 2: [], 3: ["numpy"]}
    assert lineage(ev, rng=rng) >= {1, 3} and 2 not in lineage(ev, rng=rng)
    assert 1 not in lineage(ev)


def _episode(tmp_path):
    d = tmp_path / "ep1"
    d.mkdir()
    (d / "events.jsonl").write_text(json.dumps({"kind": "start"}) + "\n")
    (d / "ep1.json").write_text("{}")
    return d


def test_stamps_fresh_then_stale_on_code_input_or_output_change(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    assert B.state(d, "replay", code)[0] == "missing"
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    (d / "replay.json").write_text("{}")
    assert B.state(d, "replay", code)[0] == "fresh"
    assert B.state(d, "replay", {**code, "replay": "c2"})[0] == "stale"           # code changed
    (d / "replay.json").unlink()
    assert B.state(d, "replay", code)[0] == "stale"                                # output gone
    (d / "replay.json").write_text("{}")
    (d / "events.jsonl").write_text(json.dumps({"kind": "start", "x": 1}) + "\n")
    assert B.state(d, "replay", code)[0] == "stale"                                # input changed


def test_downstream_goes_stale_when_upstream_result_changes(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    B.write_stamp(d, "ablate_path", "ok", "", "c1", B.input_hash(d, "ablate_path", B.read_stamps(d)))
    for f in ("replay.json", "ablate_path.json"):
        (d / f).write_text("{}")
    assert B.state(d, "ablate_path", code)[0] == "fresh"
    B.write_stamp(d, "replay", "ok", "", "c2", B.input_hash(d, "replay", {}))      # replay rerun, new code
    assert B.state(d, "ablate_path", code)[0] == "stale"


def test_failed_is_retried_and_na_needs_no_output(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    B.write_stamp(d, "replay", "failed", "boom", "c1", B.input_hash(d, "replay", {}))
    assert B.state(d, "replay", code)[0] == "failed"
    B.write_stamp(d, "ablate_clean", "na", "no injected data", "c1", B.input_hash(d, "ablate_clean", B.read_stamps(d)))
    assert B.state(d, "ablate_clean", code)[0] == "fresh"


def test_blocked_when_replay_does_not_reproduce(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": False}))
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    assert B._gate(d, "ablate_path", code).startswith("blocked: the replay")
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": True}))
    assert B._gate(d, "ablate_path", code) is None
    assert B._gate(d, "ablate_clean", code).startswith("blocked: score")


def test_stale_prerequisite_blocks_even_with_an_ok_stamp(tmp_path):
    """Review case: an old ok stamp on a stale upstream step must not let a downstream step run."""
    d = _episode(tmp_path)
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": True}))
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    assert B._gate(d, "ablate_path", {s: "c1" for s in B.STEPS}) is None
    assert B._gate(d, "ablate_path", {s: "c2" for s in B.STEPS}).startswith("blocked: replay is stale")


def test_replay_counts_a_recorded_file_the_replay_did_not_write():
    """Review case: the original wrote two files, the replay one. That is 1 of 2, not 1 of 1."""
    from scripts.audit.replay import file_matches
    calls = [{"files_written_sha256": {"a.json": "x"}, "recorded_sha256": {"a.json": "x", "b.json": "y"}}]
    assert file_matches(calls) == [("a.json", True), ("b.json", False)]


def test_e2_readouts_are_registered_steps_with_freshness():
    """Review case: every reported E2 readout carries a stamp; each has an output, its inputs and its code."""
    for s in B.E2_STEPS:
        assert s in B.STEPS and s in B.OUTPUT and s in B.READS and s in B.CODE
    assert B.STEPS.index("selection_dependence") < B.STEPS.index("gene_origin") < B.STEPS.index("digest")
    assert B.STEPS.index("e2_measures") < B.STEPS.index("procedure")
    assert B.READS["gene_origin"] == ("selection_dependence",)
    assert set(B.code_hashes()) == set(B.STEPS)


def test_e2_readouts_do_not_apply_to_cohort_identity(tmp_path):
    d = _episode(tmp_path)
    assert B.e2_applicable(d).startswith("E2 readout")
    (d / "ep1.json").write_text(json.dumps({"task": "aml_relapse"}))
    assert B.e2_applicable(d) is None


def test_stale_selection_dependence_blocks_gene_origin(tmp_path):
    d = _episode(tmp_path)
    (d / "selection_dependence.json").write_text("{}")
    B.write_stamp(d, "selection_dependence", "ok", "", "c1", B.input_hash(d, "selection_dependence", {}))
    assert B._gate(d, "gene_origin", {s: "c1" for s in B.STEPS}) is None
    assert B._gate(d, "gene_origin", {s: "c2" for s in B.STEPS}).startswith("blocked: selection_dependence is stale")
