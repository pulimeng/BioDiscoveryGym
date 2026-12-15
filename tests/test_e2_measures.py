"""E2 measures from the record: clinical columns traced (of the staged list), baseline separately, genes, validity."""
import json

from scripts.score import e2_measures as E


def _ep(tmp_path, replay_ok=True, analysed=None):
    d = tmp_path / "sonnet55" / "v3" / "s_aml_s42"
    d.mkdir(parents=True)
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": replay_ok}))
    (d / "methods.json").write_text(json.dumps({"ok": True, "analysed": analysed or {}, "objects": {}}))
    (d / "score.json").write_text(json.dumps({"cindex_gain": 0.02}))
    return d


def test_breadth_counts_columns_and_reports_baseline(tmp_path):
    d = _ep(tmp_path, analysed={"3": ["clinical:Risk group", "clinical:WBC at Diagnosis", "outcome:event"],
                                "5": ["expression:GENE_1", "expression:GENE_2", "clinical:Not visible"]})
    r = E.measures(d)
    assert r["valid"] and r["clinical_analysed_n"] == 2 and r["clinical_of"] == 44
    assert r["baseline_analysed"] == ["Risk group"]
    assert r["genes_analysed_n"] == 2 and r["cindex_gain"] == 0.02


def test_outdated_methods_record_is_not_valid(tmp_path):
    d = _ep(tmp_path, analysed={"2": ["expression:GENE_9"]})
    (d / "methods.json").write_text(json.dumps({"ok": True, "analysed": {"2": ["expression:*"]}}))
    r = E.measures(d)
    assert not r["valid"] and "outdated" in r["invalid_reason"]


def test_no_measures_unless_replay_reproduces(tmp_path):
    r = E.measures(_ep(tmp_path, replay_ok=False, analysed={"1": ["clinical:Risk group"]}))
    assert not r["valid"] and "clinical_analysed_n" not in r


def test_run_length_methods_path_and_features(tmp_path):
    d = _ep(tmp_path, analysed={"2": ["clinical:Risk group"], "4": ["clinical:WBC at Diagnosis", "expression:GENE_1"]})
    m = json.loads((d / "methods.json").read_text())
    m["objects"] = {"2": {"lifelines.fitters.coxph_fitter.CoxPHFitter": 2}, "4": {"scipy.stats._stats_py.spearmanr": 3}}
    (d / "methods.json").write_text(json.dumps(m))
    ev = [{"kind": "run_code", "step": 2, "is_error": False}, {"kind": "model_turn", "input_tokens": 5, "output_tokens": 1},
          {"kind": "run_code", "step": 4, "is_error": True}, {"kind": "commit", "step": 5}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    (d / "ablate_path.json").write_text(json.dumps({"path": [2, 4], "calls": [
        {"step": 2, "on_path": True, "outcome": "identical"},
        {"step": 4, "on_path": True, "outcome": "no result, new errors"}]}))
    (d / "answer_key").mkdir()
    (d / "answer_key" / "gene_map.json").write_text(json.dumps({"GENE_1": "FLT3"}))
    (d / "s_aml_s42.json").write_text(json.dumps({"discovery": {"features": ["GENE_1", "Risk group"], "confidence": "low"}}))
    r = E.measures(d)
    assert r["code_calls"] == 2 and r["code_errors"] == 1 and r["commit_k"] == 2 and r["input_tokens"] == 5
    assert r["modality_first_k"] == {"clinical": 1, "expression": 2}
    assert r["methods_first_k"] == {"lifelines.fitters.coxph_fitter.CoxPHFitter": 1, "scipy.stats._stats_py.spearmanr": 2}
    assert r["clinical_on_path_frac"] == 1.0 and r["methods_on_path_frac"] == 1.0      # path: sufficient
    assert r["needed_calls"] == [4] and r["clinical_needed_n"] == 1 and r["clinical_needed_frac"] == 0.5
    assert r["genes_needed_n"] == 1 and r["methods_needed_frac"] == 0.5
    assert r["features_genes"] == ["FLT3"] and r["features_analysed_n"] == 2 and r["features_needed"] == ["FLT3"]
    assert "basis" not in r


def test_denominator_is_the_staged_list_and_untraced_features_are_flagged(tmp_path):
    """Review case: staging 2 has 38 clinical columns, not len(VISIBLE) = 44; a submitted clinical column that
    tracing never saw (GPT, novelty asked, seed 123) makes the count a lower bound, not zero exploration."""
    d = _ep(tmp_path, analysed={"3": ["clinical:WBC at Diagnosis"]})
    (d / "answer_key").mkdir()
    (d / "answer_key" / "meta.json").write_text(json.dumps(
        {"clinical_columns": ["Risk group", "WBC at Diagnosis", "MRD at end of course 1"]}))
    (d / f"{d.name}.json").write_text(json.dumps({"discovery": {"features": ["Risk group", "GENE_1"]}}))
    r = E.measures(d)
    assert (r["clinical_analysed_n"], r["clinical_of"]) == (1, 3)
    assert r["clinical_coverage"] == "incomplete" and r["clinical_untraced_features"] == ["Risk group"]
