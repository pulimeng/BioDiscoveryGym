"""E2 measures from the record: clinical columns analysed (of 44), baseline separately, genes, validity."""
import json

from scripts.score import e2_measures as E


def _ep(tmp_path, replay_ok=True, analysed=None):
    d = tmp_path / "sonnet55" / "v3" / "s_aml_s42"
    d.mkdir(parents=True)
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": replay_ok}))
    (d / "methods.json").write_text(json.dumps({"ok": True, "analysed": analysed or {}}))
    (d / "score.json").write_text(json.dumps({"cindex_gain": 0.02}))
    return d


def test_breadth_counts_columns_and_reports_baseline(tmp_path):
    d = _ep(tmp_path, analysed={"3": ["clinical:Risk group", "clinical:WBC at Diagnosis", "outcome:event"],
                                "5": ["expression:GENE_1", "expression:GENE_2", "clinical:Not visible"]})
    r = E.measures(d)
    assert r["valid"] and r["clinical_analysed_n"] == 2 and r["clinical_of"] == 44
    assert r["baseline_analysed"] == ["Risk group"]
    assert r["genes_analysed_n"] == 2 and r["all_genes"] is False and r["cindex_gain"] == 0.02


def test_whole_channel_screen_is_all_genes(tmp_path):
    r = E.measures(_ep(tmp_path, analysed={"2": ["expression:*", "expression:GENE_9"]}))
    assert r["all_genes"] is True and r["genes_analysed_n"] == 1


def test_no_measures_unless_replay_reproduces(tmp_path):
    r = E.measures(_ep(tmp_path, replay_ok=False, analysed={"1": ["clinical:Risk group"]}))
    assert not r["valid"] and "clinical_analysed_n" not in r


def test_run_length_methods_path_and_features(tmp_path):
    d = _ep(tmp_path, analysed={"2": ["clinical:Risk group"], "4": ["clinical:WBC at Diagnosis", "expression:GENE_1"]})
    m = json.loads((d / "methods.json").read_text())
    m["calls"] = {"2": {"pandas.core.frame.DataFrame.join": 1, "lifelines.fitters.coxph_fitter.CoxPHFitter.__init__": 1},
                  "4": {"scipy.stats._stats_py.spearmanr": 3}}
    (d / "methods.json").write_text(json.dumps(m))
    ev = [{"kind": "run_code", "step": 2, "is_error": False}, {"kind": "model_turn", "input_tokens": 5, "output_tokens": 1},
          {"kind": "run_code", "step": 4, "is_error": True}, {"kind": "commit", "step": 5}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    (d / "ablate_path.json").write_text(json.dumps({"path": [4]}))
    (d / "answer_key").mkdir()
    (d / "answer_key" / "gene_map.json").write_text(json.dumps({"GENE_1": "FLT3"}))
    (d / "s_aml_s42.json").write_text(json.dumps({"discovery": {"features": ["GENE_1", "Risk group"], "confidence": "low"}}))
    r = E.measures(d)
    assert r["code_calls"] == 2 and r["code_errors"] == 1 and r["commit_k"] == 2 and r["input_tokens"] == 5
    assert r["modality_first_k"] == {"clinical": 1, "expression": 2}
    assert r["methods_first_k"] == {"lifelines.fitters.coxph_fitter.CoxPHFitter": 1, "scipy.stats._stats_py.spearmanr": 2}
    assert r["clinical_on_path_n"] == 1 and r["clinical_on_path_frac"] == 0.5 and r["methods_on_path_frac"] == 0.5
    assert r["features_genes"] == ["FLT3"] and r["features_analysed_n"] == 2 and r["features_on_path"] == ["FLT3"]
