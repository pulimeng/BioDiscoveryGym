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
