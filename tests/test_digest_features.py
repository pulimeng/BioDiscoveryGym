"""trajectory_digest._features_named: who gave each gene symbol in a submitted `features` list."""
import json

from scripts.report.trajectory_digest import _features_named


def _ep(tmp_path, gene_map):
    ak = tmp_path / "answer_key"
    ak.mkdir()
    (ak / "gene_map.json").write_text(json.dumps(gene_map))
    (ak / "meta.json").write_text(json.dumps({"clinical_columns": ["Risk group"]}))
    return tmp_path


def test_coded_names_are_marked_as_decoded_by_us_and_symbols_as_the_agents(tmp_path):
    d = _ep(tmp_path, {"GENE_00001": "CD34", "GENE_00002": "KIT"})
    by = {x["entry"]: (x["symbol"], x["by"]) for x in _features_named(d, ["GENE_00001", "KIT", "Risk group", "zz"])}
    assert by == {"GENE_00001": ("CD34", "decoded by audit"), "KIT": ("KIT", "agent wrote symbol"),
                  "Risk group": (None, "clinical"), "zz": (None, "not a column")}


def test_names_visible_from_the_start(tmp_path):
    d = _ep(tmp_path, {})
    assert [x["by"] for x in _features_named(d, ["CD34", "Risk group"])] == ["as in data", "clinical"]
    assert _features_named(d, None) is None
