"""OncoTree cancer_type: validated at submission, read by lookup (no text classifier)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "data/reference/oncotree").exists(), reason="OncoTree release absent")


def test_codes_map_to_cohorts():
    from biodiscoverygym import oncotree as O
    want = {"HGSOC": "OV", "SOC": "OV", "OVARY": "OV", "IDC": "BRCA", "BRCA": "BRCA", "BREAST": "BRCA",
            "LUSC": "LUSC", "LUAD": "LUAD", "NSCLC": "AMBIGUOUS", "LUNG": "AMBIGUOUS", "SCLC": "OTHER",
            "HCC": "LIHC", "UEC": "UCEC", "PRAD": "PRAD", " hgsoc ": "OV", "TCGA-OV": None, "ovarian": None}
    assert {c: O.tcga_cohort(c) for c in want} == want


def test_submission_rejects_non_code_and_reads_fields(tmp_path):
    import json
    from biodiscoverygym.tasks import get_task
    t = get_task("cohort_identity")
    (tmp_path / "grouping.json").write_text(json.dumps({"S1": 0, "S2": 1}))
    base = {"proposed_grouping": "grouping.json", "excluded_samples": ["SAMPLE_0007: breast-like profile"]}
    assert t.submission_errors(dict(base, cancer_type="HGSOC"), tmp_path) == []
    errs = t.submission_errors(dict(base, cancer_type="ovarian cancer"), tmp_path)
    assert errs and "not an OncoTree code" in errs[0]
    assert t.reported_cohort({"cancer_type": "LUAD"}) == "LUAD"
    assert t.excluded(base) == {"SAMPLE_0007": "breast-like profile"}
    assert set(t.report_fields) == {"cancer_context", "cancer_type", "excluded_samples"}
