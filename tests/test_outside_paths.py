"""A submitted result path outside the agent's output dir is rejected (not mapped to a file of the
same name inside it), for every task; inside paths are accepted, bare or with output_dir prefixed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def test_outside_paths_rejected(tmp_path):
    from biodiscoverygym import protocol as P
    from biodiscoverygym.provenance import result_files
    from biodiscoverygym.tasks import get_task
    out = tmp_path / "ep"
    out.mkdir()
    (out / "grouping.json").write_text(json.dumps({"S1": 0, "S2": 1}))
    (out / "risk_scores.json").write_text(json.dumps({"P1": 0.1, "P2": 0.5}))
    (out / "predictions.json").write_text(json.dumps({"L1": 0.1, "L2": 0.5}))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for f in ("grouping.json", "risk_scores.json", "predictions.json"):
        (elsewhere / f).write_text((out / f).read_text())

    # inside: bare name and full path both accepted
    assert P.grouping_error("grouping.json", out) == []
    assert P.grouping_error(str(out / "grouping.json"), out) == []
    # outside: a real file elsewhere, and a made-up /tmp path whose name exists inside -> rejected
    for bad in (str(elsewhere / "grouping.json"), "/tmp/outputs/grouping.json", "../elsewhere/grouping.json"):
        errs = P.grouping_error(bad, out)
        assert errs and "outside your output directory" in errs[0], bad

    aml, dep = get_task("aml_relapse"), get_task("depmap_dependency")
    e = aml.submission_errors({"risk_scores": "/tmp/outputs/risk_scores.json"}, out)
    assert e and "outside your output directory" in e[0]
    e = dep.submission_errors({"dependency_gene": "X", "predictions": "/tmp/outputs/predictions.json"}, out)
    assert any("outside your output directory" in x for x in e)

    # the live recorder hashes only what the harness would read
    assert result_files({"proposed_grouping": "/tmp/outputs/grouping.json"}, out) == {}
    assert set(result_files({"proposed_grouping": "grouping.json"}, out)) == {"proposed_grouping"}
