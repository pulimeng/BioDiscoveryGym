"""The variable chain (provenance.chain, access.free_names) and the replay. No API."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def test_free_names_reads_before_assignment_only():
    from biodiscoverygym.access import free_names
    assert free_names("d = x + 1\nprint(d)") == {"x", "print"}
    assert free_names("for c in range(4):\n    d = m[c]\n    print(d)") == {"range", "m", "print"}
    assert free_names("n += 1") == {"n"}
    assert free_names("y = [v * 2 for v in xs]") == {"xs"}
    assert free_names("f = lambda a: a + b") == {"b"}
    assert free_names("def g(p):\n    return p + q\n") == {"q"}
    assert free_names("this is not python(") is None


def test_chain_converts_execution_indices_to_steps_and_keeps_free_names():
    from biodiscoverygym.provenance import chain
    # v3-like: checkpoints take steps 1 and 3, so run_code steps are 2, 4, 5 (execution indices 0, 1, 2)
    ev = [{"kind": "run_code", "step": 2, "access": {"data_vars_loaded": {}}},
          {"kind": "observation", "step": 3},
          {"kind": "run_code", "step": 4, "access": {"data_vars_loaded": {"X": 0, "d": 0}}},
          {"kind": "run_code", "step": 5, "access": {"data_vars_loaded": {"lab": 1}}}]
    assert chain(ev) == {2: {}, 4: {"X": 2, "d": 2}, 5: {"lab": 4}}
    code = {4: "d = 3\nlab = X.mean()", 5: "print(lab)"}
    assert chain(ev, code)[4] == {"X": 2}                       # d is only assigned in call 4
    new = [{"kind": "run_code", "step": 7, "access": {"chain": "step", "data_vars_loaded": {"X": 4}}}]
    assert chain(new) == {7: {"X": 4}}                          # new records: already steps


def test_trace_stores_the_chain_in_steps(tmp_path):
    from biodiscoverygym.trace import EpisodeTrace
    t = EpisodeTrace(tmp_path / "events.jsonl", {}, true_cohort="OV")
    t.run_code(2, "X = expression", "", None, access={"data_vars_loaded": {}})
    t.run_code(4, "print(X)", "", None, access={"data_vars_loaded": {"X": 0}})
    import json
    ev = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    rc = [e for e in ev if e["kind"] == "run_code"]
    assert rc[1]["access"]["data_vars_loaded"] == {"X": 2} and rc[1]["access"]["chain"] == "step"


def test_mutated_names_and_in_place_changes_in_the_chain():
    from biodiscoverygym.access import mutated_names
    from biodiscoverygym.provenance import chain
    assert mutated_names("scores['x'] = 1\nd.update(a)\ndf.fillna(0, inplace=True)\ny = z\nobj.attr = 2") == \
        {"scores", "d", "df", "obj"}
    assert mutated_names("df.fillna(0)\nl = [1].append") == set()
    # call 3 binds scores, call 5 adds a column in place, call 7 uses it: 7 rests on 5 (which rests on 3)
    ev = [{"kind": "run_code", "step": s, "access": {"data_vars_loaded": dv}}
          for s, dv in ((3, {}), (5, {"scores": 0}), (7, {"scores": 0}))]
    code = {3: "scores = expression.mean()", 5: "scores['w'] = 1", 7: "g = scores['w'] > 0"}
    assert chain(ev, code)[7] == {"scores": 5} and chain(ev, code)[5] == {"scores": 3}


def test_free_names_follows_scopes():
    """Found by the path ablation (e1_b1 sonnet55/free/g0_lusc_s123): `{s: .. for s in s}` reads s."""
    from biodiscoverygym.access import free_names
    assert free_names("grp = {s: 1 for s in s}") == {"s"}
    assert free_names("x = x + 1") == {"x"}
    assert free_names("[i for i in r]") == {"r"}
    assert free_names("def g(a):\n    b = a + c\n    return b\ng(1)") == {"c"}


def test_import_lines_keeps_only_imports():
    from biodiscoverygym.replay import import_lines
    assert import_lines("import numpy as np, pandas as pd\nx = 1\nfrom scipy import stats") == \
        "import numpy as np, pandas as pd\nfrom scipy import stats"
    assert import_lines("x = 1") == ""
