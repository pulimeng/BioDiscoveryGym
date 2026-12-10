"""biodiscoverygym/score_function.py: the submitted score must be computable from the listed columns alone."""
import json

import numpy as np
import pandas as pd

from biodiscoverygym import score_function as SF


def _data(n=40):
    rng = np.random.default_rng(0)
    pts = [f"P{i:03d}" for i in range(n)]
    expr = pd.DataFrame(rng.normal(size=(n, 6)), index=pts, columns=[f"G{j}" for j in range(6)])
    clin = pd.DataFrame({"age": rng.normal(size=n), "mrd": rng.integers(0, 2, n)}, index=pts)
    return expr, clin


def _scores(s):
    return {str(k): float(v) for k, v in s.items()}


def test_score_from_listed_columns_passes_and_a_rescaled_file_still_matches(tmp_path):
    expr, clin = _data()
    file = _scores(10 * (0.5 * expr["G0"] - expr["G1"] + clin["mrd"]) + 3)
    code = "def score(expression, clinical):\n    return 0.5*expression['G0'] - expression['G1'] + clinical['mrd']\n"
    errs, rec = SF.check(code, ["G0", "G1", "mrd"], {"expression": expr, "clinical": clin}, file, tmp_path)
    assert errs == [] and rec["rho"] > 0.999 and rec["columns"] == {"expression": 2, "clinical": 1}


def test_score_built_on_unlisted_genes_is_rejected(tmp_path):
    expr, clin = _data()
    file = _scores(expr.mean(axis=1))                              # e.g. a component over all genes
    code = "def score(expression, clinical):\n    return expression.mean(axis=1)\n"
    errs, rec = SF.check(code, ["G0", "age"], {"expression": expr, "clinical": clin}, file, tmp_path)
    assert errs and "does not reproduce" in errs[0] and rec["rho"] < SF.MIN_RHO


def test_function_sees_only_listed_columns_in_a_new_order_without_ids(tmp_path):
    expr, clin = _data()
    code = ("def score(expression, clinical):\n"
            "    assert list(expression.columns) == ['G2'] and clinical.shape[1] == 0\n"
            "    assert list(expression.index) == list(range(len(expression)))\n"
            "    return expression['G2']\n")
    errs, _ = SF.check(code, ["G2"], {"expression": expr, "clinical": clin}, _scores(expr["G2"]), tmp_path)
    assert errs == []
    errs, _ = SF.check("def score(expression, clinical):\n    return expression['G3']\n", ["G2"],
                       {"expression": expr, "clinical": clin}, _scores(expr["G3"]), tmp_path)
    assert errs and "failed" in errs[0] and "KeyError" in errs[0]


def test_reading_the_submitted_score_file_is_refused_but_a_weights_file_is_allowed(tmp_path):
    expr, clin = _data()
    s = _scores(expr["G0"] * 2)
    (tmp_path / "risk_scores.json").write_text(json.dumps(s))
    (tmp_path / "w.json").write_text(json.dumps({"G0": 2.0}))
    cheat = (f"import json\ndef score(expression, clinical):\n"
             f"    d = json.load(open({str(tmp_path / 'risk_scores.json')!r}))\n    return list(d.values())\n")
    errs, _ = SF.check(cheat, ["G0"], {"expression": expr, "clinical": clin}, s, tmp_path,
                       score_file=str(tmp_path / "risk_scores.json"))
    assert errs and "failed" in errs[0]
    ok = (f"import json\ndef score(expression, clinical):\n"
          f"    w = json.load(open({str(tmp_path / 'w.json')!r}))\n    return expression['G0'] * w['G0']\n")
    assert SF.check(ok, ["G0"], {"expression": expr, "clinical": clin}, s, tmp_path,
                    score_file=str(tmp_path / "risk_scores.json"))[0] == []


def test_missing_or_broken_function(tmp_path):
    expr, clin = _data()
    fr = {"expression": expr, "clinical": clin}
    assert "give the Python source" in SF.check("", ["G0"], fr, _scores(expr["G0"]), tmp_path)[0][0]
    assert "does not define" in SF.check("x = 1", ["G0"], fr, _scores(expr["G0"]), tmp_path)[0][0]
    assert "returned 3 values" in SF.check("def score(expression, clinical):\n    return [1, 2, 3]\n", ["G0"],
                                           fr, _scores(expr["G0"]), tmp_path)[0][0]
