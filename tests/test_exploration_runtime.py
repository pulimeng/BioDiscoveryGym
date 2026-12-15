"""Exploration from what ran (scripts/audit/exploration.py): families from module paths, the standard library
left out, plumbing reported apart, effective number not raised by repetition, groupby looks not analysis."""
from collections import Counter

from scripts.audit import exploration as EX


def test_family_from_module_path():
    assert EX.family("lifelines.fitters.coxph_fitter.CoxPHFitter") == "lifelines.fitters"
    assert EX.family("sklearn.metrics.cluster._supervised.adjusted_rand_score") == "sklearn.metrics"
    assert EX.family("pandas.core.frame.DataFrame.corr") == "pandas"
    assert EX.family("joblib.numpy_pickle.dump") == "joblib"
    for stdlib in ("posix.listdir", "time.time", "random.SystemRandom", "_pickle.dump", "collections.Counter"):
        assert EX.family(stdlib) is None


def test_effective_number_is_not_raised_by_repetition():
    assert EX.effective(Counter({"a": 10, "b": 1})) < 1.5
    assert EX.effective(Counter({"a": 5, "b": 5})) == 2.0
    assert EX.effective(Counter()) == 0.0


def test_measures_from_events_and_methods():
    ev = [{"kind": "episode_start", "config": {"data_available": ["expression", "clinical"]}},
          {"kind": "run_code", "step": 1, "access": {"used": ["clinical"]}},
          {"kind": "run_code", "step": 2, "access": {"used": ["clinical", "expression"]}},
          {"kind": "delivery", "step": 2},
          {"kind": "run_code", "step": 3, "access": {"used": ["expression"]}}]
    meth = {"ok": True,
            "analysed": {"2": ["clinical:Age"], "3": ["expression:TP53"]},
            "objects": {"2": {"lifelines.fitters.coxph_fitter.CoxPHFitter": 1,
                              "sklearn.preprocessing._data.StandardScaler": 1},
                        "3": {"scipy.stats._stats_py.spearmanr": 1, "time.time": 2}},
            "inputs": {"2": {"lifelines.fitters.coxph_fitter.CoxPHFitter.fit": ["clinical:Age"]},
                       "3": {"scipy.stats._stats_py.spearmanr": ["expression:TP53"]}}}
    r = EX.measures(ev, meth)
    assert r["first_use"] == {"clinical": 1, "expression": 2}
    assert r["first_analysed"] == {"clinical": 2, "expression": 3}
    assert r["coverage"] == 1.0
    assert r["analysed_before_first_delivery"] == ["clinical"]
    assert r["analysed_after_first_delivery"] == ["expression"]
    assert r["families"] == {"lifelines.fitters": 1, "scipy.stats": 1, "sklearn.preprocessing": 1}
    assert r["n_families_excl_plumbing"] == 2 and r["effective_families_excl_plumbing"] == 2.0
    assert r["distinct_analyses"] == 2                       # (lifelines.fitters, clinical), (scipy.stats, expression)
    assert r["saturation_at"] == 1.0                         # the second pair appears at code call 3 of 3
    assert r["unresolved_analysis_calls"] == []


def test_pairs_come_from_each_methods_own_inputs():
    """Review case: two methods on two channels in one call make two pairs, not four; an analysis call with no
    tracked inputs (a NumPy screen) is unresolved, not zero."""
    ev = [{"kind": "episode_start", "config": {"data_available": ["expression", "clinical"]}},
          {"kind": "run_code", "step": 1, "access": {"used": ["clinical", "expression"]}},
          {"kind": "run_code", "step": 2, "access": {"used": ["expression"]}}]
    meth = {"ok": True, "analysed": {"1": ["clinical:Age", "expression:TP53"]},
            "objects": {"1": {"lifelines.fitters.coxph_fitter.CoxPHFitter": 1, "scipy.stats._stats_py.spearmanr": 1},
                        "2": {"scipy.optimize._minimize.minimize": 1}},
            "inputs": {"1": {"lifelines.fitters.coxph_fitter.CoxPHFitter.fit": ["clinical:Age"],
                             "scipy.stats._stats_py.spearmanr": ["expression:TP53"]}}}
    r = EX.measures(ev, meth)
    assert r["distinct_analyses"] == 2
    assert r["unresolved_analysis_calls"] == [2]


def test_gpt_hidden_seed7_numpy_screen_is_unresolved_not_zero():
    """Recorded case: GPT 6.1 Sol, names hidden, seed 7 ranked every gene in a NumPy array from call 3; the first
    version credited no expression analysis. Its analysis calls must now read as unresolved."""
    import json
    import pytest
    from pathlib import Path
    d = Path(__file__).parent.parent / "results/_archive/e2_free_pilots_2026-12-15/e2_free_hidden_vs_visible/gpt61sol/free/h_aml_s7"
    if not (d / "methods.json").exists():
        pytest.skip("recorded episode not present")
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    r = EX.measures(ev, json.loads((d / "methods.json").read_text()))
    assert 4 in r["unresolved_analysis_calls"]          # call 4: score tests on every standardised gene
