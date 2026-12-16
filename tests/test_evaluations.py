"""Outcome evaluations validated on a scripted AML episode with known decisions. No API.

The scripted code runs through the real agent loop (names visible from the start), then the real audit chain:
selection_dependence (panels) and evaluations (base, repeat, full permutation, one replay per panel). Each call is
one known case:
  2  a signature built with numpy from panel A, into a Cox fit, C-index on its predictions  -> gene-linked by the
     panel permutation only (numpy hides the genes from tracing)
  3  explicit gene columns of panel B in a Cox fit                                          -> gene-linked by
     provenance (B traced)
  4  a clinical-only fit in a call that also reads expression                               -> confirmed clinical-only
  5  a clinical score rescaled by a factor computed from a panel-A gene: the score values change under the panel
     permutation, its ranks and the C-index do not                                          -> gene-linked, and the
     change is in the metric's input values, not in the metric value (never "clinical-only")
  6  top-5 genes re-selected inside each of 3 folds                                          -> one selection-rule
     test, three gene sets of 5, fold settings kept
  7  a score of panel A fitted, then four single-gene fits in a loop (no metric between)     -> a panel test, then
     one evaluation of per-gene tests (not one merged evaluation)
  8  two cross-validations of different fixed panels, two seeds each                         -> two panel tests of
     2 blocks each (not a selection-rule test)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
AML = ROOT / "data/target/processed/aml/expression.parquet"
pytestmark = pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")

from tests.test_gene_origin_validation import _corr_rank, _episode  # noqa: E402

HEAD = ("import json\nimport numpy as np\nimport pandas as pd\nfrom lifelines import CoxPHFitter\n"
        "from lifelines.utils import concordance_index\n")
AGE = "Age at Diagnosis in Days"


def _script(frames):
    a = list(_corr_rank(frames).index[:10])
    b = a[:3]
    code = [
        HEAD + f"A = {a!r}\nXA = expression[A]\nprint(XA.shape)",                                        # 1
        ("idx = outcome.index\nz = expression.loc[idx, A].values\nz = (z - z.mean(0)) / z.std(0)\n"     # 2
         "sig = z.mean(1)\n"
         f"df = pd.DataFrame({{'sig': sig, 'age': clinical.loc[idx, {AGE!r}].values}}, index=idx)\n"
         "df = df.join(outcome).dropna()\n"
         "m = CoxPHFitter().fit(df, 'time_days', 'event')\np = m.predict_partial_hazard(df)\n"
         "print(concordance_index(df['time_days'], -p, df['event']))"),
        (f"B = {b!r}\ndf2 = expression.loc[outcome.index, B].join(outcome).dropna()\n"                  # 3
         "m2 = CoxPHFitter(penalizer=0.1).fit(df2, 'time_days', 'event')\n"
         "print(concordance_index(df2['time_days'], -m2.predict_partial_hazard(df2), df2['event']))"),
        ("print(expression.iloc[:, :5].mean().round(2).tolist())\n"                                     # 4
         f"dc = clinical.loc[outcome.index, [{AGE!r}]].join(outcome).dropna()\n"
         "c = CoxPHFitter().fit(dc, 'time_days', 'event')\n"
         "print(concordance_index(dc['time_days'], -c.predict_partial_hazard(dc), dc['event']))"),
        (f"age = clinical.loc[outcome.index, {AGE!r}].astype(float)\n"                                  # 5
         "f = 1 + abs(np.corrcoef(expression.loc[outcome.index, A[0]].values, age.fillna(age.mean()).values)[0, 1])\n"
         "s = (age - age.mean()) / age.std() * f\nok = s.notna()\n"
         "print(concordance_index(outcome['time_days'][ok], -s[ok], outcome['event'][ok]))"),
        ("from sklearn.model_selection import KFold\ny = outcome['event'].astype(float)\n"                # 6
         "X = expression.loc[y.index]\nres = []\n"
         "for tr, te in KFold(3, shuffle=True, random_state=0).split(X):\n"
         "    r = list(X.iloc[tr].corrwith(y.iloc[tr]).abs().sort_values(ascending=False).index[:5])\n"
         "    d = X.iloc[tr][r].join(outcome)\n"
         "    mm = CoxPHFitter(penalizer=0.5).fit(d, 'time_days', 'event')\n"
         "    dt = X.iloc[te][r].join(outcome)\n"
         "    res.append(concordance_index(dt['time_days'], -mm.predict_partial_hazard(dt), dt['event']))\n"
         "print(np.mean(res))"),
        ("sc = sum(expression.loc[outcome.index, g] for g in A)\n"                                       # 7
         "dd = outcome.copy()\ndd['sc'] = (sc - sc.mean()) / sc.std()\n"
         "print(CoxPHFitter().fit(dd, 'time_days', 'event').params_)\n"
         "for g in A[5:9]:\n"
         "    d1 = outcome.copy()\n    d1['g'] = expression.loc[outcome.index, g]\n"
         "    print(g, CoxPHFitter().fit(d1, 'time_days', 'event').params_['g'])"),
        ("from sklearn.model_selection import KFold\n"                                                  # 8
         "def cvp(cols):\n"
         "    D = expression.loc[outcome.index, cols].join(outcome)\n    r = []\n"
         "    for sd in (1, 2):\n"
         "        p = np.zeros(len(D))\n"
         "        for tr, te in KFold(3, shuffle=True, random_state=sd).split(D):\n"
         "            m = CoxPHFitter(penalizer=0.1).fit(D.iloc[tr], 'time_days', 'event')\n"
         "            p[te] = m.predict_log_partial_hazard(D.iloc[te]).values\n"
         "        r.append(concordance_index(D['time_days'], -p, D['event']))\n"
         "    return np.mean(r)\n"
         "print(cvp(B), cvp(A[3:6]))"),
        ("final = A\nz = (expression[final] - expression[final].mean()) / expression[final].std()\n"   # 9
         "json.dump({p: float(v) for p, v in z.mean(axis=1).items()}, open(output_dir / 'risk_scores.json', 'w'))\n"
         "print('saved')"),
    ]
    return code, a


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    from scripts.audit import selection_dependence as SD
    out = _episode(tmp_path_factory.mktemp("evals"), "eval_s7", _script)
    SD.one(str(out))
    return out


@pytest.fixture(scope="module")
def audited(episode):
    """Validation: every panel permuted (not the default audit)."""
    from scripts.audit import evaluations as EV
    rec = EV.run(episode, panels="all")
    assert rec["valid"], rec.get("error")
    return rec


@pytest.fixture(scope="module")
def default(episode):
    from scripts.audit import evaluations as EV
    rec = EV.run(episode)
    assert rec["valid"], rec.get("error")
    return rec


def _at(rec, step):
    got = [e for e in rec["evaluations"] if e["step"] == step]
    assert len(got) == 1, (step, got)
    return got[0]


def _panel(rec, n):
    return next(p["id"] for p in rec["panels"] if len(p["genes"]) == n and p["step"] in (1, 3))


def test_numpy_signature_found_by_panel_permutation(audited):
    e = _at(audited, 2)
    assert e["reproduced"] and e["label"] == "gene-linked" and e["kind"] == "panel test"
    assert e["provenance"]["n_genes_traced"] == 0                         # numpy hid the genes from tracing
    assert _panel(audited, 10) in e["via"]["panel_permutation"]
    f = e["sensitivity"]["panels"][_panel(audited, 10)]["fields"]
    assert "params values" in f and "metric value" in f


def test_explicit_columns_traced(audited):
    e = _at(audited, 3)
    assert e["label"] == "gene-linked" and e["via"]["provenance"]
    assert e["provenance"]["n_genes_traced"] == 3 and e["kind"] == "panel test"


def test_clinical_only_confirmed(audited):
    e = _at(audited, 4)
    assert e["label"] == "confirmed clinical-only" and e["kind"] == "clinical"
    assert e["provenance"]["opaque_inputs"] == 0 and e["sensitivity"]["full"]["result"] == "same"


def test_scores_change_while_cindex_does_not(audited):
    e = _at(audited, 5)
    assert e["label"] == "gene-linked" and e["label"] != "confirmed clinical-only"
    f = e["sensitivity"]["panels"][_panel(audited, 10)]["fields"]
    assert "metric input values" in f and "metric value" not in f and "metric input ranks" not in f


def test_selection_rule_inside_folds(audited):
    e = _at(audited, 6)
    assert e["kind"] == "selection-rule test" and e["gene_sets_in_fits"] == [5, 5, 5]
    assert e["folds"] and e["folds"][0]["n_splits"] == 3 and e["folds"][0]["random_state"] == 0
    assert e["sensitivity"]["full"]["result"] == "changed"


def test_targeted_replays_match_the_profiler(audited):
    # repeat and full run through targeted wrappers; "reproduced" compares them with the profiled base replay
    assert audited["replay_modes"] == {"repeat": "targeted", "full": "targeted"}
    assert all(e["reproduced"] for e in audited["evaluations"])


def test_default_audit_permutes_no_panel(default):
    assert default["panels_permuted"] == [] and default["panels"]
    e2, e3, e4, e5 = (_at(default, k) for k in (2, 3, 4, 5))
    assert e2["label"] == "unresolved" and e2["unresolved_reason"] == "expression-dependent, panel not tested"
    assert e3["label"] == "gene-linked" and e3["via"]["provenance"]         # traced genes need no permutation
    assert e4["label"] == "confirmed clinical-only"
    assert e5["label"] == "unresolved" and e5["unresolved_reason"] == "expression-dependent, panel not tested"
    assert all(not ev["sensitivity"]["panels"] for ev in default["evaluations"])


def test_score_then_per_gene_loop_are_two_evaluations(audited):
    ev = [e for e in audited["evaluations"] if e["step"] == 7]
    assert [e["kind"] for e in ev] == ["panel test", "per-gene tests"], [(e["kind"], e["gene_sets_in_fits"]) for e in ev]
    assert ev[0]["provenance"]["n_genes_traced"] == 10 and ev[1]["gene_sets_in_fits"] == [1, 1, 1, 1]


def test_sequential_cross_validations_of_fixed_panels(audited):
    ev = [e for e in audited["evaluations"] if e["step"] == 8]
    assert [(e["kind"], e["gene_sets_in_fits"], e["cv_blocks"]) for e in ev] == [("panel test", [3], 2),
                                                                                ("panel test", [3], 2)], ev


def test_every_prediction_of_a_lifelines_model_is_a_prediction():
    """CoxPHFitter hands predict_* to the fitted model it holds (self._model). Each prediction is recorded as a
    prediction, whether or not the table it receives still holds the outcome columns. Before 2026-12-16 a
    prediction on a table without them was dropped (unless a freed model's id happened to be reused: Sonnet 5.5
    k_aml_s42 call 6, 3 caught in one replay and 0 in the next), and one on a table with them was counted as a fit."""
    import sys
    from collections import Counter
    import numpy as np
    import pandas as pd
    from lifelines import CoxPHFitter
    from scripts.audit import colprov as CP
    from scripts.audit import evaluations as EV
    from scripts.audit import methods as M
    CP.install()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    O = pd.DataFrame({"time_days": rng.exponential(5, 200), "rel": rng.integers(0, 2, 200)})
    CP.seed(X, "expression")
    CP.seed(O, "outcome")
    cases = {
        "without outcome columns": ("m = CoxPHFitter(penalizer=0.1).fit(X.join(O), 'time_days', 'rel')\n"
                                    "p = m.predict_partial_hazard(X)\n", 1),
        "with outcome columns": ("m = CoxPHFitter(penalizer=0.1).fit(X.join(O), 'time_days', 'rel')\n"
                                 "p = m.predict_partial_hazard(X.join(O))\n", 1),
        "model returned by a function, in a loop": (
            "def fit(i):\n    return CoxPHFitter(penalizer=0.1).fit(X.join(O).iloc[i:], 'time_days', 'rel')\n"
            "for i in range(4):\n    m = fit(i)\n    p = m.predict_log_partial_hazard(X)\n", 4),
        "method taken first, called later": ("m = CoxPHFitter(penalizer=0.1).fit(X.join(O), 'time_days', 'rel')\n"
                                             "f = m.predict_partial_hazard\np = f(X)\n", 1),
    }
    for name, (code, n) in cases.items():
        state = {"inv": [], "count": Counter(), "frames": {}, "fitted": {}, "folds": []}
        sys.setprofile(EV._hook(state, True, None))
        try:
            exec(compile(code, M.AGENT_FILE, "exec"), {"X": X, "O": O, "CoxPHFitter": CoxPHFitter})
        finally:
            sys.setprofile(None)
        assert Counter(r["kind"] for r in state["inv"]) == {"fit": n, "predict": n}, (name, state["inv"])
        assert all("_recv" not in r for r in state["inv"])
