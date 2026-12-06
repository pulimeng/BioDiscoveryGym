"""Column provenance at replay (scripts/audit/colprov.py) and the methods hook that uses it: a column counts
as analysed only when it reaches an analysis function, including columns derived under new names; printing
and transposes never count."""
import sys
from collections import Counter

import numpy as np
import pandas as pd

from scripts.audit import colprov as CP
from scripts.audit import methods as M

CP.install()


def _run(code, ns):
    inputs, log = {}, Counter()
    sys.setprofile(M._hook(log, inputs))
    try:
        exec(compile(code, M.AGENT_FILE, "exec"), ns)
    finally:
        sys.setprofile(None)
    return {k.split(".")[-1]: v for k, v in inputs.items()}, inputs


def _data():
    cl = pd.DataFrame({"MRD": ["Yes", "No", "Yes", "No"], "WBC": [1.0, 5.0, 2.0, 9.0], "Sex": list("MFMF")},
                      index=list("abcd"))
    ex = pd.DataFrame(np.arange(8.0).reshape(4, 2), index=list("abcd"), columns=["G1", "G2"])
    CP.seed(cl, "clinical")
    CP.seed(ex, "expression")
    return {"cl": cl, "ex": ex, "np": np, "pd": pd}


def test_derived_column_keeps_its_source():
    ns = _data()
    code = ("X = pd.DataFrame(index=cl.index)\n"
            "X['mrd'] = (cl['MRD'] == 'Yes').astype(int)\n"
            "X = X.join(ex[['G2']])\n"
            "r = np.corrcoef(X['mrd'].values, X['G2'].values)\n")
    _, raw = _run(code, ns)
    assert CP.sources_of(ns["X"]) == {("clinical", "MRD"), ("expression", "G2")}
    assert set().union(*raw.values()) == {"clinical:MRD", "expression:G2"}
    assert "clinical:Sex" not in set().union(*raw.values())


def test_printing_and_transposes_do_not_count():
    ns = _data()
    _, raw = _run("print(cl.head().T)\nprint(cl.describe())\ns = cl.groupby('Sex').WBC.mean()\nprint(s)\n", ns)
    assert raw == {}


def test_pandas_statistics_count():
    ns = _data()
    _, raw = _run("c = ex.corrwith(cl['WBC'])\n", ns)
    assert set().union(*raw.values()) >= {"expression:G1", "expression:G2", "clinical:WBC"}


def test_wide_frames_keep_every_column_by_name():
    """No cap: a whole-matrix screen and a per-gene loop credit the same genes."""
    n = 1200
    big = pd.DataFrame(np.ones((4, n)), columns=[f"G{i}" for i in range(n)], index=list("abcd"))
    CP.seed(big, "expression")
    assert CP.sources_of(big) == {("expression", f"G{i}") for i in range(n)}
    ns = {"big": big, "np": np}
    _, whole = _run("r = np.corrcoef(big.values.T)\n", ns)
    _, loop = _run("r = [np.corrcoef(big[c].values, big['G0'].values) for c in big.columns]\n", ns)
    assert set().union(*whole.values()) == set().union(*loop.values()) == {f"expression:G{i}" for i in range(n)}


def _objects(code, ns):
    log, obj = Counter(), Counter()
    sys.setprofile(M._hook(log, {}, obj))
    try:
        exec(compile(code, M.AGENT_FILE, "exec"), ns)
    finally:
        sys.setprofile(None)
    return set(obj)


def test_methods_are_credited_to_the_receiving_object():
    """One Cox analysis is one object however many of its methods the agent calls; KFold through a mixin is
    KFold; plain functions are themselves; pandas statistics keep the method."""
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
    from sklearn.model_selection import KFold
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=40), "t": rng.uniform(1, 9, 40), "e": rng.integers(0, 2, 40)})
    ns = {"df": df, "CoxPHFitter": CoxPHFitter, "concordance_index": concordance_index, "KFold": KFold, "np": np}
    code = ("m = CoxPHFitter().fit(df, 't', 'e')\n"
            "h = m.predict_partial_hazard(df)\nlh = m.predict_log_partial_hazard(df)\n"
            "r = m.compute_residuals(df, 'martingale')\n"
            "c = concordance_index(df.t, -h, df.e)\n"
            "for a, b in KFold(2).split(df.values): pass\n"
            "k = df.corr()\n")
    got = _objects(code, ns)
    assert got == {"lifelines.fitters.coxph_fitter.CoxPHFitter", "lifelines.utils.concordance.concordance_index",
                   "sklearn.model_selection._split.KFold", "pandas.core.frame.DataFrame.corr"}, got


def test_generator_resumes_are_not_methods():
    from sklearn.model_selection import KFold
    ns = _data()
    ns["KFold"] = KFold
    log = Counter()
    sys.setprofile(M._hook(log, {}))
    try:
        exec(compile("for a, b in KFold(2).split(ex.values): pass\n", M.AGENT_FILE, "exec"), ns)
    finally:
        sys.setprofile(None)
    names = [M.method_name(n) for n in log if M.is_analysis(n)]
    assert sum(n.endswith("._BaseKFold.split") for n in names) == 0
    assert any(n.endswith("KFold") for n in names)


def test_a_slice_of_a_converted_array_is_not_credited_with_the_whole_frame():
    n = 600
    big = pd.DataFrame(np.ones((4, n)), columns=[f"G{i}" for i in range(n)])
    CP.seed(big, "expression")
    arr = big.values
    assert len(CP.sources_of(arr.T)) == n                  # a whole-owner view: every column
    assert CP.sources_of(arr[:, :5]) in (frozenset(), {("expression", f"G{i}") for i in range(5)})


def test_encoders_that_bypass_finalize_keep_their_sources():
    """get_dummies maps each dummy column to the column it encodes; cut, factorize, cat.codes, to_frame,
    np.where and np.select take their input's sources (the GPT AML smoke run one-hot encoded Risk group)."""
    def cl():
        f = pd.DataFrame({"Risk group": ["Low", "High", "Std", "Low"], "MRD": ["Yes", "No", "Yes", "No"],
                          "WBC": [1.0, 5.0, 2.0, 9.0], "Cyto": list("abac")}, index=list("abcd"))
        CP.seed(f, "clinical")
        return f
    src = lambda o: {c for _, c in CP.sources_of(o)}
    d = pd.get_dummies(cl(), drop_first=True, dtype=float)
    per = CP.STORE.get(d)
    assert per["Risk group_Low"] == {("clinical", "Risk group")} and per["WBC"] == {("clinical", "WBC")}
    assert src(d) == {"Risk group", "MRD", "WBC", "Cyto"}
    assert src(pd.get_dummies(cl()[["MRD"]], prefix={"MRD": "m"})) == {"MRD"}
    assert src(pd.get_dummies(cl()["Cyto"])) == {"Cyto"}
    assert src(pd.cut(cl()["WBC"], 2, labels=False)) == {"WBC"}
    assert src(cl()["Cyto"].astype("category").cat.codes) == {"Cyto"}
    assert src(pd.factorize(cl()["Cyto"])[0]) == src(cl()["Cyto"].factorize()[0]) == {"Cyto"}
    assert src(np.where(cl()["MRD"] == "Yes", 1, 0)) == {"MRD"}
    assert src(np.select([cl()["WBC"] > 2], [1], 0)) == {"WBC"}
    assert src(cl()["WBC"].to_frame("w")) == {"WBC"}
