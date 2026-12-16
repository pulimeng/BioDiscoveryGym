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


def test_decorated_library_functions_are_seen():
    """sklearn's parameter-validation wrapper (adjusted_rand_score, silhouette_score) and lifelines'
    censoring wrapper (fit) run under <locals> names; they are credited to the function they wrap."""
    from lifelines import CoxPHFitter
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    df = pd.DataFrame({"x": X[:, 0], "t": np.abs(X[:, 1]) + 1, "e": (X[:, 2] > 0).astype(int)})
    log, obj = Counter(), Counter()
    sys.setprofile(M._hook(log, {}, obj))
    try:
        exec(compile("a = KMeans(2, n_init=2).fit_predict(X)\nb = KMeans(3, n_init=2).fit_predict(X)\n"
                     "r = adjusted_rand_score(a, b)\ns = silhouette_score(X, a)\nm = CoxPHFitter().fit(df, 't', 'e')\n",
                     M.AGENT_FILE, "exec"),
             {"KMeans": KMeans, "adjusted_rand_score": adjusted_rand_score, "silhouette_score": silhouette_score,
              "CoxPHFitter": CoxPHFitter, "X": X, "df": df})
    finally:
        sys.setprofile(None)
    assert "sklearn.metrics.cluster._supervised.adjusted_rand_score" in log
    assert "lifelines.fitters.coxph_fitter.CoxPHFitter.fit" in log
    assert set(obj) == {"sklearn.cluster._kmeans.KMeans", "sklearn.metrics.cluster._supervised.adjusted_rand_score",
                        "sklearn.metrics.cluster._unsupervised.silhouette_score",
                        "lifelines.fitters.coxph_fitter.CoxPHFitter"}


def test_assigning_columns_keeps_each_columns_source():
    """`X.columns = [...]` relabels in place: each renamed column keeps its own source, in sub-frames and alone
    (found in e2_b1, Sonnet s_aml_s11)."""
    ns = _data()
    code = ("X = pd.DataFrame(index=cl.index)\n"
            "X['MRD'] = (cl['MRD'] == 'Yes').astype(int)\n"
            "X['w'] = cl['WBC']\n"
            "X.columns = ['mrd', 'w']\n"
            "d = X.loc[['a', 'b', 'c']].copy()\n"
            "r = np.corrcoef(d['mrd'].values, d['w'].values)\n")
    _, raw = _run(code, ns)
    assert CP.sources_of(ns["d"]) == {("clinical", "MRD"), ("clinical", "WBC")}
    assert CP.sources_of(ns["X"]["mrd"]) == {("clinical", "MRD")}
    assert set().union(*raw.values()) == {"clinical:MRD", "clinical:WBC"}


def test_to_numeric_keeps_its_source():
    """pd.to_numeric builds a new series without __finalize__ (found in e2_b1: MRD %, WBC)."""
    ns = _data()
    _, raw = _run("X = pd.DataFrame(index=cl.index)\nX['w'] = np.log1p(pd.to_numeric(cl['WBC'], errors='coerce'))\n"
                  "r = np.corrcoef(X['w'].values, ex['G1'].values)\n", ns)
    assert set().union(*raw.values()) == {"clinical:WBC", "expression:G1"}


def test_binary_operators_keep_both_operands():
    # pandas finalizes a + b from a only: a score summed over genes traced to the first gene (2026-12-15)
    ns = _data()
    code = ("s = sum(ex[g] for g in ['G1', 'G2'])\n"
            "w = ex['G1'] * 2 - ex['G2'] / cl['WBC']\n"
            "m = (cl['WBC'] > 3) & (ex['G2'] > 2)\n"
            "f = ex[['G1']] + cl[['WBC']].values\n")
    _run(code, ns)
    assert CP.sources_of(ns["s"]) == {("expression", "G1"), ("expression", "G2")}
    assert CP.sources_of(ns["w"]) == {("expression", "G1"), ("expression", "G2"), ("clinical", "WBC")}
    assert CP.sources_of(ns["m"]) == {("clinical", "WBC"), ("expression", "G2")}
    assert CP.sources_of(ns["f"]) == {("expression", "G1"), ("clinical", "WBC")}


def test_column_statistics_do_not_spread_across_columns():
    ns = _data()
    _run("z = (ex - ex.mean()) / ex.std()\nr = ex.sub(cl['WBC'], axis=0)\n", ns)
    assert CP.STORE.get(ns["z"]) == {"G1": {("expression", "G1")}, "G2": {("expression", "G2")}}
    assert CP.STORE.get(ns["r"])["G1"] == {("expression", "G1"), ("clinical", "WBC")}


def test_a_per_column_statistic_on_a_wide_table_stays_per_column_and_fast():
    """df - df.mean() on a wide table: each column keeps only its own source (labels that are not strings
    take nothing from the statistic, as before), in time linear in the columns (it was columns x sources: 19,562^2
    comparisons per call on the expression matrix; fixed 2026-12-16)."""
    import time
    import numpy as np
    import pandas as pd
    from scripts.audit import colprov as CP
    CP.install()
    n = 8000
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(50, n)), columns=[f"G{i}" for i in range(n - 1)] + [7])
    CP.seed(X, "expression")
    t = time.perf_counter()
    Z = (X - X.mean()) / X.std()
    took = time.perf_counter() - t
    src = CP.STORE.get(Z)
    assert all(src[c] == {("expression", c)} for c in list(X.columns[:200]) + ["G7998"])
    assert src[7] == {("expression", "7")}           # its own (seeded as "7"); the statistic adds nothing to it
    assert took < 5, took
