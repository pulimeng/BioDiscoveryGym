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


def test_many_columns_collapse_to_the_channel():
    big = pd.DataFrame(np.zeros((3, CP.CAP + 1)), columns=[f"G{i}" for i in range(CP.CAP + 1)])
    CP.seed(big, "expression")
    assert CP.sources_of(big) == {("expression", "*")}
    assert CP.sources_of(big[["G1", "G2"]]) == {("expression", "G1"), ("expression", "G2")}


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
