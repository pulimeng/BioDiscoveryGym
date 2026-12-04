"""Analysed columns: data columns that went into numpy (models, correlations), not printed or summarised."""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd

from biodiscoverygym import access as A

warnings.filterwarnings("ignore")


def _run(f):
    A.REC.analysed, A.REC.analysed_all, A.REC.active = {}, set(), True
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            f()
    finally:
        A.REC.active = False
    return {k: sorted(v) for k, v in A.REC.analysed.items()}, sorted(A.REC.analysed_all)


def _data():
    rng = np.random.default_rng(0)
    clin = A.tag(pd.DataFrame({"T": rng.exponential(5, 120), "E": rng.integers(0, 2, 120),
                               "A": rng.normal(size=120), "B": rng.normal(size=120)}), "clinical")
    expr = A.tag(pd.DataFrame(rng.normal(size=(20, A.ANALYSED_CAP + 10)),
                              columns=[f"G{i}" for i in range(A.ANALYSED_CAP + 10)]), "expression")
    return clin, expr


def test_model_and_numpy_use_record_columns():
    from lifelines import CoxPHFitter
    clin, _ = _data()
    got, _ = _run(lambda: CoxPHFitter().fit(clin, "T", "E"))
    assert {"A", "B"} <= set(got["clinical"])
    assert _run(lambda: clin.values)[0] == {"clinical": ["A", "B", "E", "T"]}
    assert _run(lambda: np.asarray(clin[["A", "B"]]))[0] == {"clinical": ["A", "B"]}


def test_viewing_is_not_analysing():
    clin, _ = _data()
    assert _run(lambda: print(clin.head())) == ({}, [])
    assert _run(lambda: clin.describe()) == ({}, [])


def test_wide_channel_is_a_flag():
    _, expr = _data()
    assert _run(lambda: expr.values) == ({}, ["expression"])
    assert _run(lambda: expr[["G1", "G2"]].corr())[0] == {"expression": ["G1", "G2"]}
