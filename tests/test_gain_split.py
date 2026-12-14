"""scripts/audit/gain_split.py: the agent's function runs on the listed columns; holding genes constant leaves only
the clinical part of the score."""
import pandas as pd

from scripts.audit.gain_split import _scores


def test_scores_and_genes_held_constant(tmp_path):
    code = "def score(expression, clinical):\n    return expression['G1'] * 2 + clinical['age']\n"
    e = pd.DataFrame({"G1": [1.0, 2.0, 3.0]})
    c = pd.DataFrame({"age": [10.0, 30.0, 20.0]})
    got, err = _scores(code, {"expression": e, "clinical": c}, ["p1", "p2", "p3"], tmp_path)
    assert err is None and got == {"p1": 12.0, "p2": 34.0, "p3": 26.0}
    flat, err = _scores(code, {"expression": e.assign(G1=2.0), "clinical": c}, ["p1", "p2", "p3"], tmp_path)
    assert err is None and flat == {"p1": 14.0, "p2": 34.0, "p3": 24.0}     # ranks now follow age only
    bad, err = _scores("def score(expression, clinical):\n    return expression['G1'] / expression['G1'].std()\n",
                       {"expression": e.assign(G1=2.0), "clinical": c}, ["p1", "p2", "p3"], tmp_path)
    assert bad is None and "non-finite" in err                               # reported, never imputed
