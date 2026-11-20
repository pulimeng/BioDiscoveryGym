"""Exploration measures from the event log: first use vs first analysed use, coverage, segments."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from biodiscoverygym.exploration import activity, measures  # noqa: E402
from biodiscoverygym.tasks import get_task  # noqa: E402


def rc(step, used, acts):
    return {"kind": "run_code", "step": step, "access": {"used": used}, "activity": acts}


def test_measures():
    ev = [{"kind": "episode_start", "step": 0,
           "config": {"data_available": ["expression", "metadata", "mutation", "cna"]}},
          {"kind": "observation", "step": 1},
          rc(2, ["mutation"], ["look"]),                       # quick look: used, not analysed
          rc(3, ["expression"], ["structure"]),
          rc(4, ["expression", "metadata"], ["outcome"]),
          {"kind": "delivery", "step": 4},
          {"kind": "observation", "step": 5},
          rc(6, ["mutation"], ["compare"]),
          {"kind": "episode_end", "step": 7}]
    m = measures(ev)
    assert m["first_use"] == {"expression": 3, "metadata": 4, "mutation": 2}
    assert m["first_analysed"] == {"expression": 3, "metadata": 4, "mutation": 6}
    assert m["channels_analysed"] == ["expression", "metadata", "mutation"] and m["coverage"] == 0.75
    assert m["analysed_before_first_delivery"] == ["expression", "metadata"]
    assert m["analysed_after_first_delivery"] == ["mutation"]
    assert m["distinct_analyses"] == 4 and 0 < m["saturation_at"] <= 1
    old_run = [{"kind": "episode_start", "config": {}}, {"kind": "run_code", "step": 1}]   # no access record
    assert measures(old_run)["source"] == "none"


def test_activity_ignores_comments():
    T = get_task()
    assert activity("# KMeans later\nprint(1)", T) == ["look"]
    assert activity("from lifelines import CoxPHFitter\nCoxPHFitter()", T) == ["outcome"]
    assert set(activity("KMeans(3); ttest_ind(a, b)", T)) == {"structure", "compare"}
    assert activity("open('data/genesets/msigdb/h.all.v2023.2.Hs.symbols.gmt')", T) == ["reference"]
