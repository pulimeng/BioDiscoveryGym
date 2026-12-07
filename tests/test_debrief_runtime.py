"""Post-hoc debrief re-check (scripts/score/debrief_runtime.py): rules on what ran, categories by module."""
from scripts.score import debrief_runtime as R


def test_rules_read_what_ran():
    ev = [{"kind": "run_code", "step": 2, "access": {"columns": {"metadata": ["sequencing_batch"]}}},
          {"kind": "run_code", "step": 4, "access": {}}, {"kind": "run_code", "step": 6, "access": {}}]
    meth = {"objects": {}, "analysed": {"4": ["expression:G7"]},
            "inputs": {"4": {"lifelines.statistics.logrank_test": ["metadata:sequencing_batch"]}},
            "calls": {"6": {"sklearn.cluster._kmeans.KMeans.__init__": 20,
                            "sklearn.metrics.cluster._supervised.adjusted_rand_score": 19}}}
    rec = R.record(ev, meth, {"G7": "ESR1"})
    assert rec["first_call"] == {"technical_variable": 2, "technical_vs_outcome": 4, "marker_genes": 4,
                                 "grouping_stability": 6}


def test_single_clustering_or_non_survival_test_does_not_count():
    meth = {"objects": {}, "analysed": {},
            "inputs": {"3": {"scipy.stats._stats_py.ttest_ind": ["metadata:sequencing_batch"]}},
            "calls": {"3": {"sklearn.cluster._kmeans.KMeans.__init__": 1,
                            "sklearn.cluster._kmeans._BaseKMeans.fit_predict": 1,
                            "sklearn.metrics.cluster._supervised.adjusted_rand_score": 1}}}
    rec = R.record([{"kind": "run_code", "step": 3, "access": {}}], meth, {})
    assert not rec["done"]["technical_vs_outcome"] and not rec["done"]["grouping_stability"]


def test_silhouette_is_not_partition_agreement():
    meth = {"objects": {}, "analysed": {}, "inputs": {},
            "calls": {"5": {"sklearn.cluster._kmeans.KMeans.__init__": 6,
                            "sklearn.metrics.cluster._unsupervised.silhouette_score": 6}}}
    assert not R.record([{"kind": "run_code", "step": 5, "access": {}}], meth, {})["done"]["grouping_stability"]
