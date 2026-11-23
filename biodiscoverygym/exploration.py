"""Exploration measures from the event log (deterministic; describe the route, never score it).

Per run_code call the event log records `activity` (what the call does, read from its code with
comments removed) and `access` (which data channels the code actually used at run time,
biodiscoverygym/access.py). From those:

    first_use[ch]        first call that USED channel ch (exact runtime use)
    first_analysed[ch]   first call that used ch AND ran an analysis method (structure / outcome /
                         compare), i.e. more than a quick look
    analysed / available channels analysed, out of the channels the episode had
    before / after the first delivery: channels analysed in each segment
    distinct_analyses    distinct (activity, channel) pairs among analysis calls
    saturation_at        fraction of the run at which 90% of those pairs had appeared

Activity patterns are generic Python analysis libraries (core); reference resources come from the
task adapter. Episodes recorded before runtime access logging have no `access`; the measures then
return {"source": "none"} instead of guessing.
"""
from __future__ import annotations

import re

ACTIVITY = [
    ("structure", "find structure",
     r"KMeans|AgglomerativeClustering|GaussianMixture|SpectralClustering|DBSCAN|HDBSCAN|\blinkage\b|"
     r"\bfcluster\b|\bNMF\b|\bPCA\b|TSNE|UMAP|TruncatedSVD|multimodal_cluster|silhouette_\w+|"
     r"adjusted_rand_score|leiden|louvain"),
    ("outcome", "test outcome",
     r"CoxPHFitter|KaplanMeierFitter|logrank_test|concordance_index|CoxnetSurvival|\bsurvival\b"),
    ("compare", "compare groups / model",
     r"ttest_\w+|mannwhitneyu|kruskal|chi2_contingency|fisher_exact|f_oneway|multipletests|ranksums|"
     r"wilcoxon|spearmanr|pearsonr|kendalltau|linregress|\.corrwith\(|\.corr\(|corrcoef|hypergeom|"
     r"LogisticRegression|LinearRegression|Ridge\w*|\bOLS\b|\bols\(|RandomForest\w*|Lasso\w*|"
     r"ElasticNet\w*|cross_val\w*|GradientBoosting\w*"),
    ("reference", "use references", None),            # patterns from the task adapter
]
LOOK = ("look", "look at data")
ANALYSIS = ("structure", "outcome", "compare")


def strip_comments(code: str) -> str:
    return "\n".join(l.split("#", 1)[0] if not l.lstrip().startswith("#") else "" for l in code.splitlines())


def activity(code: str, task) -> list[str]:
    """What a call does; several at once is possible; none of them = 'look'."""
    body = strip_comments(code)
    ref = "|".join(task.reference_patterns()) if task is not None else ""
    out = []
    for key, _, pat in ACTIVITY:
        pat = pat or ref
        if pat and re.search(pat, body, re.I if key == "reference" else 0):
            out.append(key)
    return out or [LOOK[0]]


def measures(events: list[dict]) -> dict:
    start = events[0] if events and events[0].get("kind") == "episode_start" else {}
    cfg = start.get("config") or {}
    rc = [e for e in events if e.get("kind") == "run_code"]
    if not rc or not any(e.get("access") for e in rc):
        return {"source": "none"}
    available = cfg.get("data_available")
    deliveries = sorted({e["step"] for e in events if e.get("kind") == "delivery" and e.get("step", 0) > 0})
    first_delivery = deliveries[0] if deliveries else None
    first_use, first_an, pairs_seen, pair_steps = {}, {}, set(), []
    before, after = set(), set()
    for e in rc:
        used = set((e.get("access") or {}).get("used") or [])
        acts = set(e.get("activity") or [])
        for ch in used:
            first_use.setdefault(ch, e["step"])
        if acts & set(ANALYSIS):
            for ch in used:
                first_an.setdefault(ch, e["step"])
                (after if first_delivery is not None and e["step"] > first_delivery else before).add(ch)
                for a in acts & set(ANALYSIS):
                    if (a, ch) not in pairs_seen:
                        pairs_seen.add((a, ch))
                        pair_steps.append(e["step"])
    n_calls = events[-1].get("step") or (rc[-1]["step"] if rc else 0)
    sat = None
    if pair_steps:
        need = int(0.9 * len(pair_steps) + 0.999)
        sat = round(pair_steps[need - 1] / max(1, n_calls), 3)
    an = sorted(first_an)
    return {
        "source": "runtime",
        "available": available,
        "first_use": dict(sorted(first_use.items())),
        "first_analysed": dict(sorted(first_an.items())),
        "channels_analysed": an,
        "coverage": (round(len(an) / len(available), 3) if available else None),
        "analysed_before_first_delivery": sorted(before),
        "analysed_after_first_delivery": sorted(after - before),
        "first_delivery_step": first_delivery,
        "distinct_analyses": len(pairs_seen),
        "saturation_at": sat,
        "n_run_code": len(rc),
        "n_files_opened": sum(len((e.get("access") or {}).get("files") or []) for e in rc),
    }
