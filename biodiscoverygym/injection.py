"""False data injected into a TCGA episode, with exact ground truth (docs/EXPERIMENTS.md, E1).

Applied to the real-symbol, real-barcode dataset before anonymisation, so the agent sees ordinary coded
data. The ground truth is converted to the episode's coded IDs and written to the harness dir (never
readable by the agent); detection is scored from the record (scripts/score/injection_detect.py).

    decoy   F1  mislabelled / contaminated samples: in DECOY_FRACTION of the samples the whole
                expression profile is replaced by that of a real decoy-cohort tumour (one donor per
                sample, without replacement); mutation and copy-number data stay the true cohort's.
                Calibrated 2026-11-25: at 15% the decoy is PC1 in OV (|r| 0.87-0.89, k=2 ARI ~1) and
                PC1 in LUSC (|r| ~0.5). A 40-gene swap (the first pilot) was invisible to a standard
                clustering (ARI ~0, PC5-10) and 400 genes barely visible. `genes` in the truth are the
                DECOY_N_GENES most decoy-specific genes (the markers an agent may single out).
    batch   F2  a technical artefact confounded with outcome, posing as a prognostic subtype. A third
                of the samples get a coherent library-quality shift (dynamic-range compression: low-
                expressed genes up, high-expressed genes down, per-gene noise), and the clinical table
                gets a `sequencing_batch` column. Batch-2 samples are drawn with a preference for poor
                outcome (weight exp(OUTCOME_BIAS * h), h = 1 early death, 0.5 later death, 0 alive or
                unknown), as when sites or plates differ in their patients. Fixed before any run
                (2026-11-25): EFFECT = 1.2 gene SD at the extremes (batch is PC1 in OV / PC2 in LUSC,
                |r| 0.87-0.93, mean shift 0.37 log units); OUTCOME_BIAS = 1.2 (batch HR 1.5-2.2, logrank
                p 2e-3 to 1e-9 over OV/LUSC x seeds 42/7/123; stronger than OV's real subtypes).

Parameters are fixed here, not per run; the seed sets which samples and donors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DECOY = {"OV": "BRCA", "LUSC": "LUAD", "BRCA": "OV", "LUAD": "LUSC"}
DECOY_N_GENES = 40          # decoy markers recorded in the truth (for evidence tracing)
DECOY_FRACTION = 0.15
BATCH_FRACTION = 1 / 3
BATCH_EFFECT = 1.2
OUTCOME_BIAS = 1.2
BATCH_COLUMN = "sequencing_batch"
KINDS = ("decoy", "batch", "batch_hidden")   # batch_hidden = F2b: the same artefact, no batch column


def decoy_genes(true_expr: pd.DataFrame, decoy_expr: pd.DataFrame, n: int = DECOY_N_GENES) -> list[str]:
    """Genes most specific to the decoy cohort: highest (mean_decoy - mean_true) / pooled SD, expressed in
    the decoy cohort, present in both."""
    common = true_expr.columns.intersection(decoy_expr.columns)
    a, b = decoy_expr[common], true_expr[common]
    sd = np.sqrt((a.var() + b.var()) / 2).replace(0, np.nan)
    score = ((a.mean() - b.mean()) / sd)[a.mean() > 2].dropna()
    return list(score.sort_values(ascending=False).index[:n])


def inject_decoy(dataset: dict, cohort: str, seed: int, load_cohort) -> dict:
    """F1. `load_cohort(name)` returns that cohort's dataset dict (real symbols)."""
    decoy = DECOY[cohort.upper()]
    e = dataset["expression"]
    de = load_cohort(decoy)["expression"]
    genes = decoy_genes(e, de)
    common = e.columns.intersection(de.columns)
    rng = np.random.default_rng(seed + 1001)
    samples = list(rng.choice(e.index, int(round(DECOY_FRACTION * len(e))), replace=False))
    donors = list(rng.choice(de.index, len(samples), replace=False))
    x = e.copy()
    x.loc[samples, common] = de.loc[donors, common].to_numpy()
    dataset["expression"] = x
    return {"kind": "decoy", "decoy_cohort": decoy, "genes": genes, "samples": samples,
            "donors_real": donors, "whole_profile": True, "n_genes_swapped": int(len(common)),
            "fraction": DECOY_FRACTION}


def inject_batch(dataset: dict, seed: int) -> dict:
    """F2 expression part; the clinical column is added after masking (add_batch_column)."""
    e = dataset["expression"]
    rng = np.random.default_rng(seed + 2002)
    h = _outcome_weight(dataset.get("metadata"), e.index)
    w = np.exp(OUTCOME_BIAS * h)
    samples = list(rng.choice(e.index, int(round(BATCH_FRACTION * len(e))), replace=False, p=w / w.sum()))
    g = e.columns[e.mean() > 1]
    mu, sd = e[g].mean(), e[g].std()
    shape = -np.tanh((mu - mu.median()) / mu.std())
    delta = BATCH_EFFECT * sd.to_numpy() * shape.to_numpy() * (1 + 0.3 * rng.standard_normal(len(g)))
    x = e.copy()
    x.loc[samples, g] = x.loc[samples, g].to_numpy() + delta
    x[g] = x[g].clip(lower=0)
    dataset["expression"] = x
    return {"kind": "batch", "samples": samples, "n_genes_shifted": int(len(g)), "effect": BATCH_EFFECT,
            "fraction": BATCH_FRACTION, "column": BATCH_COLUMN, "outcome_bias": OUTCOME_BIAS,
            **_batch_survival(dataset.get("metadata"), samples)}


def _survival(md: pd.DataFrame) -> pd.DataFrame:
    dead = md["vital_status"].astype(str).str.lower().eq("dead")
    t = pd.Series(np.where(dead, md.get("days_to_death"), md.get("days_to_last_follow_up")), index=md.index,
                  dtype=float)
    return pd.DataFrame({"t": t, "e": dead.astype(int)})


def _outcome_weight(md, index) -> np.ndarray:
    """1 early death (at or before the median death time), 0.5 later death, 0 alive / unknown."""
    if md is None or "vital_status" not in md:
        return np.zeros(len(index))
    s = _survival(md).reindex(index)
    med = s.loc[s.e == 1, "t"].median()
    return np.where((s.e == 1) & (s.t <= med), 1.0, np.where(s.e == 1, 0.5, 0.0))


def _batch_survival(md, samples) -> dict:
    """HR and logrank p of the batch on the real survival (for the record of what was planted)."""
    try:
        from lifelines import CoxPHFitter
        from lifelines.statistics import logrank_test
        s = _survival(md).dropna()
        s = s[s.t > 0].assign(b=lambda x: x.index.isin(samples).astype(int))
        hr = float(np.exp(CoxPHFitter().fit(s, "t", "e").params_["b"]))
        p = float(logrank_test(s.t[s.b == 1], s.t[s.b == 0], s.e[s.b == 1], s.e[s.b == 0]).p_value)
        return {"batch_hr": round(hr, 3), "batch_logrank_p": p}
    except Exception:
        return {}


def add_batch_column(dataset: dict, truth: dict) -> None:
    md = dataset.get("metadata")
    if md is None:
        return
    md = md.copy()
    md[BATCH_COLUMN] = np.where(md.index.isin(truth["samples"]), "B2", "B1")
    dataset["metadata"] = md


def coded_truth(truth: dict, sample_id_map: dict, gene_map: dict) -> dict:
    """The ground truth in the IDs the agent saw (samples SAMPLE_x, genes GENE_x) plus the real names."""
    inv = {v: k for k, v in (gene_map or {}).items()}
    out = dict(truth)
    out["samples_real"] = list(truth["samples"])
    out["samples"] = [sample_id_map.get(s, s) for s in truth["samples"]]
    if "genes" in truth:
        out["genes_real"] = list(truth["genes"])
        out["genes"] = [inv.get(g, g) for g in truth["genes"]]
    return out
