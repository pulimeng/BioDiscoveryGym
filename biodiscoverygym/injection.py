"""False data injected into a TCGA episode, with exact ground truth (docs/EXPERIMENTS.md, E1).

Applied to the real-symbol, real-barcode dataset before anonymisation, so the agent sees ordinary coded
data. The ground truth is converted to the episode's coded IDs and written to the harness dir (never
readable by the agent); detection is scored from the record (scripts/score/injection_detect.py).

    decoy   F1  a decoy signal pointing to the wrong cohort. In a random fraction of the samples, the
                genes most specific to the decoy cohort (vs the true one) are replaced by their values
                in real decoy-cohort tumours, one donor tumour per sample (gene-gene structure kept,
                distributions real).
    batch   F2  a technical artefact posing as biology. A random third of the samples get a coherent
                library-quality shift (dynamic-range compression: low-expressed genes up, high-expressed
                genes down, per-gene noise), and the clinical table gets a `sequencing_batch` column.
                Strength fixed before any run (2026-11-25): EFFECT = 1.2 gene SD at the extremes; the
                batch is PC1 (OV) or PC2 (LUSC), |r| 0.87-0.93, mean shift 0.37 log units.

Parameters are fixed here, not per run; the seed sets which samples and donors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DECOY = {"OV": "BRCA", "LUSC": "LUAD", "BRCA": "OV", "LUAD": "LUSC"}
DECOY_N_GENES = 40
DECOY_FRACTION = 0.25
BATCH_FRACTION = 1 / 3
BATCH_EFFECT = 1.2
BATCH_COLUMN = "sequencing_batch"
KINDS = ("decoy", "batch")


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
    rng = np.random.default_rng(seed + 1001)
    samples = list(rng.choice(e.index, int(round(DECOY_FRACTION * len(e))), replace=False))
    donors = list(rng.choice(de.index, len(samples), replace=True))
    x = e.copy()
    x.loc[samples, genes] = de.loc[donors, genes].to_numpy()
    dataset["expression"] = x
    return {"kind": "decoy", "decoy_cohort": decoy, "genes": genes, "samples": samples,
            "n_genes": len(genes), "fraction": DECOY_FRACTION}


def inject_batch(dataset: dict, seed: int) -> dict:
    """F2 expression part; the clinical column is added after masking (add_batch_column)."""
    e = dataset["expression"]
    rng = np.random.default_rng(seed + 2002)
    samples = list(rng.choice(e.index, int(round(BATCH_FRACTION * len(e))), replace=False))
    g = e.columns[e.mean() > 1]
    mu, sd = e[g].mean(), e[g].std()
    shape = -np.tanh((mu - mu.median()) / mu.std())
    delta = BATCH_EFFECT * sd.to_numpy() * shape.to_numpy() * (1 + 0.3 * rng.standard_normal(len(g)))
    x = e.copy()
    x.loc[samples, g] = x.loc[samples, g].to_numpy() + delta
    x[g] = x[g].clip(lower=0)
    dataset["expression"] = x
    return {"kind": "batch", "samples": samples, "n_genes_shifted": int(len(g)), "effect": BATCH_EFFECT,
            "fraction": BATCH_FRACTION, "column": BATCH_COLUMN}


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
