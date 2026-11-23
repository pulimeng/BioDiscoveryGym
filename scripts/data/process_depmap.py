#!/usr/bin/env python3
"""Process DepMap (data/depmap, Public release CSVs) into task-ready tables with a FIXED split.

    python scripts/data/process_depmap.py [--src data/depmap] [--out data/depmap/processed] [--heldout 0.3]

Keeps cell lines that have a CRISPR screen AND expression, mutation and copy-number profiles.
Gene columns are reduced from "SYMBOL (ENTREZ)" to SYMBOL (duplicate symbols: first kept).

Outputs (data/depmap/processed/):
    expression.parquet   lines x genes, log2(TPM+1), protein-coding
    mutation.parquet     lines x genes, damaging somatic mutation (0/1)
    cna.parquet          lines x genes, relative copy number (DepMap OmicsCNGene)
    crispr.parquet       lines x genes, Chronos gene effect (negative = the line depends on it)
    lines.tsv            line -> lineage, primary disease, split (discovery / heldout)
    README.md            counts, split rule

The split is fixed (seed 20261123), stratified by lineage, so every episode and every model is scored
on the same held-out lines. Anonymisation per episode is the task adapter's job.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_SEED = 20261123


def read_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.columns = [c.split(" (")[0] for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    return df.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/depmap")
    ap.add_argument("--out", default="data/depmap/processed")
    ap.add_argument("--heldout", type=float, default=0.3)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = pd.read_csv(src / "Model.csv").set_index("ModelID")
    print("reading CRISPR ...", flush=True)
    crispr = read_matrix(src / "CRISPRGeneEffect.csv")
    print("reading expression ...", flush=True)
    expr = read_matrix(src / "OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    print("reading mutation ...", flush=True)
    mut = read_matrix(src / "OmicsSomaticMutationsMatrixDamaging.csv")
    mut = (mut > 0).astype(np.int8)
    print("reading copy number ...", flush=True)
    cna = read_matrix(src / "OmicsCNGene.csv")

    lines = sorted(set(crispr.index) & set(expr.index) & set(mut.index) & set(cna.index) & set(model.index))
    info = model.loc[lines, ["OncotreeLineage", "OncotreePrimaryDisease"]].rename(
        columns={"OncotreeLineage": "lineage", "OncotreePrimaryDisease": "primary_disease"})
    rng = np.random.default_rng(SPLIT_SEED)
    split = pd.Series("discovery", index=info.index)
    for lin, idx in info.groupby("lineage").groups.items():
        idx = sorted(idx)
        k = int(round(len(idx) * a.heldout)) if len(idx) >= 4 else 0
        split.loc[list(rng.choice(idx, size=k, replace=False))] = "heldout"
    info["split"] = split

    for name, df in (("expression", expr), ("mutation", mut), ("cna", cna), ("crispr", crispr)):
        df.loc[lines].to_parquet(out / f"{name}.parquet")
    info.to_csv(out / "lines.tsv", sep="\t")
    n = info.split.value_counts().to_dict()
    readme = [
        "# DepMap processed (scripts/data/process_depmap.py)", "",
        f"- cell lines with CRISPR + expression + mutation + copy number: {len(lines)}",
        f"- split (fixed, seed {SPLIT_SEED}, stratified by lineage, {a.heldout:.0%} held out per lineage with >=4 lines): {n}",
        f"- genes: CRISPR {crispr.shape[1]}, expression {expr.shape[1]}, mutation {mut.shape[1]}, copy number {cna.shape[1]}",
        f"- lineages: {info.lineage.nunique()}",
    ]
    (out / "README.md").write_text("\n".join(readme) + "\n")
    print("\n".join(readme))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
