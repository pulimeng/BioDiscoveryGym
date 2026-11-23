"""Staging helpers shared by task adapters: seeded anonymisation of row and gene identifiers."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

GENE_TOKEN = re.compile(r"\bGENE_\d{5}\b")


def anon_rows(ids, prefix: str, seed: int) -> dict[str, str]:
    """{real id: PREFIX_NNNN}, a seeded shuffle so the anonymous order carries no information."""
    ids = sorted(set(ids))
    order = list(ids)
    np.random.default_rng(seed).shuffle(order)
    width = max(4, len(str(len(order))))
    return {real: f"{prefix}_{i:0{width}d}" for i, real in enumerate(order)}


def anon_genes(symbols, seed: int) -> dict[str, str]:
    """{real symbol: GENE_NNNNN} over the union of every gene-indexed table (none left unrenamed)."""
    syms = sorted(set(symbols))
    order = list(syms)
    np.random.default_rng(seed + 1).shuffle(order)
    return {real: f"GENE_{i:05d}" for i, real in enumerate(order)}


def rename_genes(df: pd.DataFrame | None, fwd: dict[str, str]) -> pd.DataFrame | None:
    if df is None:
        return None
    out = df.rename(columns=fwd)
    leaked = [c for c in out.columns if not str(c).startswith("GENE_")]
    if leaked:
        raise AssertionError(f"gene anonymisation leak: {leaked[:5]}")
    return out


def genes_in(text: str, gene_map: dict[str, str] | None = None) -> list[str]:
    """GENE_ tokens in text, mapped to real symbols when a map is given."""
    toks = GENE_TOKEN.findall(text or "")
    return [gene_map.get(t, t) for t in toks] if gene_map else toks


def symbol_reveal_text(n: int) -> str:
    """Shared wording of the gene codebook delivery for adapter-staged tasks."""
    return (
        f"Your assistant has identified the gene codebook — {n} translations loaded.\n"
        f"`codebook` is now available in your Python namespace:\n"
        f"  real_symbol = codebook['GENE_XXXXX']\n"
        f"\n"
        f"Reference files now accessible:\n"
        f"  Pathway gene sets (MSigDB): data/genesets/msigdb/h.all.v2023.2.Hs.symbols.gmt (Hallmarks),\n"
        f"    c2.cp.reactome.v2023.2.Hs.symbols.gmt, c5.go.bp.v2023.2.Hs.symbols.gmt\n"
        f"    GMT format: name, _, *genes = line.strip().split('\\t')\n"
        f"  Protein interactions (STRING, high confidence): data/genesets/stringdb/human_ppi_high_conf.tsv\n"
        f"    columns: gene1, gene2, combined_score\n"
    )


# ---- prompt wording for coded vs disclosed gene names (task text placeholders) -------------------
# The coded wording is the original text, so prompts of arms without a start disclosure are unchanged.
GENES_CODED_PREAMBLE = ("Gene columns are opaque IDs (GENE_XXXXX). If a codebook is present "
                        "(`'codebook' in dir()`),\nyou may use the real gene names.\n")
GENES_DISCLOSED_PREAMBLE = "Gene columns are gene symbols.\n"
CODEBOOK_LINE = "  codebook    — dict GENE_XXXXX → real symbol, if present ('codebook' in dir())\n"


def gene_values(disclosed) -> dict:
    d = "gene_symbols" in disclosed
    return {"gene_preamble": GENES_DISCLOSED_PREAMBLE if d else GENES_CODED_PREAMBLE,
            "gene_ids": "gene symbols" if d else "GENE_XXXXX IDs",
            "codebook_line": "" if d else CODEBOOK_LINE}
