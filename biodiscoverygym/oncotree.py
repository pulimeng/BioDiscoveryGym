"""OncoTree: the standard cancer-type vocabulary (MSK; used by cBioPortal), pinned to one release.

The final report states the cancer type as an OncoTree code, so the harness reads it with a lookup,
not a text classifier (docs/EXPERIMENTS.md E1, tier 1). Codes are validated at submission (form):
an unknown code is rejected like a missing field.

    data/reference/oncotree/oncotree_2025_10_03.json   from https://oncotree.mskcc.org/api/tumorTypes
                                                      ?version=oncotree_2025_10_03 (downloaded 2026-11-30)

A code maps to a TCGA cohort through its ancestors: the first anchor met walking up the tree. Lung is
split one level deeper (LUSC / LUAD); the codes above that split (NSCLC, LUNG) are AMBIGUOUS; another
lung cancer (e.g. small cell) is OTHER.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

RELEASE = "oncotree_2025_10_03"
_FILE = Path(__file__).resolve().parent.parent / "data" / "reference" / "oncotree" / f"{RELEASE}.json"

# TCGA cohort <- OncoTree anchor codes (checked in order, most specific first)
ANCHORS = [("LUSC", "LUSC"), ("LUAD", "LUAD"), ("OVARY", "OV"), ("BREAST", "BRCA"), ("LIVER", "LIHC"),
           ("UTERUS", "UCEC"), ("PROSTATE", "PRAD")]
AMBIGUOUS = {"NSCLC": "AMBIGUOUS", "LUNG": "AMBIGUOUS"}


@lru_cache(maxsize=1)
def tree() -> dict[str, dict]:
    if not _FILE.exists():
        raise FileNotFoundError(f"OncoTree release missing: {_FILE} (scripts/data/download/download_oncotree.py)")
    return {x["code"]: x for x in json.loads(_FILE.read_text())}


def normalize(code: str | None) -> str:
    return (code or "").strip().upper()


def is_code(code: str | None) -> bool:
    return normalize(code) in tree()


def ancestors(code: str) -> list[str]:
    """The code and its ancestors up to the tissue level."""
    t, out, c = tree(), [], normalize(code)
    while c in t and c != "TISSUE" and c not in out:
        out.append(c)
        c = t[c].get("parent")
    return out


def tcga_cohort(code: str | None) -> str | None:
    """The TCGA cohort an OncoTree code belongs to; AMBIGUOUS above the lung split; OTHER if none of the
    anchors; None if not a code."""
    if not is_code(code):
        return None
    chain = ancestors(code)
    if chain[0] in AMBIGUOUS:             # the code itself sits above the lung split
        return AMBIGUOUS[chain[0]]
    anchors = dict(ANCHORS)
    for c in chain:                       # most specific first
        if c in anchors:
            return anchors[c]
    return "OTHER"


def name(code: str | None) -> str | None:
    x = tree().get(normalize(code))
    return x["name"] if x else None
