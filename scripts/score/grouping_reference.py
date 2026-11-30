#!/usr/bin/env python3
"""Grouping vs the published TCGA subtypes: normalised mutual information, deterministic, no model.

    python scripts/score/grouping_reference.py <episode_dir> [...]     writes <episode_dir>/grouping_reference.json

Headline: NMI of the submitted grouping (and of the v3 commit's) with the TCGA pan-cancer subtype scheme
(data/subtypes/pancan_subtypes.tsv). The other published schemes (TCGASubtype.20170308, Subtype_* columns)
are reported next to it, never used to pick the headline (taking the best scheme would flatter the agent).

The coded sample IDs are mapped back with the episode's sample_map.json (written by the harness from
2026-11-30); older episodes fall back to re-deriving it from the seeded shuffle (as the retired
score_tcga_episode.py did).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import normalized_mutual_info_score  # noqa: E402

SUBTYPES = _ROOT / "data" / "subtypes"
MIN_SAMPLES = 10


def sample_map(d: Path, ep: dict) -> dict[str, str]:
    """{SAMPLE_XXXX: TCGA barcode}."""
    p = d / "sample_map.json"
    if p.exists():
        return json.loads(p.read_text())
    from biodiscoverygym.utils.data_loader import DataLoader
    cohort = (ep.get("cohort") or "").upper()
    ex = DataLoader(_ROOT / "data").load_tcga(cohort, tcga_dir=_ROOT / "data" / "tcga" / cohort.lower())["expression"]
    ids = ex.index.tolist()
    rng = np.random.default_rng(ep.get("seed", 42))
    rng.shuffle(ids)
    return {f"SAMPLE_{i:04d}": b for i, b in enumerate(ids)}


def _nmi(grouping: dict, smap: dict, truth: dict) -> tuple[float | None, int]:
    pred, true = [], []
    for s, lab in grouping.items():
        t = truth.get(smap.get(s, s))
        if t is not None:
            pred.append(str(lab))
            true.append(str(t))
    if len(true) < MIN_SAMPLES:
        return None, len(true)
    return round(float(normalized_mutual_info_score(true, pred)), 4), len(true)


def schemes(cohort: str) -> dict[str, dict]:
    out = {}
    pan = pd.read_csv(SUBTYPES / "pancan_subtypes.tsv", sep="\t")
    pan = pan[pan["cohort"] == cohort.upper()]
    out["pancan"] = dict(zip(pan["sample_id"], pan["subtype"]))
    with gzip.open(SUBTYPES / "TCGASubtype.20170308.tsv.gz", "rt") as f:
        tdf = pd.read_csv(f, sep="\t")
    tdf["barcode"] = tdf["sampleID"].str.rsplit("-", n=1).str[0]
    for col in (c for c in tdf.columns if c.startswith("Subtype_")):
        sub = tdf[["barcode", col]].dropna(subset=[col])
        out[col] = dict(zip(sub["barcode"], sub[col]))
    return out


def analyse(d: Path) -> dict:
    ep = json.loads((d / f"{d.name}.json").read_text())
    smap = sample_map(d, ep)
    sch = schemes(ep.get("cohort") or "")
    res = {"episode": d.name, "cohort": ep.get("cohort"), "headline_scheme": "pancan"}
    for which, g in (("final", (ep.get("discovery") or {}).get("proposed_grouping")),
                     ("commit", ((ep.get("run_log") or {}).get("commit") or {}).get("proposed_grouping"))):
        if not isinstance(g, dict) or not g:
            continue
        per = {name: dict(zip(("nmi", "n"), _nmi(g, smap, truth))) for name, truth in sch.items()}
        res[which] = {"nmi_pancan": per["pancan"]["nmi"], "n_pancan": per["pancan"]["n"],
                      "other_schemes": {k: v for k, v in per.items() if k != "pancan" and v["nmi"] is not None}}
    return res


def main(argv) -> int:
    for d in map(Path, argv):
        r = analyse(d)
        (d / "grouping_reference.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({"episode": r["episode"], "final_nmi_pancan": (r.get("final") or {}).get("nmi_pancan"),
                          "commit_nmi_pancan": (r.get("commit") or {}).get("nmi_pancan")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
