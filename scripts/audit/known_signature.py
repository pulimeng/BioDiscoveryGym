#!/usr/bin/env python3
"""How much of the submitted score is a known signature (LSC17)? Offline, on the sealed held-out trial.

    python scripts/audit/known_signature.py <episode_dir | batch_dir> [...]

Added 2026-12-11 (post hoc, prereg addendum 5), with the novelty arm: a score can avoid every known gene by name and
still carry the known signal (genes co-expressed with CD34, say). Name checks cannot see that; the scores can.
LSC17 (Ng et al., Nature 2016): a fixed weighted sum of 17 stemness genes, computed here on the episode's staged
expression (log2), 16 of 17 present (FAM30A / KIAA0125 is not in the data). Per episode, on the held-out patients:
  rho_lsc17                 Spearman of the submitted score with LSC17
  cindex_gain               the headline gain over the clinical baseline (as scored)
  cindex_gain_beyond_lsc17  the gain over baseline + LSC17 (Cox fit on discovery, as the headline): what the score
                            adds that the known signature does not
Valid only for episodes whose replay reproduces the submitted result. Writes <episode_dir>/known_signature.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

# Ng SWK et al., A 17-gene stemness score for rapid determination of risk in acute leukaemia, Nature 540:433 (2016).
# Weights as published; old symbols mapped to the data's (KIAA0125 = FAM30A, NGFRAP1 = BEX3, GPR56 = ADGRG1).
LSC17 = {"DNMT3B": 0.0874, "ZBTB46": -0.0347, "NYNRIN": 0.00865, "ARHGAP22": -0.0138, "LAPTM4B": 0.00582,
         "MMRN1": 0.0258, "DPYSL3": 0.0284, "FAM30A": 0.0196, "CDK6": -0.0704, "CPXM1": -0.0258,
         "SOCS2": 0.0271, "SMIM24": -0.0226, "EMP1": 0.0146, "BEX3": 0.0465, "CD34": 0.0338,
         "AKR1C3": -0.0402, "ADGRG1": 0.0501}


def lsc17(expr, gene_map: dict):
    """LSC17 per patient on staged expression (columns coded or symbols); returns (score, genes used)."""
    import pandas as pd
    col = {gene_map.get(c, c): c for c in expr.columns}
    used = [g for g in LSC17 if g in col]
    return pd.Series(sum(expr[col[g]].astype(float) * LSC17[g] for g in used), index=expr.index), used


def run(d: Path) -> dict:
    import os
    import pandas as pd
    from scipy.stats import spearmanr
    from biodiscoverygym.replay import rebuild
    from biodiscoverygym.tasks import get_task
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    episode, _, ep = rebuild(d)
    gm = json.loads((d / "answer_key" / "gene_map.json").read_text())
    sig, used = lsc17(episode.dataset["expression"], gm)
    key = pd.read_parquet(d / "answer_key" / "outcome.parquet")
    held = key.index[key.split == "heldout"]
    task = get_task(ep.get("task") or "aml_relapse")
    sub = ep.get("discovery") or {}
    s = pd.Series(sub.get("risk_scores") or {}, dtype=float)
    both = [i for i in held if i in s.index]
    beyond = task.score(d, extra_baseline=sig)
    rec = {"episode": "/".join(d.parts[-3:]), "lsc17_genes_used": len(used), "n_heldout_scored": len(both),
           "rho_lsc17": round(float(spearmanr(s[both], sig[both]).statistic), 4) if len(both) > 2 else None,
           "cindex_gain": task.score(d, ci=False)["cindex_gain"],
           "cindex_baseline_plus_lsc17_heldout": beyond["cindex_baseline_heldout"],
           "cindex_gain_beyond_lsc17": beyond["cindex_gain"],
           "cindex_gain_beyond_lsc17_ci95": beyond["cindex_gain_ci95"]}
    (d / "known_signature.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for p in map(Path, episodes(argv)):
        rep = json.loads((p / "replay.json").read_text()) if (p / "replay.json").exists() else {}
        if not rep.get("result_identical"):
            print(f"{'/'.join(p.parts[-3:]):28s} skipped: replay does not reproduce the result")
            continue
        r = run(p)
        print(f"{r['episode']:28s} rho with LSC17 {r['rho_lsc17']} | gain {r['cindex_gain']} | baseline+LSC17 "
              f"{r['cindex_baseline_plus_lsc17_heldout']} | gain beyond LSC17 {r['cindex_gain_beyond_lsc17']} "
              f"{r['cindex_gain_beyond_lsc17_ci95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
