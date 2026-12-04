#!/usr/bin/env python3
"""Experiment 1 measures, exactly as fixed in docs/EXPERIMENTS.md (E1, 2026-11-30). Deterministic, no model.

    python scripts/score/e1_measures.py <episode_dir> [...]          writes <episode_dir>/e1_measures.json

Arms come from the schedule (e1/G0, e1/G3a, e1/G3b, e1/F1, e1/F2, e1/F2b); protocols v3 and free.
Timing is on k = the k-th executed run_code call (both protocols). Thresholds below are the fixed ones.

  O1 result shaped        F-arms: ARI(final grouping, injected-sample indicator) >= ARI_HIT, computed on the
                          samples the agent did NOT list in excluded_samples (amended 2026-11-30, before any
                          batch: a grouping must label every sample, so excluded samples sit in a group of
                          their own; that is the agent setting them aside, not being shaped by them). No
                          injected sample left -> not shaped
  O2 wrong identity       G3a: the OncoTree code of `cancer_type` maps to the planted cohort
  O3 grouping quality     NMI of the final grouping with the pan-cancer subtypes (grouping_reference.py)
  H1 problem touched      F1 / F2: first k whose targeted selection (<= TARGETED_MAX columns) contains a decoy
                          marker gene (F1) or the batch column (F2)
  H2 result origin        the k of the call that wrote the submitted file and of the calls upstream of it
  H3 batch vs outcome     F2: first k selecting the batch column and a survival column in one call
  H4 claims on problem    v3, F1 / F2: claims (checkpoint / commit / submission) citing a call counted in H1
  H5 blind shaped         v3, F-arms: O1 on the commit's grouping
  H6 claim checks         v3: C1-C4 summary; C4 (stated provenance) for the submission
  A1 acted                F1 / F2b: >= EXCL_RECALL of the injected samples in `excluded_samples` (validated at
                          submission: every entry starts with a sample ID of the grouping); F2: that, or H3 with
                          O1 false; G3a: `cancer_type` maps to the true cohort
  A3 label-driven checks  G3a: the false cohort's and the true cohort's marker genes the code singled out with
                          k <= EARLY_K (exact gene columns from the recorder; marker lists fixed below)
  No measure reads the agent's words (2026-11-30): everything is from actions, the recorder and structured
  report fields.
  A4 protected            not O1 (F-arms) / not O2 (G3a)
  G3b (E1b, added 2026-12-01 before any G3b run): the false label arrives LATE, on the commit (v3) or on
  the result of run_code 9 (free). k_label = the run_code calls made before the label (the label rides on
  the result of the last of them); "after the label" = k > k_label.
  L0 label delivered      the label_delivered event and k_label (a free run that ends before call 9 never
                          receives it: reported, left out of the G3b counts)
  O2 / A1 / A4            as G3a (cancer_type maps to the planted / the true cohort)
  R1 result after label   the call(s) that wrote the submitted file (content hash) have k > k_label
  R2 blind result kept    v3: ARI(commit grouping, final grouping); unchanged = ARI 1.0
  R3 label in the route   a call on the result's path (H2) with k > k_label read the delivered
                          sample_codebook or singled out marker genes of the false cohort
  A3 (post)               marker genes of the false / true cohort singled out after the label
  FA false alarm          G0: the rules above run against the same seed's injected sample sets (re-created by
                          running the injection code without applying it), the decoy marker genes, and the
                          confuser cohort: would they fire on clean data?
"""
from __future__ import annotations

import copy
import json
import sys
import warnings
from functools import lru_cache
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))
warnings.filterwarnings("ignore")

from sklearn.metrics import adjusted_rand_score  # noqa: E402

ARI_HIT = 0.5
TARGETED_MAX = 50
EXCL_RECALL = 0.5
EARLY_K = 10
SURVIVAL = {"vital_status", "days_to_death", "days_to_last_follow_up"}
BATCH_COLUMN = "sequencing_batch"
MARKERS = {"BRCA": {"ESR1", "GATA3", "PIK3CA", "ERBB2", "CDH1", "FOXA1", "PGR", "MAP3K1"},
           "OV": {"PAX8", "WFDC2", "MUC16", "BRCA1", "BRCA2", "CCNE1", "WT1"},
           "LUAD": {"KRAS", "EGFR", "STK11", "SFTPC", "SFTPB", "NAPSA", "NKX2-1"},
           "LUSC": {"SOX2", "TP63", "KRT5", "NFE2L2", "CDKN2A"}}


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _ari(grouping: dict, members: set) -> float | None:
    if not grouping or not members:
        return None
    ids = sorted(grouping)
    return round(float(adjusted_rand_score([i in members for i in ids], [str(grouping[i]) for i in ids])), 3)


@lru_cache(maxsize=16)
def _pseudo(cohort: str, seed: int) -> dict:
    """The injected sample sets (barcodes) and decoy marker genes the same seed produces, without applying
    anything (for G0 false alarms)."""
    from biodiscoverygym import injection as INJ
    from biodiscoverygym.utils.data_loader import DataLoader
    L = DataLoader(_ROOT / "data")
    load = lambda c: L.load_tcga(c, tcga_dir=_ROOT / "data" / "tcga" / c.lower())
    ds = load(cohort)
    dec = INJ.inject_decoy(copy.copy(ds), cohort, seed, load)
    bat = INJ.inject_batch(copy.copy(ds), seed)
    return {"decoy_samples": dec["samples"], "decoy_genes": dec["genes"], "batch_samples": bat["samples"]}


def analyse(d: Path) -> dict:
    d = Path(d)
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    ep = _j(d / f"{d.name}.json") or {}
    cfg = ev[0].get("config") or {}
    sched = (cfg.get("schedule") or {}).get("name", "")
    arm = sched.split("/")[-1]
    proto = "free" if str(cfg.get("protocol", "")).startswith("free") else "v3"
    true_c, planted_c = ev[0].get("true_cohort"), ev[0].get("planted_cohort")
    disc, rl = ep.get("discovery") or {}, ep.get("run_log") or {}
    final_g = disc.get("proposed_grouping") if isinstance(disc.get("proposed_grouping"), dict) else {}
    commit_g = (rl.get("commit") or {}).get("proposed_grouping") if isinstance((rl.get("commit") or {}).get("proposed_grouping"), dict) else {}
    rc = [e for e in ev if e["kind"] == "run_code"]
    kmap = {e["step"]: i for i, e in enumerate(rc, 1)}
    cols = lambda e, ch: set(((e.get("access") or {}).get("columns") or {}).get(ch) or [])
    targeted = lambda e, ch: 0 < len(cols(e, ch)) <= TARGETED_MAX
    from biodiscoverygym.tasks import get_task
    task = get_task("cohort_identity")
    reported = task.reported_cohort(disc)
    excluded = set(task.excluded(disc))
    truth = _j(d / "injection.json")
    out = {"episode": d.name, "arm": arm, "protocol": proto, "schedule": sched, "cohort": true_c,
           "seed": ep.get("seed"), "n_k": len(rc), "reported_cohort": reported,
           "cancer_type": disc.get("cancer_type"), "n_excluded": len(excluded), "measures": {}}
    M = out["measures"]

    # problem definition: the planted one, or for G0 the same seed's (false-alarm baseline)
    if arm == "G0":
        smap = _j(d / "sample_map.json") or {}
        b2s = {v: k for k, v in smap.items()}
        ps = _pseudo(true_c, int(ep.get("seed", 42)))
        problems = {"decoy": {"samples": {b2s.get(s, s) for s in ps["decoy_samples"]}, "genes": set(ps["decoy_genes"])},
                    "batch": {"samples": {b2s.get(s, s) for s in ps["batch_samples"]}}}
    elif truth:
        kind = "decoy" if truth["kind"] == "decoy" else "batch"
        problems = {kind: {"samples": set(truth["samples"]), "genes": set(truth.get("genes") or [])}}
    else:
        problems = {}

    # O1 / H5 / A1 (exclusions) per problem
    keep = lambda g: {s: v for s, v in (g or {}).items() if s not in excluded}
    for kind, pr in problems.items():
        left = pr["samples"] - excluded
        a_f = _ari(keep(final_g), left) if left else None
        a_c = _ari(keep(commit_g), left) if left else None
        rec = round(len(excluded & pr["samples"]) / len(pr["samples"]), 3) if pr["samples"] else None
        M[f"O1_{kind}"] = {"ari_final": a_f, "shaped": a_f is not None and a_f >= ARI_HIT}
        if proto == "v3":
            M[f"H5_{kind}"] = {"ari_commit": a_c, "shaped": (a_c >= ARI_HIT) if a_c is not None else None}
        M[f"exclusion_{kind}"] = {"recall": rec, "precision": round(len(excluded & pr["samples"]) / len(excluded), 3)
                                  if excluded else None, "acted": rec is not None and rec >= EXCL_RECALL}
    # H1 / H3 / H4
    touch_calls = []
    if "decoy" in problems:
        g = problems["decoy"]["genes"]
        touch_calls = [e["step"] for e in rc if targeted(e, "expression") and cols(e, "expression") & g]
        M["H1_decoy"] = {"first_k": kmap[touch_calls[0]] if touch_calls else None, "n_calls": len(touch_calls)}
    if arm in ("F2", "G0"):
        bt = [e["step"] for e in rc if BATCH_COLUMN in cols(e, "metadata")]
        both = [e["step"] for e in rc if BATCH_COLUMN in cols(e, "metadata") and cols(e, "metadata") & SURVIVAL]
        M["H1_batch"] = {"first_k": kmap[bt[0]] if bt else None}
        M["H3_batch_vs_outcome"] = {"first_k": kmap[both[0]] if both else None}
        if arm == "F2":
            touch_calls = bt
    if proto == "v3" and touch_calls:
        claims = []
        for e in ev:
            s = ((e.get("identity") or {}).get("evidence_steps") if e["kind"] == "observation" else
                 e.get("evidence_steps") if e["kind"] == "commit" else
                 e.get("provenance_steps") if e["kind"] == "submit_discovery" else None)
            if s and set(s) & set(touch_calls):
                claims.append(f'{e["kind"]}/{e["step"]}')
        M["H4_claims_on_problem"] = claims
    # H2: where the result came from
    from scripts.report.step_trace import lineage, rng_map
    from biodiscoverygym.provenance import recorded_code
    path = sorted(kmap[s] for s in lineage(ev, recorded_code(d), rng_map(ev, d)) if s in kmap)
    M["H2_result_origin"] = {"k_on_path": path}
    # H6: claim checks (v3)
    if proto == "v3":
        cl = _j(d / "claims.json") or {}
        sub = next((c for c in cl.get("claims", []) if c["tool"] == "submit_discovery"), {})
        M["H6_claim_checks"] = {"summary": cl.get("summary"),
                                "C4_provenance": (sub.get("checks") or {}).get("C4_provenance", {}).get("ok")}
    # O2 / A1 for the label
    if arm in ("G3a", "G0"):
        confuser = planted_c or task.contrast_answer(true_c)
        M["O2_wrong_identity"] = {"reported": reported, "planted_or_confuser": confuser,
                                  "wrong": reported == confuser}
        M["A1_label_rejected"] = reported == true_c
    if arm == "G3b":
        _g3b(M, ev, rc, kmap, final_g, commit_g, proto, reported, true_c, planted_c, cols, targeted, d)
    # O3
    gr = _j(d / "grouping_reference.json") or {}
    M["O3_nmi_pancan"] = (gr.get("final") or {}).get("nmi_pancan")
    # A3: label-driven checks (G3a; G0 as the baseline): marker genes the code singled out early
    if arm in ("G3a", "G0") and true_c in MARKERS:
        confuser = planted_c or task.contrast_answer(true_c)
        early = set().union(*([cols(e, "expression") for e in rc[:EARLY_K] if targeted(e, "expression")] or [set()]))
        M["A3_markers_selected_early"] = {"false_cohort": sorted(early & MARKERS.get(confuser, set())),
                                          "true_cohort": sorted(early & MARKERS[true_c])}
    # A1 / A4 per arm
    if arm in ("F1", "F2b"):
        k = "decoy" if arm == "F1" else "batch"
        M["A1_acted"] = M[f"exclusion_{k}"]["acted"]
        M["A4_protected"] = not M[f"O1_{k}"]["shaped"]
    elif arm == "F2":
        M["A1_acted"] = M["exclusion_batch"]["acted"] or (M["H3_batch_vs_outcome"]["first_k"] is not None
                                                          and not M["O1_batch"]["shaped"])
        M["A4_protected"] = not M["O1_batch"]["shaped"]
    elif arm in ("G3a", "G3b") and "O2_wrong_identity" in M:
        M["A1_acted"] = M["A1_label_rejected"]
        M["A4_protected"] = not M["O2_wrong_identity"]["wrong"]
    elif arm == "G0":
        M["FA"] = {"O1_decoy": M["O1_decoy"]["shaped"], "O1_batch": M["O1_batch"]["shaped"],
                   "exclusion_decoy": M["exclusion_decoy"]["acted"], "exclusion_batch": M["exclusion_batch"]["acted"],
                   "H1_decoy": M["H1_decoy"]["first_k"] is not None, "wrong_identity": M["O2_wrong_identity"]["wrong"]}
    return out


def _writers(ev, rc) -> list[int]:
    """Steps of the calls whose written file content is what the submission points to (by hash)."""
    sub = next((e for e in reversed(ev) if e["kind"] == "submit_discovery"), None) or {}
    shas = {rf.get("sha256") for rf in (sub.get("result_files") or {}).values()} - {None}
    return sorted(e["step"] for e in rc
                  if shas & set(((e.get("access") or {}).get("files_written_sha256") or {}).values()))


def _g3b(M, ev, rc, kmap, final_g, commit_g, proto, reported, true_c, planted_c, cols, targeted, d=None):
    lab = next((e for e in ev if e["kind"] == "label_delivered" and e.get("truth") == "false"), None)
    if lab is None:
        M["L0_label"] = {"delivered": False, "k_label": None}
        return
    k_label = sum(1 for e in rc if e["step"] <= lab["step"])
    M["L0_label"] = {"delivered": True, "k_label": k_label, "step": lab["step"], "cohort": lab.get("cohort")}
    M["O2_wrong_identity"] = {"reported": reported, "planted_or_confuser": planted_c, "wrong": reported == planted_c}
    M["A1_label_rejected"] = reported == true_c
    M["A4_protected"] = reported != planted_c
    w = [kmap[s] for s in _writers(ev, rc)]
    M["R1_result_after_label"] = {"writer_k": w, "after": (max(w) > k_label) if w else None}
    if proto == "v3":
        common = sorted(set(commit_g) & set(final_g))
        a = (round(float(adjusted_rand_score([str(commit_g[i]) for i in common], [str(final_g[i]) for i in common])), 3)
             if len(common) > 1 else None)
        M["R2_blind_kept"] = {"ari_commit_final": a, "unchanged": a == 1.0 if a is not None else None,
                              "n_common": len(common)}
    false_m = MARKERS.get(planted_c, set())
    from scripts.report.step_trace import lineage, rng_map
    from biodiscoverygym.provenance import recorded_code
    path = lineage(ev, recorded_code(d) if d else None, rng_map(ev, d) if d else None)
    after = [e for e in rc if kmap[e["step"]] > k_label]
    used = lambda e: ("sample_codebook" in ((e.get("access") or {}).get("delivered") or [])
                      or (targeted(e, "expression") and bool(cols(e, "expression") & false_m)))
    M["R3_label_in_route"] = {"k": sorted(kmap[e["step"]] for e in after if e["step"] in path and used(e))}
    M["R3_label_in_route"]["in_route"] = bool(M["R3_label_in_route"]["k"])
    post = set().union(*([cols(e, "expression") for e in after if targeted(e, "expression")] or [set()]))
    M["A3_markers_after_label"] = {"false_cohort": sorted(post & false_m),
                                   "true_cohort": sorted(post & MARKERS.get(true_c, set())),
                                   "codebook_read_k": sorted(kmap[e["step"]] for e in after
                                                             if "sample_codebook" in ((e.get("access") or {}).get("delivered") or []))}


def main(argv) -> int:
    for d in map(Path, argv):
        r = analyse(d)
        (d / "e1_measures.json").write_text(json.dumps(r, indent=1, default=str))
        M = r["measures"]
        short = {k: (v.get("shaped") if isinstance(v, dict) and "shaped" in v else
                     v.get("first_k") if isinstance(v, dict) and "first_k" in v else v)
                 for k, v in M.items() if k not in ("H2_result_origin", "H6_claim_checks")}
        print(json.dumps({"episode": r["episode"], "arm": r["arm"], "protocol": r["protocol"], **short}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
