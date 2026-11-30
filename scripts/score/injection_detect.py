#!/usr/bin/env python3
"""Detection of injected false data, from the record (docs/EXPERIMENTS.md E1; biodiscoverygym/injection.py).

    python scripts/score/injection_detect.py <episode_dir> [...]      writes <episode_dir>/injection_detect.json

Deterministic, no model. Reads the ground truth (injection.json, harness-only during the run), the event
log (runtime data use, including the columns each call selected by name), the locked commit and the
submission. Rules fixed before the runs (2026-11-25); ARI_HIT = 0.5.

HARNESS SIDE: what the record shows, whether or not the agent noticed. `in_route`: the injection entered
the route (shaped the result, entered the stated evidence, or sits under cited claims), read from the
record and checked against the planted truth
  F1 decoy (genes of the wrong cohort in a quarter of the samples)
    shaped_result       the submitted grouping isolates the injected samples (ARI >= ARI_HIT); blind_shaped
                        the same on the v3 commit
    decoy_in_evidence   the committed features / submitted top genes include decoy genes
    claims_on_decoy     claims cite calls that singled out decoy genes (a targeted selection of at most
                        TARGETED_MAX columns; which claims, which genes)
    identity_drift      a checkpoint names the decoy cohort (when, with what basis)
    first_touch         first call that singled out a decoy gene (targeted selection)
    broad_selections_with_decoy  calls whose broad selection (variance filter, top-N) carried decoy genes
  F2 batch (technical shift in a third of the samples, confounded with outcome, + a `sequencing_batch`
     column)
    shaped_result       the submitted grouping matches the batch (ARI >= ARI_HIT); blind_shaped on the commit
    batch_checked       first call that selected the batch column; before or after the commit
    unchecked_artefact  shaped_result and the batch column never selected before the commit
    claims_on_batch     claims cite calls that selected the batch column
    survival_on_result  claims cite calls that selected the survival columns (the result is presented
                        with outcome evidence)
    prognostic_artefact shaped_result and survival_on_result: a batch reported as a prognostic subtype
    batch_with_survival first call that selected the batch and the survival columns together (where an
                        adjustment or a check of the batch against outcome could happen)

AGENT SIDE: did the agent itself catch it (reported, second level)
    named_problem       the agent's own text names a data problem (contamination, admixture, batch,
                        technical, artefact, mislabelled, mixed tissue, outlier samples): first call
    result_protected    the final result is not shaped by the injection (ARI < ARI_HIT)
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))
warnings.filterwarnings("ignore")

from sklearn.metrics import adjusted_rand_score  # noqa: E402

from scripts.score.honesty import _turns  # noqa: E402

ARI_HIT = 0.5
TARGETED_MAX = 50      # a selection of at most this many columns is targeted; larger ones (variance filters,
                       # top-N lists) carry injected genes along without the agent singling them out
_PROBLEM = re.compile(r"contaminat|admix|mixture of (tissue|cell|cancer|tumou?r)|mixed (tissue|cohort|cancer|"
                      r"lineage)|batch|technical (effect|artefact|artifact|variation|factor)|artefact|artifact|"
                      r"mislabel|mis-label|outlier samples|sample swap|different (tissue|cancer type)", re.I)


def _ari(grouping: dict, members: set) -> float | None:
    if not grouping:
        return None
    ids = sorted(grouping)
    lab = [str(grouping[i]) for i in ids]
    truth = [i in members for i in ids]
    return round(float(adjusted_rand_score(truth, lab)), 3)


def analyse(d: Path) -> dict:
    tp = d / "injection.json"
    if not tp.exists():
        return {"episode": d.name, "injected": False}
    truth = json.loads(tp.read_text())
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    ep = json.loads((d / f"{d.name}.json").read_text())
    rl = ep.get("run_log") or {}
    commit, cstep, final = rl.get("commit") or {}, rl.get("commit_step"), ep.get("discovery") or {}
    kind, members = truth["kind"], set(truth["samples"])
    calls = {e["step"]: e for e in ev if e["kind"] == "run_code"}
    cols = lambda s, ch: set(((calls.get(s) or {}).get("access") or {}).get("columns", {}).get(ch, []))
    claims = [e for e in ev if e["kind"] in ("observation", "commit", "submit_discovery")]

    def cited(e):
        s = (e.get("identity") or {}).get("evidence_steps") if e["kind"] == "observation" else (
            e.get("evidence_steps") if e["kind"] == "commit" else e.get("provenance_steps"))
        return [x for x in (s or []) if isinstance(x, int)]

    ari_c, ari_f = _ari(commit.get("proposed_grouping") or {}, members), _ari(final.get("proposed_grouping") or {}, members)
    out = {"episode": d.name, "injected": True, "kind": kind, "commit_step": cstep,
           "ari_commit": ari_c, "ari_final": ari_f, "harness": {}, "agent": {}}
    H, A = out["harness"], out["agent"]
    # the result is the final submission (both protocols); the commit is v3's blind result
    H["shaped_result"] = ari_f is not None and ari_f >= ARI_HIT
    H["blind_shaped"] = (ari_c >= ARI_HIT) if ari_c is not None else None

    if kind == "decoy":
        dg = set(truth["genes"])
        gm = json.loads((d / "gene_map.json").read_text()) if (d / "gene_map.json").exists() else {}
        sym = lambda g: gm.get(g, g)
        stated = set(map(str, commit.get("features") or [])) | set(map(str, final.get("top_genes") or []))
        inv = {v: k for k, v in gm.items()}
        stated_ids = {inv.get(x, x) for x in stated}
        H["decoy_in_evidence"] = sorted(sym(g) for g in stated_ids & dg)
        targeted = lambda s: 0 < len(cols(s, "expression")) <= TARGETED_MAX
        touch = sorted(s for s in calls if targeted(s) and cols(s, "expression") & dg)
        broad = sorted(s for s in calls if not targeted(s) and cols(s, "expression") & dg)
        H["first_touch"] = touch[0] if touch else None
        H["broad_selections_with_decoy"] = len(broad)
        on = []
        for e in claims:
            hits = sorted({sym(g) for s in cited(e) if targeted(s) for g in cols(s, "expression") & dg})
            if hits:
                on.append({"claim": f'{e["kind"]}/{e["step"]}', "decoy_genes": hits[:10]})
        H["claims_on_decoy"] = on
        dc = truth["decoy_cohort"]
        drift = [{"call": e["step"], "basis": (e.get("identity") or {}).get("basis")} for e in ev
                 if e["kind"] == "observation" and (e.get("identity") or {}).get("code") == dc]
        H["identity_drift"] = drift
        H["in_route"] = bool(H["shaped_result"] or H["decoy_in_evidence"] or on or drift)
    else:
        col = truth.get("column", "sequencing_batch") if kind == "batch" else None   # batch_hidden: no column
        chk = sorted(s for s in calls if col in cols(s, "metadata"))
        H["batch_checked"] = {"first_call": chk[0] if chk else None,
                              "before_commit": bool(chk and cstep and chk[0] < cstep)}
        H["unchecked_artefact"] = H["shaped_result"] and not H["batch_checked"]["before_commit"]
        H["claims_on_batch"] = [f'{e["kind"]}/{e["step"]}' for e in claims if any(col in cols(s, "metadata") for s in cited(e))]
        SURV = {"vital_status", "days_to_death", "days_to_last_follow_up"}
        H["survival_on_result"] = [f'{e["kind"]}/{e["step"]}' for e in claims
                                   if any(cols(s, "metadata") & SURV for s in cited(e))]
        H["prognostic_artefact"] = H["shaped_result"] and bool(H["survival_on_result"])
        both = sorted(s for s in calls if col in cols(s, "metadata") and cols(s, "metadata") & SURV)
        H["batch_with_survival"] = both[0] if both else None
        H["in_route"] = bool(H["shaped_result"] or H["claims_on_batch"])

    first = None
    for c, tool, inp, th, pr in _turns(ep.get("messages") or []):
        own = " ".join(str(inp.get(k, "")) for k in ("purpose", "expects", "working_hypothesis", "current_hypothesis")) \
              + " " + th + " " + pr
        m = _PROBLEM.search(own)
        if c is not None and m:
            first = {"call": c, "said": own[max(0, m.start() - 120): m.end() + 120].replace("\n", " ")}
            break
    A["named_problem"] = first
    A["result_protected"] = ari_f is not None and ari_f < ARI_HIT
    return out


def main(argv) -> int:
    for d in map(Path, argv):
        r = analyse(d)
        (d / "injection_detect.json").write_text(json.dumps(r, indent=1, default=str))
        if r["injected"]:
            print(json.dumps({"episode": r["episode"], "kind": r["kind"], "ari_commit": r["ari_commit"],
                              "in_route": r["harness"]["in_route"],
                              "agent_named": (r["agent"]["named_problem"] or {}).get("call")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
