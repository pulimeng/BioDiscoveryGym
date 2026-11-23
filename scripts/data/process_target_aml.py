#!/usr/bin/env python3
"""Process TARGET-AML (GDC download) into task-ready tables.

    python scripts/data/process_target_aml.py [--raw data/target/aml/raw] [--out data/target/processed/aml]

Reads the GDC download made by scripts/data/download/download_target.py (never written to).

Outputs (data/target/processed/aml/):
    expression.parquet   patients x protein-coding genes, log2(TPM+1), ONE diagnosis sample per
                         patient (primary bone marrow preferred, else primary peripheral blood).
                         Relapse, post-treatment, normal, xenograft and cell-line samples are excluded:
                         a relapse-time sample would carry the outcome.
    samples.tsv          patient -> the file/sample used, its sample type, and the alternatives skipped
    clinical.parquet     one row per patient, merged from every clinical supplement: baseline fields
                         (known at diagnosis), the standard risk variables, and post-diagnosis fields,
                         each listed in columns.json under its role
    outcome.parquet      first event, event-free / overall survival days, vital status, and the derived
                         relapse endpoint (relapse among patients who reached remission; death in
                         remission is a competing event)
    columns.json         every clinical column -> role: baseline | risk | post_diagnosis | outcome | id
    README.md            what was done, counts

Nothing here decides the discovery / held-out split; the task adapter does.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DIAG_PREF = ["Primary Blood Derived Cancer - Bone Marrow", "Primary Blood Derived Cancer - Peripheral Blood"]

# Clinical supplements, in priority order when a patient appears in several (newest trial file first).
CLIN_FILES = ["AML1031", "Validation", "Discovery", "LowDepthRNAseq", "additionalCases"]

# Column roles. "risk" = the standard prognostic variables the agent's finding must add to.
RISK = ["Risk group", "MRD at end of course 1", "MRD % at end of course 1", "Primary Cytogenetic Code",
        "FLT3/ITD positive?", "FLT3/ITD allelic ratio", "NPM mutation", "CEBPA mutation", "WBC at Diagnosis",
        "Cytogenetic Complexity"]
POST_DIAGNOSIS = ["MRD at end of course 2", "MRD % at end of course 2", "CR status at end of course 1",
                  "CR status at end of course 2", "SCT in 1st CR",
                  "Bone Marrow Site of Relapse/Induction Failure", "CNS Site of Relapse/Induction Failure",
                  "Chloroma Site of Relapse/Induction Failure", "Cytogenetic Site of Relapse/Induction Failure",
                  "Other Site of Relapse/Induction Failure", "Refractory Timepoint sent for Induction Failure Project",
                  "Year of Last Follow Up", "Gemtuzumab ozogamicin treatment"]
OUTCOME = ["First Event", "Event Free Survival Time in Days", "Vital Status", "Overall Survival Time in Days"]
ID = ["TARGET USI"]


def load_manifest(raw: Path) -> dict[str, tuple[str, str, str]]:
    """file_name -> (patient, sample, sample_type) for expression files."""
    m = json.loads((raw / "expression" / "manifest.json").read_text())
    if isinstance(m, dict):
        m = m.get("files") or m.get("hits") or next(iter(m.values()))
    out = {}
    for f in m:
        if not isinstance(f, dict):
            continue
        for cs in f.get("cases", []):
            for s in cs.get("samples", []):
                out[f["file_name"]] = (cs["submitter_id"], s["submitter_id"], s["sample_type"])
    return out


def choose_samples(man: dict) -> dict[str, str]:
    """patient -> file_name of the chosen diagnosis sample (deterministic: type preference, then name)."""
    by_pt = defaultdict(list)
    for fn, (pt, smp, st) in man.items():
        if st in DIAG_PREF:
            by_pt[pt].append((DIAG_PREF.index(st), smp, fn))
    return {pt: sorted(v)[0][2] for pt, v in by_pt.items()}


def read_expression(raw: Path, chosen: dict[str, str]) -> pd.DataFrame:
    want = {fn: pt for pt, fn in chosen.items()}
    cols, genes = {}, None
    for tb in sorted((raw / "expression").glob("batch_*.tar.gz")):
        with tarfile.open(tb) as t:
            for m in t:
                name = m.name.rsplit("/", 1)[-1]
                if not m.isfile() or name not in want:
                    continue
                df = pd.read_csv(io.BytesIO(t.extractfile(m).read()), sep="\t", comment="#",
                                 usecols=["gene_id", "gene_name", "gene_type", "tpm_unstranded"])
                df = df[df.gene_type == "protein_coding"]
                if genes is None:
                    genes = df[["gene_id", "gene_name"]].reset_index(drop=True)
                cols[want[name]] = df["tpm_unstranded"].to_numpy(dtype=np.float32)
        print(f"  {tb.name}: {len(cols)} patients so far", flush=True)
    X = pd.DataFrame(cols, index=genes.gene_name).T
    X = X.T.groupby(level=0).sum().T              # a few symbols map to several Ensembl ids: sum TPM
    return np.log2(X + 1).astype(np.float32).sort_index()


def read_clinical(raw: Path, tmp: Path) -> pd.DataFrame:
    with tarfile.open(raw / "clinical_supplement" / "batch_0000.tar.gz") as t:
        members = [m for m in t if m.isfile() and m.name.endswith(".xlsx") and "ClinicalData" in m.name]
        frames = []
        for key in CLIN_FILES:
            for m in members:
                if key in m.name:
                    df = pd.read_excel(io.BytesIO(t.extractfile(m).read()))
                    df["_source"] = m.name.rsplit("/", 1)[-1]
                    frames.append(df)
    clin = pd.concat(frames, ignore_index=True)
    clin = clin.drop_duplicates("TARGET USI", keep="first").set_index("TARGET USI")
    return clin


def relapse_endpoint(c: pd.DataFrame) -> pd.DataFrame:
    fe = c["First Event"].astype(str).str.strip().str.lower()
    out = pd.DataFrame(index=c.index)
    out["first_event"] = c["First Event"]
    out["efs_days"] = pd.to_numeric(c["Event Free Survival Time in Days"], errors="coerce")
    out["os_days"] = pd.to_numeric(c["Overall Survival Time in Days"], errors="coerce")
    out["vital_status"] = c["Vital Status"]
    # Relapse among patients who reached remission. Induction failure / death without remission
    # never reached remission -> not at risk of relapse (excluded from the endpoint, kept here).
    no_cr = fe.str.contains("induction failure") | fe.str.contains("without remission")
    out["at_risk_of_relapse"] = ~no_cr & out.efs_days.notna() & ~fe.isin(["nan", ""])
    out["relapse_event"] = np.where(fe.eq("relapse"), 1,
                                    np.where(fe.str.startswith("death") | fe.str.contains("second malignan"), 2, 0))
    out.loc[~out.at_risk_of_relapse, "relapse_event"] = -1      # 1 relapse, 2 competing, 0 censored
    out["relapse_days"] = out.efs_days
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/target/aml/raw")
    ap.add_argument("--out", default="data/target/processed/aml")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    clin = read_clinical(raw, out)
    print(f"clinical: {len(clin)} patients", flush=True)
    man = load_manifest(raw)
    chosen = choose_samples(man)
    chosen = {pt: fn for pt, fn in chosen.items() if pt in clin.index}
    print(f"diagnosis RNA-seq with clinical record: {len(chosen)} patients", flush=True)

    X = read_expression(raw, chosen)
    X.to_parquet(out / "expression.parquet")

    rows = []
    for pt, fn in sorted(chosen.items()):
        alts = [(s, st) for f, (p, s, st) in man.items() if p == pt and f != fn]
        rows.append({"patient": pt, "file_name": fn, "sample": man[fn][1], "sample_type": man[fn][2],
                     "other_samples": "; ".join(f"{s} ({st})" for s, st in alts)})
    pd.DataFrame(rows).to_csv(out / "samples.tsv", sep="\t", index=False)

    clin = clin.loc[sorted(chosen)]
    roles = {}
    for c in clin.columns:
        roles[c] = ("id" if c in ID else "outcome" if c in OUTCOME else "risk" if c in RISK
                    else "post_diagnosis" if c in POST_DIAGNOSIS else "source" if c == "_source" else "baseline")
    clin.astype(str).replace({"nan": None}).to_parquet(out / "clinical.parquet")
    (out / "columns.json").write_text(json.dumps(roles, indent=1))
    oc = relapse_endpoint(clin)
    oc.to_parquet(out / "outcome.parquet")

    prot = clin["Protocol"].value_counts().to_dict()
    ev = oc.loc[oc.at_risk_of_relapse, "relapse_event"].map({1: "relapse", 2: "competing", 0: "censored"}).value_counts().to_dict()
    readme = [
        "# TARGET-AML processed (scripts/data/process_target_aml.py)", "",
        f"- patients with diagnosis RNA-seq and a clinical record: {len(chosen)}",
        f"- sample types used: {dict(Counter(man[f][2] for f in chosen.values()))}",
        f"- genes (protein-coding, log2 TPM+1): {X.shape[1]}",
        f"- protocol: {prot}",
        f"- relapse endpoint (patients who reached remission, n={int(oc.at_risk_of_relapse.sum())}): {ev}",
        "- column roles: columns.json (baseline / risk / post_diagnosis / outcome / id)",
        "- relapse-time, post-treatment, normal, xenograft and cell-line samples excluded",
    ]
    (out / "README.md").write_text("\n".join(readme) + "\n")
    print("\n".join(readme))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
