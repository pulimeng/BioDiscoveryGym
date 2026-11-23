#!/usr/bin/env python3
"""Download the public TARGET (pediatric) data: GDC open-access files + cBioPortal study bundles.

Mirrors download_tcga.py: raw files only. Building matrices (expression.parquet, mutations, cna,
clinical with survival) is a separate processing step.

    python scripts/data/download/download_target.py                      # everything below
    python scripts/data/download/download_target.py --projects TARGET-OS TARGET-RT
    python scripts/data/download/download_target.py --no-methylation     # skip the large beta values
    python scripts/data/download/download_target.py --dry-run            # list counts and sizes only

Layout (data/ is git-ignored):
    data/target/<project>/raw/<data_type>/batch_XXXX.tar.gz   GDC files, POST /data, in batches
    data/target/<project>/raw/<data_type>/manifest.json       file ids, names, md5, sizes, batches
    data/target/<project>/raw/clinical_cases.json             GDC /cases records (diagnosis, survival)
    data/target/_cbioportal/<study>.tar.gz                    cBioPortal datahub bundles

GDC data types: Gene Expression Quantification (STAR - Counts), Masked Somatic Mutation, Gene Level
Copy Number, Copy Number Segment, Allele-specific Copy Number Segment, miRNA Expression
Quantification, Methylation Beta Value, Clinical Supplement, Biospecimen Supplement. Not downloaded:
Masked Intensities (raw arrays, redundant with beta values) and Isoform Expression Quantification.

TLS is verified (SSL_CERT_FILE / REQUESTS_CA_BUNDLE, else the system store). Resumable: a batch whose
file exists with the expected recorded size is skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import tarfile
import json
import os
import sys
import time
from pathlib import Path

import requests

GDC = "https://api.gdc.cancer.gov"
DATAHUB = "https://datahub.assets.cbioportal.org"   # (the old S3 bucket returns 403)
PROJECTS = ["TARGET-AML", "TARGET-ALL-P1", "TARGET-ALL-P2", "TARGET-ALL-P3", "TARGET-NBL",
            "TARGET-WT", "TARGET-OS", "TARGET-RT", "TARGET-CCSK"]
DATA_TYPES = {  # data_type -> (folder, extra filter)
    "Gene Expression Quantification": ("expression", {"analysis.workflow_type": "STAR - Counts"}),
    "Masked Somatic Mutation": ("mutation", {}),
    "Gene Level Copy Number": ("cna_gene", {}),
    "Copy Number Segment": ("cna_segment", {}),
    "Allele-specific Copy Number Segment": ("cna_allele_segment", {}),
    "miRNA Expression Quantification": ("mirna", {}),
    "Methylation Beta Value": ("methylation", {}),
    "Clinical Supplement": ("clinical_supplement", {}),
    "Biospecimen Supplement": ("biospecimen_supplement", {}),
}
CBIO_STUDIES = ["aml_target_2018_pub", "aml_target_gdc", "all_phase2_target_2018_pub", "bll_target_gdc",
                "alal_target_gdc", "nbl_target_2018_pub", "nbl_target_gdc", "wt_target_2018_pub",
                "wt_target_gdc", "os_target_gdc", "rt_target_2018_pub"]
CASE_FIELDS = ",".join([
    "submitter_id", "case_id", "primary_site", "disease_type",
    "diagnoses.primary_diagnosis", "diagnoses.age_at_diagnosis", "diagnoses.days_to_last_follow_up",
    "diagnoses.tumor_stage", "diagnoses.morphology", "diagnoses.site_of_resection_or_biopsy",
    "demographic.gender", "demographic.race", "demographic.ethnicity", "demographic.vital_status",
    "demographic.days_to_death", "follow_ups.days_to_follow_up", "follow_ups.progression_or_recurrence",
])
BATCH_BYTES = 400 * 1024 ** 2   # target size of one POST /data batch
BATCH_FILES = 500               # and at most this many files (GDC returns 500 for ~1,900 ids)
FAILED: list[str] = []


def verify() -> str | bool:
    return os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE") or True


def _get(url, **kw):
    for attempt in range(5):
        try:
            r = requests.get(url, verify=verify(), timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
            print(f"    retry {attempt + 1}: {e}", flush=True)


def files_for(project: str, data_type: str, extra: dict) -> list[dict]:
    content = [{"op": "=", "content": {"field": "cases.project.project_id", "value": project}},
               {"op": "=", "content": {"field": "data_type", "value": data_type}},
               {"op": "=", "content": {"field": "access", "value": "open"}}]
    content += [{"op": "=", "content": {"field": k, "value": v}} for k, v in extra.items()]
    out, start = [], 0
    while True:
        r = _get(f"{GDC}/files", params={"filters": json.dumps({"op": "and", "content": content}),
                                         "fields": "file_id,file_name,md5sum,file_size,cases.submitter_id,"
                                                   "cases.samples.submitter_id,cases.samples.sample_type",
                                         "size": 1000, "from": start, "format": "json"}).json()["data"]
        out += r["hits"]
        start += len(r["hits"])
        if start >= r["pagination"]["total"] or not r["hits"]:
            return sorted(out, key=lambda f: f["file_id"])


def batches(files: list[dict]) -> list[list[dict]]:
    out, cur, size = [], [], 0
    for f in files:
        if cur and (size + f["file_size"] > BATCH_BYTES or len(cur) >= BATCH_FILES):
            out.append(cur); cur, size = [], 0
        cur.append(f); size += f["file_size"]
    return out + ([cur] if cur else [])


def _md5(fh) -> str:
    h = hashlib.md5()
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def batch_ok(path: Path, files: list[dict]) -> bool:
    """A batch is good only if every requested file is in it with GDC's md5. GDC sends a single
    requested file as-is (not a tar), so a one-file batch is checked as that file."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    want = {f["file_id"]: f["md5sum"] for f in files}
    try:
        if len(files) == 1 and not path.name.endswith(".tar.gz"):
            with open(path, "rb") as fh:
                return _md5(fh) == files[0]["md5sum"]
        seen = {}
        with tarfile.open(path, "r:gz") as t:
            for m in t:
                fid = m.name.split("/", 1)[0]
                if m.isfile() and fid in want:
                    seen[fid] = _md5(t.extractfile(m))
        return seen == want
    except (OSError, EOFError, tarfile.TarError):
        return False


def batch_path(d: Path, k: int, files: list[dict]) -> Path:
    if len(files) == 1:                       # GDC returns the bare file: keep its real name
        return d / f"batch_{k:04d}__{files[0]['file_name']}"
    return d / f"batch_{k:04d}.tar.gz"


def download_batch(files: list[dict], dest: Path) -> int:
    ids = [f["file_id"] for f in files]
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(5):
        try:
            with requests.post(f"{GDC}/data", data=json.dumps({"ids": ids}), verify=verify(), stream=True,
                               headers={"Content-Type": "application/json"}, timeout=600) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.rename(dest)
            if not batch_ok(dest, files):      # a stream can end early without an error
                raise requests.RequestException(f"{dest.name}: incomplete or md5 mismatch")
            return dest.stat().st_size
        except requests.RequestException as e:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
            print(f"    retry {attempt + 1}: {e}", flush=True)


def project(pid: str, out: Path, types: dict, dry: bool) -> dict:
    pdir = out / pid.replace("TARGET-", "").lower() / "raw"
    summary = {}
    for dt, (folder, extra) in types.items():
        files = files_for(pid, dt, extra)
        if not files:
            continue
        mb = sum(f["file_size"] for f in files) / 1024 ** 2
        summary[dt] = {"n_files": len(files), "mb": round(mb, 1)}
        print(f"  {pid:14s} {dt:38s} {len(files):5d} files {mb:9.1f} MB", flush=True)
        if dry:
            continue
        d = pdir / folder
        d.mkdir(parents=True, exist_ok=True)
        bs = batches(files)
        mp = d / "manifest.json"
        # A batch on disk is reused only if the saved manifest shows it holds exactly these file ids.
        prior = {}
        if mp.exists():
            prior = {b["batch"]: b["file_ids"] for b in json.loads(mp.read_text()).get("batches", [])
                     if not b.get("failed")}
        man = {"project": pid, "data_type": dt, "filter": extra, "n_files": len(files),
               "files": files, "batches": []}
        for k, b in enumerate(bs):
            dest = batch_path(d, k, b)
            rec = {"batch": dest.name, "file_ids": [f["file_id"] for f in b]}
            legacy = d / f"batch_{k:04d}.tar.gz"           # pre-fix name of a one-file batch
            if dest != legacy and legacy.exists() and not dest.exists():
                legacy.rename(dest)                         # it was the bare file all along
            if prior.get(dest.name, prior.get(legacy.name)) == rec["file_ids"] and batch_ok(dest, b):
                rec["bytes"] = dest.stat().st_size
            else:
                if dest.exists():
                    dest.rename(dest.with_name(dest.name + ".bad"))   # kept for inspection, not reused
                try:
                    rec["bytes"] = download_batch(b, dest)
                    print(f"    {folder}/{dest.name}: {len(b)} files, {rec['bytes'] / 1024 ** 2:.1f} MB", flush=True)
                except requests.RequestException as e:   # keep going; a rerun retries what is missing
                    rec["failed"] = str(e)[:200]
                    FAILED.append(f"{pid} {dt} {dest.name}")
                    print(f"    FAILED {folder}/{dest.name}: {e}", flush=True)
            man["batches"].append(rec)
            mp.write_text(json.dumps(man, indent=1))          # progress saved after every batch
    if not dry:
        pdir.mkdir(parents=True, exist_ok=True)
        cases = _get(f"{GDC}/cases", params={
            "filters": json.dumps({"op": "=", "content": {"field": "project.project_id", "value": pid}}),
            "fields": CASE_FIELDS, "size": 10000, "format": "json"}).json()["data"]["hits"]
        (pdir / "clinical_cases.json").write_text(json.dumps(cases, indent=1))
        summary["cases"] = len(cases)
    return summary


def cbioportal(out: Path, studies: list[str], dry: bool) -> None:
    d = out / "_cbioportal"
    d.mkdir(parents=True, exist_ok=True)
    for s in studies:
        dest = d / f"{s}.tar.gz"
        if dry:
            h = requests.head(f"{DATAHUB}/{s}.tar.gz", verify=verify(), timeout=60)
            print(f"  cBioPortal {s:30s} {int(h.headers.get('content-length', 0)) / 1024 ** 2:8.1f} MB", flush=True)
            continue
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  cBioPortal {s}: present", flush=True)
            continue
        r = _get(f"{DATAHUB}/{s}.tar.gz", stream=True)
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        tmp.rename(dest)
        print(f"  cBioPortal {s}: {dest.stat().st_size / 1024 ** 2:.1f} MB", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--projects", nargs="+", default=PROJECTS)
    ap.add_argument("--out", default="data/target")
    ap.add_argument("--no-methylation", action="store_true")
    ap.add_argument("--no-cbioportal", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    types = {k: v for k, v in DATA_TYPES.items() if not (a.no_methylation and k == "Methylation Beta Value")}
    allsum = {}
    for pid in a.projects:
        allsum[pid] = project(pid, out, types, a.dry_run)
    if not a.no_cbioportal:
        cbioportal(out, CBIO_STUDIES, a.dry_run)
    if not a.dry_run:
        (out / "download_summary.json").write_text(json.dumps({"projects": allsum, "failed": FAILED}, indent=1))
    if FAILED:
        print(f"\n{len(FAILED)} batch(es) failed; rerun to retry them:\n  " + "\n  ".join(FAILED), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
