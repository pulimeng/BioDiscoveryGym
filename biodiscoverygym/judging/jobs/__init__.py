"""Judge jobs. Add one: subclass judging.items.Job in a new module and register it here."""
from biodiscoverygym.judging.jobs.evidence_support import EvidenceSupport

JOBS = {EvidenceSupport.name: EvidenceSupport}


def get_job(name: str):
    if name not in JOBS:
        raise SystemExit(f"unknown job {name!r}; available: {sorted(JOBS)}")
    return JOBS[name]()
