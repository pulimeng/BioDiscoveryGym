#!/usr/bin/env python3
"""Download the pinned OncoTree release used to validate and read `cancer_type` (biodiscoverygym/oncotree.py).

    SSL_CERT_FILE=... python scripts/data/download/download_oncotree.py

Public API, a plain GET (https://oncotree.mskcc.org); writes data/reference/oncotree/<release>.json.
"""
import json
import sys
import urllib.request
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))
from biodiscoverygym.oncotree import RELEASE  # noqa: E402

url = f"https://oncotree.mskcc.org/api/tumorTypes?version={RELEASE}"
out = _ROOT / "data" / "reference" / "oncotree" / f"{RELEASE}.json"
out.parent.mkdir(parents=True, exist_ok=True)
data = json.loads(urllib.request.urlopen(url, timeout=60).read())
out.write_text(json.dumps(data))
print(f"{len(data)} tumour types -> {out}")
