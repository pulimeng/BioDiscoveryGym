#!/usr/bin/env python3
"""W3C PROV export + claim -> evidence graph for episodes (biodiscoverygym/provenance.py).

    python scripts/score/provenance.py <episode_dir> [...]

Writes <episode_dir>/prov.json (PROV-JSON) and <episode_dir>/claims.json; prints one summary line per
episode. Deterministic, from the live record only (event log + runtime access record); no model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.provenance import build_prov, check_document, claims_graph, validate_with_prov  # noqa: E402


def main(argv) -> int:
    rc = 0
    for d in map(Path, argv):
        doc = build_prov(d)
        bad = check_document(doc)
        (d / "prov.json").write_text(json.dumps(doc, indent=1, default=str))
        g = claims_graph(d)
        (d / "claims.json").write_text(json.dumps(g, indent=1, default=str))
        n = validate_with_prov(doc)
        print(json.dumps({"episode": d.name, "nodes": {k: len(doc.get(k, {})) for k in ("entity", "activity", "agent")},
                          "structural_errors": len(bad), "prov_package_records": n,
                          "files_hashed": g["files_hashed"], "checks": g["summary"]}))
        rc |= bool(bad)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
