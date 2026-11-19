"""Trajectory digest: deterministic, and every cited evidence call links to a row that exists.

Runs on finished v2 episodes on disk (results/ is git-ignored); skipped when there are none.
"""
import glob
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "report"))

EPS = sorted(d for d in glob.glob(str(ROOT / "results/v2/**/g*_s*"), recursive=True)
             if Path(d).is_dir() and (Path(d) / f"{Path(d).name}.json").exists()
             and (Path(d) / "events.jsonl").exists())


@pytest.mark.skipif(not EPS, reason="no finished v2 episodes on disk")
def test_digest_deterministic_and_linked():
    import trajectory_digest as td
    for d in EPS[:5]:
        a, b = td.build(Path(d)), td.build(Path(d))
        ja, jb = (json.dumps(x, indent=1, sort_keys=True, ensure_ascii=False) for x in (a, b))
        assert ja == jb, d
        ha, hb = td.render(a), td.render(b)
        assert ha == hb, d
        assert a["schema"] == "trajectory-digest/1"
        ids = set(re.findall(r'id="call-(\d+)"', ha))
        hrefs = set(re.findall(r'href="#call-(\d+)"', ha))
        assert hrefs <= ids, (d, sorted(hrefs - ids))
        # every executed call has a row, numbered 1..n without gaps
        nums = [r["call"] for r in a["calls"] if r["call"] is not None]
        assert nums == list(range(1, len(nums) + 1)), d
        # every evidence step cited at a checkpoint is an existing call row
        for r in a["calls"]:
            for s in ((r.get("checkpoint") or {}).get("identity") or {}).get("evidence_steps") or []:
                assert str(s) in ids, (d, r["call"], s)
