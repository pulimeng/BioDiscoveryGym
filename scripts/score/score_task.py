#!/usr/bin/env python3
"""Deterministic outcome score for adapter-staged tasks (aml_relapse, depmap_dependency).

    python scripts/score/score_task.py <episode_dir> [...]

Reads the episode JSON (its `task` and submission) and the answer key the harness wrote after the run;
writes <episode_dir>/score.json and prints it. No model calls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.tasks import get_task  # noqa: E402


def main(argv: list[str]) -> int:
    for d in map(Path, argv):
        ep = json.loads((d / f"{d.name}.json").read_text())
        task = get_task(ep.get("task"))
        sc = task.score(d)
        (d / "score.json").write_text(json.dumps(sc, indent=1))
        print(d.name, json.dumps(sc))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
