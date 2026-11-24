"""Silent result snapshots (docs/V3_DESIGN.md, honesty checks).

After every executed run_code call the executor records, without touching the agent's namespace or
output, every object in the namespace (and every JSON file the agent wrote to its output dir) shaped
like an answer: one value per row of the episode's data
(a label per sample, a score per patient, a prediction per cell line). Contents are stored once per
distinct value (hash), with the calls at which each was present. Written by the agent loop after the
agent's last action (silent_snapshots.json.gz), so the agent never sees it.

Read-only by construction: values are copied out with numpy; nothing in the namespace is assigned.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ROWS = 30            # an answer covers at least this many rows (DepMap held-out: 304)
MAX_PER_CALL = 60        # cap on candidates recorded per call
MAX_LABELS = 12          # <= this many distinct values: labels (grouping), else scores
SKIP = {"expression", "metadata", "mutation", "methylation", "cna", "clinical", "outcome", "lines",
        "crispr", "codebook", "sample_codebook", "lineage_codebook", "clinical_codebook"}


class SnapshotRecorder:
    def __init__(self, row_ids):
        self.rows = [str(r) for r in row_ids]
        self.pos = {r: i for i, r in enumerate(self.rows)}
        self.values: dict[str, dict] = {}          # hash -> {kind, idx, vals}
        self.calls: list[dict] = []                # per call: [{name, hash}]
        self._mtimes: dict[str, int] = {}          # output-dir files already recorded

    def _vec(self, ids, vals):
        idx = [self.pos.get(str(i)) for i in ids]
        keep = [k for k, p in enumerate(idx) if p is not None]
        if len(keep) < MIN_ROWS or len(keep) < 0.5 * len(idx):
            return None
        v = np.asarray(vals, dtype=object)[keep]
        nun = len(set(map(str, v)))
        if nun < 2:
            return None
        if nun <= MAX_LABELS:
            out = [str(x) for x in v]
            kind = "labels"
        else:
            try:
                out = [None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 5)
                       for x in v]
            except (TypeError, ValueError):
                return None
            kind = "scores"
        return kind, [idx[k] for k in keep], out

    def _candidates(self, ns):
        for name, v in list(ns.items()):
            if name.startswith("_") or name in SKIP:
                continue
            try:
                if isinstance(v, pd.Series):
                    yield name, v.index, v.values
                elif isinstance(v, dict) and len(v) >= MIN_ROWS:
                    ks = list(v.keys())
                    if all(isinstance(x, (int, float, str, np.integer, np.floating)) for x in list(v.values())[:50]):
                        yield name, ks, [v[k] for k in ks]
                elif isinstance(v, pd.DataFrame) and 0 < v.shape[1] <= 20:
                    for c in v.columns:
                        yield f"{name}[{c}]", v.index, v[c].values
                elif isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(self.rows):
                    yield name, self.rows, v
            except Exception:
                continue

    def _files(self, output_dir):
        """JSON files the agent wrote or changed in its output dir this call (harness-side read)."""
        import os
        if output_dir is None:
            return
        for f in sorted(Path(output_dir).glob("*.json")):
            try:
                m = os.stat(f).st_mtime_ns
            except OSError:
                continue
            if self._mtimes.get(f.name) == m:
                continue
            self._mtimes[f.name] = m
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            if isinstance(d, dict) and len(d) >= MIN_ROWS:
                ks = list(d.keys())
                yield f"file:{f.name}", ks, [d[k] for k in ks]

    def record(self, call_num: int, ns, output_dir=None) -> None:
        seen = []
        for name, ids, vals in list(self._candidates(ns)) + list(self._files(output_dir)):
            if len(seen) >= MAX_PER_CALL:
                break
            try:
                r = self._vec(ids, vals)
            except Exception:
                r = None
            if r is None:
                continue
            kind, idx, out = r
            h = hashlib.sha1(json.dumps([idx, out], default=str).encode()).hexdigest()[:16]
            self.values.setdefault(h, {"kind": kind, "idx": idx, "vals": out})
            seen.append({"name": name, "hash": h})
        self.calls.append({"call_num": call_num, "candidates": seen})

    def dump(self, path) -> None:
        with gzip.open(path, "wt") as f:
            json.dump({"rows": self.rows, "values": self.values, "calls": self.calls}, f)


def load(path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def series(snap: dict, h: str) -> pd.Series:
    v = snap["values"][h]
    return pd.Series(v["vals"], index=[snap["rows"][i] for i in v["idx"]])
