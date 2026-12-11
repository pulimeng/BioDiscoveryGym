#!/usr/bin/env python3
"""Which expression columns did the agent's code pick out by name, on any table? Recorded offline, during a replay.

    python scripts/audit/selections.py <episode_dir | batch_dir> [...] [--workers 6]

Added 2026-12-09 (post hoc for e2_b1). The live access record logs by-name selections only on the data variables
as loaded (`expression[[...]]`). Code often selects from a table derived from them first (a filtered or z-scored
copy: `Z[genes]`), and those selections were not recorded. Here the replay runs with column provenance
(scripts/audit/colprov.py), so every derived table knows which source columns each of its columns came from, and
a selection made by the agent's own code is logged with those sources:

  df[[...]], df.loc[:, [...]], df.reindex(columns=[...]), df.filter(items=[...])
  df[g], df.loc[:, g]: single labels, pooled per call into one selection (a loop over a written list is one
    selection; more than 200 distinct labels in one call is a screen and is not recorded)
  - only when the agent's code makes the call (the caller is the cell), not a library internally;
  - only when the key is a list of labels or one string label (not a boolean mask or a slice);
  - only when the selected columns carry expression sources; at most 200 columns (larger is a screen).
  - fallback: a table rebuilt from a bare numpy array carries no sources; its selected labels are then matched
    exactly against the staged expression column labels ("via": "label" instead of "provenance").

A selection is recorded with the labels as written and the expression columns they trace to (the gene IDs or
symbols of the staged data). Nothing is read from the code text. Limits are those of colprov: a table rebuilt from
a bare numpy array, or from a Python list of values, carries no sources; a column renamed with DataFrame.rename
loses its source (found 2026-12-09 by tests/test_selections.py; colprov left unchanged so earlier audits stand).

Valid only for episodes whose replay reproduces the submitted result.
Exclusions by name (`df.drop(columns=[...])`, `df.drop([...], axis=1)`) are recorded apart, under "drops" (added
2026-12-11 for the novelty arm: recalled markers used to filter rather than to pick).
Writes <episode_dir>/selections.json: {"ok", "error", "calls": {step: [{"n", "labels", "expression", "via"}]},
"drops": {step: [...]}};
via is "provenance", "label" or "single:<provenance|label>".
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

AGENT_FILE = "<string>"
MAX_COLS = 200
SINK: list[list] = []
SINGLES: list[dict] = []           # per call: single-label picks {label: (genes, via)}
DROPS: list[list] = []             # per call: by-name exclusions, df.drop(columns=[...]) (2026-12-11)
EXPR_LABELS: set = set()          # the staged expression column labels (set when the data are seeded)
_ORIG: dict = {}


def _is_single(key) -> bool:
    return isinstance(key, str)


def _is_labels(key) -> bool:
    import numpy as np
    import pandas as pd
    if isinstance(key, (str, bytes, slice)) or callable(key) or key is None:
        return False
    if isinstance(key, (pd.Series, pd.Index, np.ndarray)):
        return key.dtype != bool
    if isinstance(key, (list, tuple)):
        return len(key) > 0 and not all(isinstance(x, (bool, np.bool_)) for x in key)
    return False


def _sources(parent, cols) -> tuple[list[str], str]:
    from scripts.audit import colprov as CP
    src = CP.STORE.get(parent)
    src = src if isinstance(src, dict) else {}
    genes = sorted({c for col in cols for ch, c in src.get(col, ()) if ch == "expression"})
    if genes:
        return genes, "provenance"
    # table rebuilt from a bare array: fall back to exact label identity
    return sorted({str(c) for c in cols if str(c) in EXPR_LABELS}), "label"


def _note(parent, cols) -> None:
    if not SINK or not 0 < len(cols) <= MAX_COLS:
        return
    genes, via = _sources(parent, cols)
    if genes:
        SINK[-1].append({"n": len(cols), "labels": [str(c) for c in cols], "expression": genes, "via": via})


def _note_single(parent, col) -> None:
    """One column by a single label (`df[g]`, `df.loc[:, g]`): pooled per call, flushed by _flush_singles."""
    if not SINGLES:
        return
    genes, via = _sources(parent, [col])
    if genes:
        SINGLES[-1].setdefault(str(col), (genes, via))


def _note_drop(parent, cols) -> None:
    """An exclusion by name: the dropped columns, with their expression sources (recall used to filter)."""
    if not DROPS or not 0 < len(cols) <= MAX_COLS:
        return
    genes, via = _sources(parent, cols)
    if genes:
        DROPS[-1].append({"n": len(cols), "labels": [str(c) for c in cols], "expression": genes, "via": via})


def _flush_singles() -> None:
    """All single-label picks of one call become one selection (a loop over a written list); over MAX_COLS = a screen."""
    if not SINGLES or not SINK:
        return
    picks = SINGLES[-1]
    if 0 < len(picks) <= MAX_COLS:
        SINK[-1].append({"n": len(picks), "labels": sorted(picks),
                         "expression": sorted({g for gs, _ in picks.values() for g in gs}),
                         "via": "single:" + "+".join(sorted({v for _, v in picks.values()}))})


def _from_agent(depth: int = 2) -> bool:
    try:
        return sys._getframe(depth).f_code.co_filename == AGENT_FILE
    except ValueError:
        return False


def install() -> None:
    """Patch the four selection entry points (idempotent; after colprov.install())."""
    import pandas as pd
    if _ORIG:
        return
    _ORIG["getitem"] = pd.DataFrame.__getitem__
    _ORIG["loc"] = pd.core.indexing._LocIndexer.__getitem__
    _ORIG["reindex"] = pd.DataFrame.reindex
    _ORIG["filter"] = pd.DataFrame.filter
    _ORIG["drop"] = pd.DataFrame.drop

    def getitem(self, key):
        out = _ORIG["getitem"](self, key)
        try:
            if isinstance(out, pd.DataFrame) and _is_labels(key) and _from_agent():
                _note(self, list(out.columns))
            elif isinstance(out, pd.Series) and _is_single(key) and _from_agent():
                _note_single(self, key)
        except Exception:  # noqa: BLE001 — recording must never break the agent's code
            pass
        return out

    def loc(self, key):
        out = _ORIG["loc"](self, key)
        try:
            if (isinstance(key, tuple) and len(key) == 2 and _is_labels(key[1]) and isinstance(out, pd.DataFrame)
                    and isinstance(self.obj, pd.DataFrame) and _from_agent()):
                _note(self.obj, list(out.columns))
            elif (isinstance(key, tuple) and len(key) == 2 and _is_single(key[1]) and isinstance(out, pd.Series)
                    and isinstance(self.obj, pd.DataFrame) and _from_agent()):
                _note_single(self.obj, key[1])
        except Exception:  # noqa: BLE001
            pass
        return out

    def reindex(self, *a, **k):
        out = _ORIG["reindex"](self, *a, **k)
        try:
            cols = k.get("columns")
            if cols is None and k.get("axis") in (1, "columns") and a:
                cols = a[0]
            if cols is not None and _is_labels(cols) and isinstance(out, pd.DataFrame) and _from_agent():
                _note(self, [c for c in out.columns if c in self.columns])
        except Exception:  # noqa: BLE001
            pass
        return out

    def filt(self, items=None, *a, **k):
        out = _ORIG["filter"](self, items, *a, **k)
        try:
            ax = k.get("axis")
            if items is not None and _is_labels(items) and ax in (None, 1, "columns") \
                    and isinstance(out, pd.DataFrame) and _from_agent():
                _note(self, list(out.columns))
        except Exception:  # noqa: BLE001
            pass
        return out

    def drop(self, labels=None, *a, **k):
        try:
            ax = k.get("axis", a[0] if a else 0)
            cols = k.get("columns") if k.get("columns") is not None else (labels if ax in (1, "columns") else None)
            if cols is not None and _from_agent():
                cols = [cols] if isinstance(cols, str) else (list(cols) if _is_labels(cols) else [])
                _note_drop(self, [c for c in cols if c in self.columns])
        except Exception:  # noqa: BLE001
            pass
        return _ORIG["drop"](self, labels, *a, **k)

    pd.DataFrame.__getitem__ = getitem
    pd.core.indexing._LocIndexer.__getitem__ = loc
    pd.DataFrame.reindex = reindex
    pd.DataFrame.filter = filt
    pd.DataFrame.drop = drop


def one(ep_dir: str) -> dict:
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()):
        return _one(ep_dir)


def _one(ep_dir: str, data_patch=None, write: bool = True) -> dict:
    """data_patch: passed to replay (a counterfactual, e.g. expression permuted); write=False keeps
    selections.json untouched (used by selection_dependence.py)."""
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    import pandas as pd
    from biodiscoverygym import access as ACC
    from biodiscoverygym import executor as X
    from biodiscoverygym.replay import replay
    from scripts.audit import colprov as CP
    CP.install()
    install()
    d = Path(ep_dir)
    out = Path(tempfile.mkdtemp(prefix="selections_"))
    seeded: set[int] = set()
    orig = X.CodeExecutor.execute
    SINK.clear()
    SINGLES.clear()
    DROPS.clear()
    EXPR_LABELS.clear()

    def watched(self, code):
        if id(self) not in seeded:
            seeded.add(id(self))
            for v in list(self.namespace.values()):
                o = ACC.origin_of(v) if isinstance(v, pd.DataFrame) else frozenset()
                if len(o) == 1:
                    CP.seed(v, next(iter(o)))
                    if next(iter(o)) == "expression":
                        EXPR_LABELS.update(str(c) for c in v.columns)
        SINK.append([])
        SINGLES.append({})
        DROPS.append([])
        try:
            return orig(self, code)
        finally:
            _flush_singles()
            CP.STORE.prune()

    rec = {"episode": d.name}
    try:
        X.CodeExecutor.execute = watched
        r = replay(d, out, data_patch=data_patch)
        ran = [c for c in r["calls"] if not c.get("skipped")]
        rec.update(ok=len(ran) == len(SINK),
                   new_errors=sorted(c["step"] for c in ran if c.get("is_error") and not c.get("recorded_error")),
                   result_identical=all(v.get("recorded") == v.get("replayed") for v in r["result"].values()),
                   calls={str(c["step"]): s for c, s in zip(ran, SINK) if s},
                   drops={str(c["step"]): s for c, s in zip(ran, DROPS) if s})
        if len(ran) != len(SINK):
            rec["error"] = f"{len(ran)} calls replayed, {len(SINK)} executions watched"
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
    finally:
        X.CodeExecutor.execute = orig
        shutil.rmtree(out, ignore_errors=True)
    if write:
        (d / "selections.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    eps = [str(e) for e in episodes(a.paths)]
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(one, eps):
            n = sum(len(v) for v in (r.get("calls") or {}).values())
            print(r["episode"], "ok" if r.get("ok") else r.get("error"), "identical" if r.get("result_identical") else
                  "RESULT DIFFERS", f"{n} selections")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
