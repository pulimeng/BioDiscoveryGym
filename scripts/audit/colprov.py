"""Column provenance at replay: which source data columns each pandas object / array was built from.

Used by scripts/audit/methods.py, offline only (it patches pandas while a recorded episode re-runs; the
live run is never touched). Answers "which data columns reached this analysis method", including columns
the agent derived under new names:

    X = pd.DataFrame(index=cl.index)
    X["mrd"] = yn(cl["MRD at end of course 1"]).fillna(0)     # X["mrd"] <- clinical:MRD at end of course 1
    CoxPHFitter().fit(X.join(outcome), "time_days", "event")   # the fit receives that source column

Sources are (channel, column) pairs of the episode's data variables (clinical, expression, outcome, ...).
Propagation:
  - selection: df["c"], df[[...]], .loc / .iloc / .filter keep the per-column sources of the parent;
  - element-wise ops, casts, maps, fillna on a series keep its sources (pandas __finalize__);
  - frame -> series reductions over columns (df.mean(axis=1)) take the union of the frame's sources;
  - assignment X["new"] = series_or_array records the value's sources under the new column;
  - joins / merges / concats keep each column's sources by name;
  - conversion to numpy (.values, np.asarray, what sklearn / lifelines do) tags the array.
A channel with more than CAP source columns in one object is recorded as "<channel>:*" (all of it).
Limits: numpy-only arithmetic on an array after conversion keeps no sources (pandas ops do); Python
lists built from data lose them.
"""
from __future__ import annotations

import weakref

import numpy as np
import pandas as pd

CAP = 500


class Store:
    """id -> (weakref, sources). Frames: {column: frozenset(sources)}; series / arrays: frozenset(sources)."""

    def __init__(self):
        self._d: dict[int, tuple] = {}

    def put(self, obj, val) -> None:
        if not val:
            return
        try:
            self._d[id(obj)] = (weakref.ref(obj), val)
        except TypeError:
            pass

    def get(self, obj):
        hit = self._d.get(id(obj))
        if hit and hit[0]() is obj:
            return hit[1]
        if isinstance(obj, np.ndarray):            # a view of a tagged array
            base = obj.base
            for _ in range(6):
                if not isinstance(base, np.ndarray):
                    break
                hit = self._d.get(id(base))
                if hit and hit[0]() is base:
                    return hit[1]
                base = base.base
        return None

    def prune(self) -> None:
        self._d = {k: v for k, v in self._d.items() if v[0]() is not None}


STORE = Store()


def _cap(srcs) -> frozenset:
    by: dict[str, set] = {}
    for ch, c in srcs:
        by.setdefault(ch, set()).add(c)
    out = set()
    for ch, cs in by.items():
        out |= {(ch, "*")} if ("*" in cs or len(cs) > CAP) else {(ch, c) for c in cs}
    return frozenset(out)


def sources_of(obj) -> frozenset:
    """All source columns an object carries (union over a frame's columns)."""
    v = STORE.get(obj)
    if v is None:
        return frozenset()
    if isinstance(v, dict):
        return _cap(frozenset().union(*v.values())) if v else frozenset()
    return v


def seed(frame: pd.DataFrame, channel: str) -> None:
    """A data variable as loaded: each column is its own source."""
    STORE.put(frame, {c: frozenset({(channel, str(c))}) for c in frame.columns})


def _inputs(other) -> list:
    if other is None:
        return []
    if isinstance(other, (pd.DataFrame, pd.Series)):
        return [other]
    objs = getattr(other, "objs", None)
    if objs is not None:
        return list(objs)
    return [v for n in ("left", "right", "obj") if isinstance(v := getattr(other, n, None), (pd.DataFrame, pd.Series))]


def _propagate(out, other) -> None:
    ins = [(o, STORE.get(o)) for o in _inputs(other)]
    ins = [(o, v) for o, v in ins if v]
    if not ins:
        return
    if isinstance(out, pd.DataFrame):
        cols: dict = {}
        for o, v in ins:
            if isinstance(v, dict):
                for c in out.columns:
                    if c in v:
                        cols[c] = cols.get(c, frozenset()) | v[c]
                if not cols and len(v) == len(out.columns) and isinstance(o, pd.DataFrame):
                    cols = {c: s for c, s in zip(out.columns, v.values())}     # renamed / set_axis: by position
            elif isinstance(o, pd.Series) and o.name in out.columns:
                cols[o.name] = cols.get(o.name, frozenset()) | v                # to_frame, concat of series
        if cols:
            STORE.put(out, cols)
    elif isinstance(out, pd.Series):
        s = frozenset()
        for o, v in ins:
            if isinstance(v, dict):
                s |= v.get(out.name, frozenset()) if out.name in v and len(out) == len(o) else frozenset().union(*v.values())
            else:
                s |= v
        STORE.put(out, _cap(s))


_ORIG: dict = {}


def install() -> None:
    """Patch pandas for the replay process (idempotent)."""
    if _ORIG:
        return
    NDFrame = pd.core.generic.NDFrame
    _ORIG["finalize"] = NDFrame.__finalize__
    _ORIG["setitem"] = pd.DataFrame.__setitem__
    _ORIG["array_df"], _ORIG["array_s"] = pd.DataFrame.__array__, pd.Series.__array__
    _ORIG["to_numpy_df"], _ORIG["to_numpy_s"] = pd.DataFrame.to_numpy, pd.Series.to_numpy
    _ORIG["values_df"], _ORIG["values_s"] = pd.DataFrame.values, pd.Series.values

    def finalize(self, other, method=None, **kw):
        out = _ORIG["finalize"](self, other, method=method, **kw)
        try:
            _propagate(out, other)
        except Exception:  # noqa: BLE001 — provenance must never break the agent's code
            pass
        return out

    def setitem(self, key, value):
        _ORIG["setitem"](self, key, value)
        try:
            src = STORE.get(value) if isinstance(value, (pd.Series, pd.DataFrame, np.ndarray)) else None
            if src is not None:
                cur = dict(STORE.get(self) or {}) if isinstance(STORE.get(self), dict) else {}
                if isinstance(src, dict):
                    if isinstance(key, (list, tuple, pd.Index)) and len(key) == len(src):
                        cur.update({k: s for k, s in zip(key, src.values())})
                    else:
                        cur[key] = frozenset().union(*src.values())
                else:
                    for k in (key if isinstance(key, (list, tuple, pd.Index)) else [key]):
                        cur[k] = src
                STORE.put(self, cur)
        except Exception:  # noqa: BLE001
            pass

    def tag_array(obj, arr):
        try:
            s = sources_of(obj)
            if s and isinstance(arr, np.ndarray):
                STORE.put(arr, s)
        except Exception:  # noqa: BLE001
            pass
        return arr

    NDFrame.__finalize__ = finalize
    pd.DataFrame.__setitem__ = setitem
    pd.DataFrame.__array__ = lambda self, *a, **k: tag_array(self, _ORIG["array_df"](self, *a, **k))
    pd.Series.__array__ = lambda self, *a, **k: tag_array(self, _ORIG["array_s"](self, *a, **k))
    pd.DataFrame.to_numpy = lambda self, *a, **k: tag_array(self, _ORIG["to_numpy_df"](self, *a, **k))
    pd.Series.to_numpy = lambda self, *a, **k: tag_array(self, _ORIG["to_numpy_s"](self, *a, **k))
    pd.DataFrame.values = property(lambda self: tag_array(self, _ORIG["values_df"].fget(self)))
    pd.Series.values = property(lambda self: tag_array(self, _ORIG["values_s"].fget(self)))


def args_sources(values) -> frozenset:
    """Source columns carried by a call's argument values (frames, series, arrays; one level of lists)."""
    out = frozenset()
    for v in values:
        if isinstance(v, (list, tuple)):
            for x in v[:50]:
                if isinstance(x, (pd.DataFrame, pd.Series, np.ndarray)):
                    out |= sources_of(x)
        elif isinstance(v, (pd.DataFrame, pd.Series, np.ndarray)):
            out |= sources_of(v)
    return _cap(out)
