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
  - element-wise ops, casts, maps, fillna on a series keep its sources (pandas __finalize__); binary operators
    (a + b, a > b, a & b) take the sources of both operands (pandas keeps only the left one; patched 2026-12-15);
  - frame -> series reductions over columns (df.mean(axis=1)) take the union of the frame's sources;
  - assignment X["new"] = series_or_array records the value's sources under the new column;
  - joins / merges / concats keep each column's sources by name;
  - conversion to numpy (.values, np.asarray, what sklearn / lifelines do) tags the array;
  - constructors that bypass __finalize__ take their input's sources: get_dummies (each dummy column from
    the column it encodes), cut, qcut, factorize, to_numeric, .cat.codes, Series.to_frame, np.where,
    np.select;
  - assigning df.columns = [...] keeps each column's sources by position.
Every source column is kept by name, with no cap: a whole-channel screen lists every gene it received, so a
count of columns analysed does not depend on whether the agent looped over genes or passed the matrix.
A view of a converted array (arr.T) is matched through numpy's memory owner, only when the view covers
the whole owner (a transpose or reshape); a slice of an untagged view is not credited.
Limits: numpy-only arithmetic on an array after conversion keeps no sources (pandas ops do); Python
lists built from data lose them.
"""
from __future__ import annotations

import weakref

import numpy as np
import pandas as pd

class Store:
    """id -> (weakref, sources). Frames: {column: frozenset(sources)}; series / arrays: frozenset(sources)."""

    def __init__(self):
        self._d: dict[int, tuple] = {}
        self._u: dict[int, tuple] = {}
        self._own: dict[int, tuple] = {}   # memory owners of fully-covering tagged arrays

    def put(self, obj, val) -> None:
        if not val:
            return
        try:
            self._d[id(obj)] = (weakref.ref(obj), val)
        except TypeError:
            pass

    def put_owner(self, owner: np.ndarray, val) -> None:
        try:
            self._own[id(owner)] = (weakref.ref(owner), val)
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
                # numpy points a view at the memory owner, not at the array it was taken from: a view of
                # the whole owner (a transpose, a reshape) carries what the owner holds; a slice does not
                hit = self._own.get(id(base))
                if hit and hit[0]() is base and obj.size == base.size:
                    return hit[1]
                base = base.base
        return None

    def union(self, obj, v: dict) -> frozenset:
        """All sources of a frame (cached per object and column count: wide frames are unioned once)."""
        hit = self._u.get(id(obj))
        if hit and hit[0]() is obj and hit[1] == (len(v), id(v)):
            return hit[2]
        u = frozenset().union(*v.values()) if v else frozenset()
        try:
            self._u[id(obj)] = (weakref.ref(obj), (len(v), id(v)), u)
        except TypeError:
            pass
        return u

    def prune(self) -> None:
        self._d = {k: v for k, v in self._d.items() if v[0]() is not None}
        self._u = {k: v for k, v in self._u.items() if v[0]() is not None}
        self._own = {k: v for k, v in self._own.items() if v[0]() is not None}


STORE = Store()


def sources_of(obj) -> frozenset:
    """All source columns an object carries (union over a frame's columns)."""
    v = STORE.get(obj)
    if v is None:
        return frozenset()
    if isinstance(v, dict):
        return STORE.union(obj, v)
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
        STORE.put(out, s)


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
                own = arr.base
                while isinstance(own, np.ndarray) and isinstance(own.base, np.ndarray):
                    own = own.base
                if isinstance(own, np.ndarray) and own.size == arr.size:
                    STORE.put_owner(own, s)
        except Exception:  # noqa: BLE001
            pass
        return arr

    # constructors that build new objects without pandas' __finalize__: sources are attached from their input
    def tag(out, srcs):
        try:
            if srcs:
                if isinstance(out, pd.DataFrame):
                    STORE.put(out, {c: srcs for c in out.columns})
                elif isinstance(out, (pd.Series, np.ndarray)):
                    STORE.put(out, srcs)
        except Exception:  # noqa: BLE001
            pass
        return out

    def get_dummies(data, *a, **k):
        out = _ORIG["get_dummies"](data, *a, **k)
        try:
            if isinstance(data, pd.Series):
                tag(out, sources_of(data))
            elif isinstance(data, pd.DataFrame) and isinstance(STORE.get(data), dict) and isinstance(out, pd.DataFrame):
                src, sep = STORE.get(data), k.get("prefix_sep", "_")
                pre = k.get("prefix")
                names = {c: (pre.get(c, c) if isinstance(pre, dict) else c) for c in data.columns}
                if isinstance(pre, (list, tuple)):
                    enc = k.get("columns") or [c for c in data.columns if c not in out.columns]
                    names.update(dict(zip(enc, pre)))
                cols = {}
                for oc in out.columns:
                    if oc in src and oc in data.columns:
                        cols[oc] = src[oc]                       # passed through unchanged
                        continue
                    hits = [c for c in data.columns if str(oc).startswith(f"{names[c]}{sep}")]
                    if isinstance(pre, str):
                        hits = [c for c in (k.get("columns") or data.columns) if c not in out.columns]
                    if hits:
                        best = max(len(str(names[c])) for c in hits)
                        cols[oc] = frozenset().union(*(src.get(c, frozenset()) for c in hits
                                                       if len(str(names[c])) == best or isinstance(pre, str)))
                if cols:
                    STORE.put(out, cols)
        except Exception:  # noqa: BLE001
            pass
        return out

    def from_input(name):
        def f(x, *a, **k):
            out = _ORIG[name](x, *a, **k)
            srcs = sources_of(x) if isinstance(x, (pd.Series, pd.DataFrame, np.ndarray)) else frozenset()
            if isinstance(out, tuple):
                tag(out[0], srcs)
            else:
                tag(out, srcs)
            return out
        return f

    def from_args(name):
        def f(*a, **k):
            out = _ORIG[name](*a, **k)
            tag(out, args_sources(list(a) + list(k.values())))
            return out
        return f

    def to_frame(self, *a, **k):
        out = _ORIG["to_frame"](self, *a, **k)
        tag(out, sources_of(self))
        return out

    def factorize_m(self, *a, **k):
        out = _ORIG["factorize_m"](self, *a, **k)
        tag(out[0], sources_of(self))
        return out

    cat = pd.core.arrays.categorical.CategoricalAccessor
    _ORIG["cat_codes"] = cat.codes
    _ORIG["to_frame"], _ORIG["factorize_m"] = pd.Series.to_frame, pd.Series.factorize
    for n in ("get_dummies", "cut", "qcut", "factorize", "to_numeric"):
        _ORIG[n] = getattr(pd, n)
    for n in ("where", "select"):
        _ORIG["np_" + n] = getattr(np, n)
    pd.get_dummies = get_dummies
    pd.cut, pd.qcut, pd.factorize = from_input("cut"), from_input("qcut"), from_input("factorize")
    pd.to_numeric = from_input("to_numeric")             # found in e2_b1 (Sonnet: MRD %, WBC)
    np.where, np.select = from_args("np_where"), from_args("np_select")
    pd.Series.to_frame, pd.Series.factorize = to_frame, factorize_m
    _ORIG["cat_init"] = cat.__init__

    def cat_init(self, data, *a, **k):                    # the accessor keeps the array, not the series
        _ORIG["cat_init"](self, data, *a, **k)
        try:
            object.__setattr__(self, "_bdg_src", sources_of(data))
        except Exception:  # noqa: BLE001
            pass

    cat.__init__ = cat_init
    cat.codes = property(lambda self: tag(_ORIG["cat_codes"].fget(self), getattr(self, "_bdg_src", frozenset())))

    # `df.columns = [...]` relabels in place without __finalize__: carry each column's sources by position
    # (found in e2_b1, Sonnet s_aml_s11: renamed columns were dropped from sub-frames and a single renamed
    # column was credited with the whole frame)
    _ORIG["columns"] = pd.DataFrame.__dict__["columns"]

    class _Columns:
        def __get__(self, obj, typ=None):
            return _ORIG["columns"].__get__(obj, typ)

        def __set__(self, obj, value):
            old = list(_ORIG["columns"].__get__(obj, type(obj)))
            _ORIG["columns"].__set__(obj, value)
            try:
                cur = STORE.get(obj)
                new = list(_ORIG["columns"].__get__(obj, type(obj)))
                if isinstance(cur, dict) and len(old) == len(new):
                    STORE.put(obj, {n: cur[o] for o, n in zip(old, new) if o in cur})
            except Exception:  # noqa: BLE001
                pass

    # binary operators: pandas finalizes the result from the LEFT operand only, so `a + b` lost b's columns (a
    # score summed over genes traced to the first gene; found 2026-12-15 by tests/test_evaluations.py). The right
    # operand's sources are added: to a series result in full; to a frame column-wise for a frame operand, else to
    # every column.
    def binop(name, cls):
        orig = getattr(cls, name)
        _ORIG[(cls.__name__, name)] = orig

        def f(self, other, op, *a, **k):
            out = orig(self, other, op, *a, **k)
            try:
                so = sources_of(other) if isinstance(other, (pd.Series, pd.DataFrame, np.ndarray)) else frozenset()
                if so:
                    cur = STORE.get(out)
                    if isinstance(out, pd.Series):
                        base = (cur if isinstance(cur, frozenset) else
                                frozenset().union(*cur.values()) if isinstance(cur, dict) else frozenset())
                        STORE.put(out, base | so)
                    elif isinstance(out, pd.DataFrame):
                        cols = dict(cur) if isinstance(cur, dict) else {}
                        ov = STORE.get(other) if isinstance(other, pd.DataFrame) else None
                        # a series aligned to the columns (a per-column statistic: df - df.mean()) carries the union
                        # of every column's sources; each column then takes only the sources with its own label
                        by_col = (isinstance(other, pd.Series) and len(out.columns) > 0 and
                                  sum(c in other.index for c in out.columns) * 2 >= len(out.columns))
                        # sources indexed by column label once (a scan per column was columns x sources:
                        # 19,562^2 comparisons per `df - df.mean()` on the expression matrix; fixed 2026-12-16)
                        own: dict = {}
                        if by_col:
                            for x in so:
                                own.setdefault(x[1], set()).add(x)
                        for c in out.columns:
                            add = (ov.get(c, frozenset()) if isinstance(ov, dict) else
                                   frozenset(own.get(c, ())) if by_col else so)
                            cols[c] = cols.get(c, frozenset()) | add
                        STORE.put(out, cols)
            except Exception:  # noqa: BLE001
                pass
            return out
        setattr(cls, name, f)

    for _cls in (pd.Series, pd.DataFrame):
        for _n in ("_arith_method", "_cmp_method", "_logical_method",     # operators
                   "_flex_arith_method", "_flex_cmp_method", "_flex_method"):  # df.sub(s, axis=0) and the like
            if hasattr(_cls, _n):
                binop(_n, _cls)

    pd.DataFrame.columns = _Columns()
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
    return out
