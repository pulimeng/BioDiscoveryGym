"""Runtime access logging: which data channels the agent's code actually USES, per run_code call.

Why runtime: reading the code text after the fact misses aliasing across calls (`X = mutation.T` in
call 3, `KMeans().fit(X)` in call 9) and over-counts generous name-flow. Here the data objects carry an
origin tag that pandas itself propagates, and use is recorded while the code runs.

Mechanics (invisible to the agent: same values, same printing, same type name):
- Each data channel is loaded as a pandas subclass (TaggedFrame / TaggedSeries) whose `_bdg_origin` is
  a frozenset of channel names. pandas carries the subclass and the tag through its own operations
  (`__finalize__`); merges and concats take the union of their inputs' origins.
- USE is recorded when a tagged object takes part in creating another object (any pandas operation)
  or is converted to numpy (`np.asarray`, `.values`, `.to_numpy`; what sklearn / scipy / lifelines do).
  numpy arrays produced that way are registered with their origin, so a later call that uses such an
  array (by any variable name) is credited too, by object identity, not by name.
- Files opened during a call are recorded through a process-wide audit hook (`open` events), active
  only while the executor runs agent code.

Two levels, both recorded per call:
- EXACT: pandas operations / numpy conversion on tagged data, and numpy arrays traced back to the data
  by identity (the conversion's output, or views of it).
- DERIVED (upper bound): a numpy array newly bound in a call that is not traceable by identity (e.g.
  `Xs = StandardScaler().fit_transform(X)`) inherits the channels that call used exactly; later calls
  using it are credited under `used_derived`. This over-approximates when a call used several
  channels, which is why it is kept apart from `used`.

Limits (stated, not hidden): plain Python lists built from data lose the origin; referencing a data
frame without any operation on it (`mutation is not None`) is "referenced", not "used".
"""
from __future__ import annotations

import sys
import weakref

import numpy as np
import pandas as pd

ORIGIN = "_bdg_origin"


class _Recorder:
    """Per-call accumulator; the executor resets it before each call and reads it after."""

    def __init__(self):
        self.active = False
        self.used: set[str] = set()
        self.files: list[str] = []
        self._arrays: dict[int, tuple[weakref.ref, frozenset, bool]] = {}   # id -> (ref, origin, exact)

    def note(self, origin) -> None:
        if self.active and origin:
            self.used.update(origin)

    def register_array(self, arr, origin, exact: bool = True) -> None:
        if not origin or not isinstance(arr, np.ndarray):
            return
        try:
            self._arrays[id(arr)] = (weakref.ref(arr), frozenset(origin), exact)
        except TypeError:
            pass

    def array_hit(self, arr):
        """(origin, exact) of an array or of the array it is a view of; (empty, True) if unknown."""
        a = arr
        for _ in range(8):                      # walk the view chain (.base)
            hit = self._arrays.get(id(a))
            if hit and hit[0]() is a:
                return hit[1], hit[2]
            a = getattr(a, "base", None)
            if not isinstance(a, np.ndarray):
                break
        return frozenset(), True

    def array_origin(self, arr) -> frozenset:
        return self.array_hit(arr)[0]

    def prune(self) -> None:
        self._arrays = {k: v for k, v in self._arrays.items() if v[0]() is not None}


REC = _Recorder()


def origin_of(obj) -> frozenset:
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return frozenset(getattr(obj, ORIGIN, None) or ())
    if isinstance(obj, np.ndarray):
        return REC.array_origin(obj)
    return frozenset()


def _sources(other) -> list:
    """The input objects pandas passes to __finalize__ (an NDFrame, a concat, or a merge op)."""
    if other is None:
        return []
    if isinstance(other, (pd.DataFrame, pd.Series)):
        return [other]
    objs = getattr(other, "objs", None)              # concat
    if objs is not None:
        return list(objs)
    out = []
    for name in ("left", "right", "obj"):            # merge / join / groupby
        v = getattr(other, name, None)
        if isinstance(v, (pd.DataFrame, pd.Series)):
            out.append(v)
    return out


class _Tagged:
    def __finalize__(self, other, method=None, **kwargs):
        out = super().__finalize__(other, method=method, **kwargs)
        origin = frozenset().union(*(origin_of(o) for o in _sources(other))) if other is not None else frozenset()
        origin = origin | frozenset(getattr(out, ORIGIN, None) or ())
        if origin:
            object.__setattr__(out, ORIGIN, origin)
            REC.note(origin)
        return out

    def __array__(self, *args, **kwargs):
        arr = super().__array__(*args, **kwargs)
        o = origin_of(self)
        REC.note(o)
        REC.register_array(arr, o)
        return arr

    def to_numpy(self, *args, **kwargs):
        arr = super().to_numpy(*args, **kwargs)
        o = origin_of(self)
        REC.note(o)
        REC.register_array(arr, o)
        return arr

    @property
    def values(self):
        arr = super().values
        o = origin_of(self)
        REC.note(o)
        REC.register_array(arr, o)
        return arr


def _noting(name):
    def f(self, *args, **kwargs):
        REC.note(origin_of(self))
        return getattr(super(TaggedSeries, self), name)(*args, **kwargs)
    f.__name__ = name
    return f


class TaggedSeries(_Tagged, pd.Series):
    _metadata = [ORIGIN]
    value_counts = _noting("value_counts")
    tolist = _noting("tolist")
    to_list = _noting("to_list")
    unique = _noting("unique")
    nunique = _noting("nunique")
    to_dict = _noting("to_dict")
    __iter__ = _noting("__iter__")

    @property
    def _constructor(self):
        return TaggedSeries

    @property
    def _constructor_expanddim(self):
        return TaggedFrame


class TaggedFrame(_Tagged, pd.DataFrame):
    _metadata = [ORIGIN]

    @property
    def _constructor(self):
        return TaggedFrame

    @property
    def _constructor_sliced(self):
        return TaggedSeries


# Look exactly like pandas to the agent: type(x), repr(type(x)), df.info() print the pandas names.
for _cls, _mod, _name in ((TaggedFrame, "pandas.core.frame", "DataFrame"),
                          (TaggedSeries, "pandas.core.series", "Series")):
    _cls.__module__, _cls.__name__, _cls.__qualname__ = _mod, _name, _name


def tag(obj, channel: str):
    """A data object as the agent will see it, carrying its channel name."""
    if isinstance(obj, pd.DataFrame):
        t = TaggedFrame(obj, copy=False)
    elif isinstance(obj, pd.Series):
        t = TaggedSeries(obj, copy=False)
    else:
        return obj
    object.__setattr__(t, ORIGIN, frozenset({channel}))
    return t


def _audit(event, args):
    if event != "open" or not REC.active or not args or isinstance(args[0], int):
        return
    try:
        import os
        path = os.fsdecode(args[0])
    except Exception:
        return
    mode = args[1] if len(args) > 1 else "r"
    flags = args[2] if len(args) > 2 else 0
    if isinstance(mode, str) and any(c in mode for c in "wax"):
        return                                   # writes (plots, tables) are not reads of references
    if mode is None and isinstance(flags, int) and flags & 0o3:
        return                                   # os.open for writing
    REC.files.append(path)


_HOOKED = False


def install_audit_hook() -> None:
    global _HOOKED
    if not _HOOKED:
        sys.addaudithook(_audit)
        _HOOKED = True


def names_in(code_obj) -> set[str]:
    """Every name a compiled cell (and its nested functions) can load."""
    out, stack = set(), [code_obj]
    while stack:
        c = stack.pop()
        out.update(c.co_names)
        out.update(c.co_varnames)
        stack.extend(k for k in c.co_consts if hasattr(k, "co_names"))
    return out


def objects_origin(namespace: dict, names: set[str]) -> frozenset:
    """Origins of the objects bound to `names` (identity-based; values in shallow containers too)."""
    o = set()
    for n in names:
        v = namespace.get(n)
        o |= origin_of(v)
        if isinstance(v, (list, tuple)):
            for x in v[:50]:
                o |= origin_of(x)
        elif isinstance(v, dict):
            for x in list(v.values())[:50]:
                o |= origin_of(x)
    return frozenset(o)
