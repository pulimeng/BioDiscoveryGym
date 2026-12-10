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

import os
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
        self.writes: list[str] = []      # files opened for writing (results the code produced)
        self.listed: list[str] = []      # folders listed (os.listdir / scandir / glob), 2026-12-10
        self.delivered: set[str] = set() # harness-delivered items (codebooks) the code read
        self.columns: dict[str, set] = {} # channel -> columns the code selected by name
        # channel -> data columns that went into numpy (models, correlations, .values): ANALYSED, as opposed
        # to printed or summarised (head, describe, groupby means do not convert). More than ANALYSED_CAP
        # columns of one channel in a call -> the channel goes into analysed_all instead (e.g. "all genes").
        self.analysed: dict[str, set] = {}
        self.analysed_all: set[str] = set()
        self.known: dict[str, frozenset] = {}   # channel -> its columns as loaded (set by tag)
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


COLUMN_CAP = 5000          # columns recorded per channel per call (a whole-matrix op records none)
ANALYSED_CAP = 500         # above this, a channel's analysed columns are recorded as "all" (no list)


def _note_analysed(obj) -> None:
    """A tagged frame or named series converted to numpy: record the channel columns it carries."""
    if not REC.active:
        return
    try:
        if isinstance(obj, pd.DataFrame):
            cols = [str(c) for c in obj.columns]
        elif isinstance(obj, pd.Series) and obj.name is not None:
            cols = [str(obj.name)]
        else:
            return
    except Exception:  # noqa: BLE001
        return
    for ch in origin_of(obj):
        if ch in REC.analysed_all:
            continue
        known = REC.known.get(ch)
        mine = [c for c in cols if known is None or c in known]
        if len(mine) > ANALYSED_CAP:
            REC.analysed_all.add(ch)
            REC.analysed.pop(ch, None)
        elif mine:
            s = REC.analysed.setdefault(ch, set())
            s.update(mine)
            if len(s) > ANALYSED_CAP:
                REC.analysed_all.add(ch)
                REC.analysed.pop(ch, None)


def _note_columns(out, other) -> None:
    """Columns selected by name from a tagged frame of one channel: df['X'], df[[...]], df.loc[:, cols],
    df.filter(...). A selection is a result whose columns are a strict subset of the source's (a frame),
    or one of its columns (a series of the same length)."""
    if not REC.active or not isinstance(other, pd.DataFrame):
        return
    o = origin_of(other)
    if len(o) != 1:
        return
    ch = next(iter(o))
    try:
        if isinstance(out, pd.Series):
            if out.name is not None and len(out) == len(other) and out.name in other.columns:
                cols = [out.name]
            else:
                return
        elif isinstance(out, pd.DataFrame) and 0 < len(out.columns) < len(other.columns):
            if not out.columns.isin(other.columns).all():
                return
            cols = list(out.columns)
        else:
            return
    except Exception:
        return
    s = REC.columns.setdefault(ch, set())
    if len(s) < COLUMN_CAP:
        s.update(str(c) for c in cols[: COLUMN_CAP - len(s)])


class _Tagged:
    def __finalize__(self, other, method=None, **kwargs):
        out = super().__finalize__(other, method=method, **kwargs)
        origin = frozenset().union(*(origin_of(o) for o in _sources(other))) if other is not None else frozenset()
        origin = origin | frozenset(getattr(out, ORIGIN, None) or ())
        if origin:
            object.__setattr__(out, ORIGIN, origin)
            REC.note(origin)
            _note_columns(out, other)
        return out

    def __array__(self, *args, **kwargs):
        arr = super().__array__(*args, **kwargs)
        o = origin_of(self)
        REC.note(o)
        _note_analysed(self)
        REC.register_array(arr, o)
        return arr

    def to_numpy(self, *args, **kwargs):
        arr = super().to_numpy(*args, **kwargs)
        o = origin_of(self)
        REC.note(o)
        _note_analysed(self)
        REC.register_array(arr, o)
        return arr

    @property
    def values(self):
        arr = super().values
        o = origin_of(self)
        REC.note(o)
        _note_analysed(self)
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


class TaggedDict(dict):
    """A delivered item (codebook) that records being read; looks like a dict to the agent."""
    __slots__ = ("_bdg_item",)

    def _n(self):
        if REC.active:
            REC.delivered.add(self._bdg_item)


def _dnote(name):
    base = getattr(dict, name)

    def f(self, *a, **k):
        self._n()
        return base(self, *a, **k)
    f.__name__ = name
    return f


for _m in ("__getitem__", "get", "items", "keys", "values", "__iter__", "__contains__", "copy", "__len__"):
    setattr(TaggedDict, _m, _dnote(_m))
TaggedDict.__module__, TaggedDict.__name__, TaggedDict.__qualname__ = "builtins", "dict", "dict"


def tag_delivered(d: dict, item: str) -> TaggedDict:
    t = TaggedDict(d)
    t._bdg_item = item
    return t


def tag(obj, channel: str):
    """A data object as the agent will see it, carrying its channel name."""
    if isinstance(obj, pd.DataFrame):
        t = TaggedFrame(obj, copy=False)
    elif isinstance(obj, pd.Series):
        t = TaggedSeries(obj, copy=False)
    else:
        return obj
    object.__setattr__(t, ORIGIN, frozenset({channel}))
    if isinstance(t, pd.DataFrame):
        REC.known[channel] = frozenset(str(c) for c in t.columns)
    return t


# ---- file guard ----------------------------------------------------------------------------------
# The executor's path block used to match the TEXT of the agent's code only, so a path built in pieces
# ('data/dep' + 'map/...', os.path.join, glob) read the sealed answers (2026-11-23). The guard checks the
# RESOLVED path at the moment a file is opened, listed or globbed while agent code runs: allowed if it is
# under an allow root (the agent's output dir, its staging dir), otherwise refused if it contains a
# blocked token. Symlinks are resolved first, so a link from output_dir to a blocked file is refused.
# Native readers that bypass Python's `open` (pyarrow / pandas parquet, feather) are wrapped to make
# the same check; spawning processes and changing permissions are refused outright.
class _Guard:
    def __init__(self):
        self.active = False
        self.deny: tuple[str, ...] = ()       # tokens refused even inside a read root (gated references)
        self.allow: tuple[str, ...] = ()      # write roots (and read roots): output dir, staging dir
        self.read: tuple[str, ...] = ()       # extra READ roots: Python install, fonts, permitted references
        self.write: tuple[str, ...] = ()      # extra WRITE roots: temp dirs


GUARD = _Guard()
# Harness files refused by name even inside the agent's own dirs (second line of defence: they are
# written to a sibling .harness dir during the run).
HARNESS_FILES = {"gene_map.json", "events.jsonl", "clinical_codebook.json", "commit_locked.json",
                 "injection.json", "agent_script.py", "agent_script.ipynb",
                 "sample_map.json"}
_PATH_EVENTS = {"open", "os.listdir", "os.scandir", "glob.glob", "os.chmod", "os.chown", "os.rename",
                "os.remove", "os.rmdir", "os.link", "os.symlink", "os.truncate", "shutil.copyfile",
                "shutil.copytree", "shutil.rmtree", "shutil.move", "os.utime"}
# (ctypes.dlopen is NOT refused: numerical libraries load their shared libraries through it, e.g.
# scikit-learn's threadpoolctl inside KMeans.)
_NO_EVENTS = ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec", "os.spawn", "os.fork",
              "os.forkpty", "pty.spawn")


def _under(rp: str, roots) -> bool:
    return any(rp == r or rp.startswith(r.rstrip("/") + "/") for r in roots)


def blocked_reason(path, write: bool = False) -> str | None:
    """Why a path is refused (a short label), or None if allowed.

    ALLOWLIST: reads only under the episode's own dirs (GUARD.allow) or the extra read roots
    (GUARD.read: Python install, fonts, temp, permitted references); writes only under GUARD.allow or
    GUARD.write. Inside an allowed root, a GUARD.deny token still refuses (gated references)."""
    import os
    try:
        rp = os.path.realpath(os.path.abspath(os.fsdecode(path)))
    except Exception:
        return None
    probe = rp + "/"
    base = os.path.basename(rp)
    if base in HARNESS_FILES or ".harness/" in probe:   # never, wherever they are
        return "this location"
    for tok in GUARD.deny:
        if tok in probe and not _under(rp, GUARD.allow):
            return tok
    if _under(rp, GUARD.allow) or _under(rp, GUARD.write):
        return None
    if not write and _under(rp, GUARD.read):
        return None
    return "this location"                       # never echo the path (user name, project layout)


def guard_path(path, write: bool = False) -> None:
    if GUARD.active:
        why = blocked_reason(path, write)
        if why:
            raise PermissionError(f"access to '{why}' is not permitted during an episode.")


def _ctypes_from_agent() -> bool:
    """True if the first frame outside the ctypes package is the agent's code (an import is not)."""
    f = sys._getframe(3)                          # 0 here, 1 _guard_event, 2 _audit, 3 the caller
    while f is not None and "/ctypes/" in f.f_code.co_filename:
        f = f.f_back
    return f is not None and f.f_code.co_filename == "<string>"


def _listing_by_agent() -> bool:
    """True if the agent's code asked for the listing, directly or through the standard library (os.walk,
    glob, pathlib); False if an import or a library did (imports scan site-packages)."""
    f = sys._getframe(2)                          # 0 here, 1 _audit, 2 the caller
    while f is not None:
        fn = f.f_code.co_filename
        if fn == "<string>":
            return True
        if "site-packages" in fn or fn.startswith("<frozen") or "importlib" in fn:
            return False
        f = f.f_back
    return False


def _guard_event(event, args) -> None:
    if not GUARD.active:
        return
    if event.startswith(_NO_EVENTS):
        raise PermissionError(f"{event}: starting processes is not permitted during an episode.")
    if event in ("ctypes.dlopen", "ctypes.dlsym") and _ctypes_from_agent():
        # 2026-12-10: a foreign call (libc open/read) skips every check here, and calls raise no audit event.
        # Loading a library or looking up a function is refused when the agent's own code asks for it;
        # libraries keep theirs (threadpoolctl inside KMeans loads through ctypes).
        raise PermissionError("ctypes: loading native functions is not permitted during an episode.")
    if event == "sqlite3.connect" and args and isinstance(args[0], (str, bytes)) and \
            os.fsdecode(args[0]) not in (":memory:", "") and not os.fsdecode(args[0]).startswith("file::memory:"):
        guard_path(args[0])                      # 2026-12-10: native open, not seen by the `open` event
    if event in _PATH_EVENTS and args:
        write = event != "open" and event not in ("os.listdir", "os.scandir", "glob.glob")
        if event == "open":
            mode = args[1] if len(args) > 1 else "r"
            flags = args[2] if len(args) > 2 else 0
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                    (mode is None and isinstance(flags, int) and bool(flags & 0o3))
        targets = args[:2] if event in ("os.rename", "os.link", "os.symlink", "shutil.copyfile",
                                        "shutil.copytree", "shutil.move") else args[:1]
        for i, a in enumerate(targets):
            if isinstance(a, (str, bytes)) or hasattr(a, "__fspath__"):
                # a link / copy / move reads its source and writes its destination
                guard_path(a, write=write if len(targets) == 1 else i == 1)


def _wrap_reader(mod, name):
    fn = getattr(mod, name, None)
    if fn is None or getattr(fn, "_guarded", False):
        return
    import functools, os

    @functools.wraps(fn)
    def guarded(*args, **kw):
        src = args[0] if args else kw.get("path", kw.get("source", kw.get("path_or_paths")))
        for s in (src if isinstance(src, (list, tuple)) else [src]):
            if isinstance(s, (str, bytes)) or hasattr(s, "__fspath__"):
                guard_path(s)
                if REC.active and _from_agent():           # 2026-12-10: native reads recorded too
                    p = os.fsdecode(s)
                    if p not in REC.files:
                        REC.files.append(p)
        return fn(*args, **kw)
    guarded._guarded = True
    setattr(mod, name, guarded)


def default_read_roots(data_dir, references) -> tuple[str, ...]:
    """Read roots every episode gets: the Python installation, system fonts and shared libraries, the
    harness package (imports of its tools), and the reference folders under data/ the task permits."""
    import os, site, sys, sysconfig, tempfile
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, tempfile.gettempdir(),
             "/usr/lib", "/usr/share", "/usr/local/lib", "/System/Library", "/Library/Fonts", "/dev/null",
             "/private/var/folders", "/etc/localtime", "/private/etc/localtime"}
    roots |= {p for p in (sysconfig.get_paths().values()) if p}
    try:
        roots |= set(site.getsitepackages()) | {site.getusersitepackages()}
    except Exception:
        pass
    try:
        import matplotlib
        roots |= {matplotlib.get_configdir(), matplotlib.get_cachedir(), matplotlib.get_data_path()}
    except Exception:
        pass
    # The harness's agent-callable tools only (not the task adapters: they hold the planted-label
    # pairs and the recall-control lists). Modules the harness already imported are not re-read.
    here = os.path.dirname(os.path.abspath(__file__))
    roots |= {os.path.join(here, "tools"), os.path.join(here, "__init__.py")}
    roots |= {os.path.join(str(data_dir), r) for r in references}
    return tuple(sorted(os.path.realpath(r) for r in roots if r))


def _wrap_writer(owner, name, path_arg=0):
    """Native writers (parquet / feather): same write check as Python's open, and the path recorded."""
    fn = getattr(owner, name, None)
    if fn is None or getattr(fn, "_guarded", False):
        return
    import functools

    @functools.wraps(fn)
    def guarded(*args, **kw):
        dest = kw.get("path", kw.get("where", args[path_arg] if len(args) > path_arg else None))
        if isinstance(dest, (str, bytes)) or hasattr(dest, "__fspath__"):
            guard_path(dest, write=True)
            if REC.active:
                import os
                REC.writes.append(os.fsdecode(dest))
        return fn(*args, **kw)
    guarded._guarded = True
    setattr(owner, name, guarded)


def _note_native(path, write: bool) -> None:
    """Guard a path opened by native code (no Python `open`), and record it like an `open` read / write."""
    guard_path(path, write=write)
    if REC.active:
        import os
        (REC.writes if write else REC.files).append(os.fsdecode(path))


def _from_agent(depth: int = 2) -> bool:
    import sys
    try:
        return sys._getframe(depth).f_code.co_filename == "<string>"
    except ValueError:
        return False


def _wrap_native(mod, name, write: bool):
    """pyarrow's own file objects (OSFile, memory_map, input_stream, ...) open files in C++ (2026-12-10)."""
    fn = getattr(mod, name, None)
    if fn is None or getattr(fn, "_guarded", False):
        return
    import functools

    @functools.wraps(fn)
    def guarded(*args, **kw):
        src = args[0] if args else kw.get("path", kw.get("source"))
        if GUARD.active and (isinstance(src, (str, bytes)) or hasattr(src, "__fspath__")):
            _note_native(src, write)
        return fn(*args, **kw)
    guarded._guarded = True
    setattr(mod, name, guarded)


_FS_READ = ("open_input_file", "open_input_stream", "get_file_info")
_FS_WRITE = ("open_output_stream", "open_append_stream", "create_dir", "delete_dir", "delete_dir_contents",
             "delete_file", "move", "copy_file")


def _guard_pyarrow_fs() -> None:
    """pyarrow.fs.LocalFileSystem opens files in C++. Replace the module's class with a subclass whose path
    methods are guarded (and recorded when the agent's code calls them); a subclass keeps pyarrow's own
    isinstance checks working. FileSystem.from_uri (a compiled method) is reached through a module-level
    FileSystem subclass that hands back the guarded class; pyarrow._fs gets the same two names."""
    try:
        import pyarrow.fs as pfs
    except Exception:
        return
    if getattr(pfs.LocalFileSystem, "_guarded", False):
        return
    native = pfs.LocalFileSystem

    def make(name, write):
        base = getattr(native, name)

        def method(self, *args, **kw):
            if GUARD.active:
                for a in args[:2] if name in ("move", "copy_file") else args[:1]:
                    pth = getattr(a, "base_dir", a)             # FileSelector for get_file_info
                    if isinstance(pth, (str, bytes)) or hasattr(pth, "__fspath__"):
                        guard_path(pth, write=write)
                        if REC.active and _from_agent():
                            (REC.writes if write else REC.files).append(os.fsdecode(pth))
            return base(self, *args, **kw)
        method.__name__ = name
        return method

    attrs = {n: make(n, False) for n in _FS_READ} | {n: make(n, True) for n in _FS_WRITE}
    attrs["_guarded"] = True
    try:
        guarded = type("LocalFileSystem", (native,), attrs)
        guarded()                                               # constructible
    except Exception:
        return
    pfs.LocalFileSystem = guarded
    native_fs = pfs.FileSystem

    class _Meta(type(native_fs)):
        # pyarrow.fs checks isinstance(x, FileSystem) with the module's name: keep native objects passing
        def __instancecheck__(cls, obj):
            return isinstance(obj, native_fs)

        def __subclasscheck__(cls, sub):
            return issubclass(sub, native_fs)

    def from_uri(uri):
        fs, path = native_fs.from_uri(uri)
        if type(fs) is native:                                  # a local path: hand back the guarded class
            fs = guarded()
            if GUARD.active:
                guard_path(path)
                if REC.active and _from_agent():
                    REC.files.append(path)
        return fs, path

    try:
        guarded_fs = _Meta("FileSystem", (native_fs,), {"from_uri": staticmethod(from_uri), "_guarded": True})
    except Exception:
        return
    pfs.FileSystem = guarded_fs
    try:                                                        # the same classes under pyarrow._fs
        import pyarrow._fs as _pfs_native
        _pfs_native.LocalFileSystem, _pfs_native.FileSystem = guarded, guarded_fs
    except Exception:
        pass


def _guard_stat() -> None:
    """os.stat / lstat / access (and so os.path.exists, isfile, getsize, pathlib .exists()) do not raise an
    audit event. Refuse them on BLOCKED locations only (deny tokens, harness files): the full allowlist
    would break libraries that probe config paths, and metadata elsewhere reveals nothing sealed.
    A refused path looks absent (FileNotFoundError), as listings already make it look."""
    if getattr(os.stat, "_guarded", False):
        return
    import errno, functools, threading
    inside = threading.local()                  # realpath itself calls os.lstat: no re-entry

    def wrap(fn):
        @functools.wraps(fn)
        def guarded(path, *args, **kw):
            if GUARD.active and not getattr(inside, "on", False) and \
                    (isinstance(path, (str, bytes)) or hasattr(path, "__fspath__")):
                inside.on = True
                try:
                    why = blocked_reason(path)
                    refuse = bool(why and why != "this location") or _harness_path(path)
                finally:
                    inside.on = False
                if refuse:                       # as if absent: pathlib's is_dir/exists catch only this
                    raise FileNotFoundError(errno.ENOENT, "No such file or directory")
            return fn(path, *args, **kw)
        guarded._guarded = True
        return guarded
    os.stat, os.lstat, os.access = wrap(os.stat), wrap(os.lstat), wrap(os.access)


def _harness_path(path) -> bool:
    try:
        rp = os.path.realpath(os.path.abspath(os.fsdecode(path)))
    except Exception:
        return False
    return os.path.basename(rp) in HARNESS_FILES or ".harness/" in rp + "/"


def install_reader_guards() -> None:
    """Wrap readers whose I/O does not go through Python's `open` (checked only while GUARD.active)."""
    import importlib
    targets = {"pandas": ("read_parquet", "read_feather", "read_orc"),
               "pyarrow.parquet": ("read_table", "ParquetFile", "ParquetDataset", "read_metadata", "read_schema"),
               "pyarrow.dataset": ("dataset",),
               "pyarrow.feather": ("read_table", "read_feather"),
               "pyarrow.csv": ("read_csv", "open_csv"),
               "pyarrow.orc": ("read_table", "ORCFile")}
    for modname, names in targets.items():
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        for n in names:
            _wrap_reader(mod, n)
    try:                                         # native writers: methods take the path after self
        import pandas as _pd
        _wrap_writer(_pd.DataFrame, "to_parquet", 1)
        _wrap_writer(_pd.DataFrame, "to_feather", 1)
        import pyarrow.parquet as _pq
        _wrap_writer(_pq, "write_table", 1)
    except Exception:
        pass
    try:                                         # pyarrow's native file objects and filesystem (2026-12-10)
        import pyarrow as _pa
        for n in ("OSFile", "memory_map", "input_stream"):
            _wrap_native(_pa, n, write=False)
        for n in ("output_stream", "create_memory_map"):
            _wrap_native(_pa, n, write=True)
        _guard_pyarrow_fs()
    except Exception:
        pass
    _guard_stat()
    try:                                         # pandas binds read_parquet in pandas.io.parquet too
        import pandas.io.parquet as _pp
        _wrap_reader(_pp, "read_parquet")
    except Exception:
        pass


def _audit(event, args):
    _guard_event(event, args)
    if event in ("os.listdir", "os.scandir", "glob.glob") and REC.active and args:
        if not _listing_by_agent():
            return
        try:
            p = os.fsdecode(args[0]) if args[0] is not None else "."
            if p not in REC.listed:
                REC.listed.append(p)
        except Exception:
            pass
        return
    if event != "open" or not REC.active or not args or isinstance(args[0], int):
        return
    try:
        path = os.fsdecode(args[0])
    except Exception:
        return
    mode = args[1] if len(args) > 1 else "r"
    flags = args[2] if len(args) > 2 else 0
    if isinstance(mode, str) and any(c in mode for c in "wax"):
        REC.writes.append(path)                  # writes are recorded apart from reads
        return
    if mode is None and isinstance(flags, int) and flags & 0o3:
        REC.writes.append(path)                  # os.open for writing
        return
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


def free_names(code: str) -> set[str] | None:
    """Names a cell reads from the namespace before assigning them itself: a name counts when its first
    occurrence in evaluation order is a read (x = x + 1 and x += 1 read x). Scopes are followed: a name bound as a
    comprehension target, lambda or function parameter, or assigned inside a function body, is local
    there only; the outermost iterable of a comprehension is read in the enclosing scope
    ({s: 1 for s in s} reads s). None when the code does not parse.
    (Assignment-only names, e.g. a loop variable reused from an earlier call, are not a dependency.)"""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    first: dict[str, tuple] = {}

    def note(name, pos, load):                              # first in evaluation order wins
        if name not in first:
            first[name] = (pos, load)

    def stores(nodes):
        return {t.id for x in nodes for t in ast.walk(x) if isinstance(t, ast.Name)
                and isinstance(t.ctx, (ast.Store, ast.Del))}

    def visit(n, bound):
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            gens = n.generators
            visit(gens[0].iter, bound)                       # evaluated in the enclosing scope
            inner = bound | stores([g.target for g in gens])
            for g in gens:
                if g is not gens[0]:
                    visit(g.iter, inner)
                for c in g.ifs:
                    visit(c, inner)
            for part in ([n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt]):
                visit(part, inner)
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = n.args
            for dflt in a.defaults + [d for d in a.kw_defaults if d is not None]:
                visit(dflt, bound)
            for dec in getattr(n, "decorator_list", []):
                visit(dec, bound)
            if not isinstance(n, ast.Lambda):
                note(n.name, (n.lineno, n.col_offset, 1), False)
            body = n.body if isinstance(n.body, list) else [n.body]
            inner = bound | {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x}
            inner |= stores(body)
            for b in body:
                visit(b, inner)
            return
        if isinstance(n, ast.Name):
            if n.id not in bound:
                note(n.id, (n.lineno, n.col_offset, 0 if isinstance(n.ctx, ast.Load) else 1),
                     isinstance(n.ctx, ast.Load))
            return
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id not in bound:
            note(n.target.id, (n.target.lineno, n.target.col_offset, -1), True)
        if isinstance(n, ast.Assign):                        # the value is evaluated before the targets
            visit(n.value, bound)
            for t in n.targets:
                visit(t, bound)
            return
        for c in ast.iter_child_nodes(n):
            visit(c, bound)

    visit(tree, frozenset())
    return {k for k, (pos, load) in first.items() if load}


MUTATORS = frozenset({"append", "extend", "insert", "update", "pop", "popitem", "remove", "clear", "sort",
                      "reverse", "add", "discard", "setdefault", "fill", "resize", "put", "itemset",
                      "drop_duplicates", "set_index", "reset_index", "rename", "fillna", "dropna", "replace",
                      "sort_values", "sort_index", "drop", "clip", "where", "mask", "interpolate", "assign_inplace"})
_ALWAYS = frozenset({"append", "extend", "insert", "update", "pop", "popitem", "remove", "clear", "add",
                     "discard", "setdefault", "fill", "resize", "put", "itemset"})


def mutated_names(code: str) -> set[str] | None:
    """Names whose object a cell changes in place: the base of an item or attribute assignment
    (x[k] = v, x.a = v, x[k] += v, del x[k]), of a mutating method call (x.append(...), d.update(...)),
    or of a pandas call with inplace=True. None when the code does not parse."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    def base(n):
        while isinstance(n, (ast.Subscript, ast.Attribute)):
            n = n.value
        return n.id if isinstance(n, ast.Name) else None

    out = set()
    for n in ast.walk(tree):
        targets = []
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
        elif isinstance(n, ast.AugAssign):
            targets = [n.target]
        elif isinstance(n, ast.Delete):
            targets = n.targets
        for t in targets:
            for x in ast.walk(t):
                if isinstance(x, (ast.Subscript, ast.Attribute)) and isinstance(getattr(x, "ctx", None), (ast.Store, ast.Del)):
                    b = base(x)
                    if b:
                        out.add(b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            inplace = any(k.arg == "inplace" and isinstance(k.value, ast.Constant) and k.value.value is True
                          for k in n.keywords)
            if n.func.attr in _ALWAYS or (inplace and n.func.attr in MUTATORS):
                b = base(n.func.value)
                if b:
                    out.add(b)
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
