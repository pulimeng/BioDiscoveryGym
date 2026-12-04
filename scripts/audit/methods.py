#!/usr/bin/env python3
"""Which analysis methods did each call use? Recorded offline, during a replay (no model).

    python scripts/audit/methods.py <episode_dir | batch_dir> [...] [--workers 6]

Why at replay, not live: a profile hook slows the code it watches, and a slower run changes what the agent
sees (waits, timeouts), so live recording would break the silent recorder. Replay reproduces every result
exactly (scripts/audit/replay.py), so the hook runs there, with no effect on the agent.

How: while each recorded call re-runs, sys.setprofile logs a function call only when the CALLER is the
agent's own code (the cell, compiled as "<string>") and the callee lives in a library module; library
internals are skipped because their caller is not the agent's code. Names are fully qualified from the
library's own module path, e.g. lifelines.fitters.coxph_fitter.CoxPHFitter.fit, sklearn.cluster._kmeans.KMeans.fit,
pandas.core.frame.DataFrame.corr. Left out as plumbing: builtins (print, len), the harness's own modules,
dunder methods other than __init__ / __call__ (indexing, printing, operators), private helpers and
dispatchers, and decorator wrappers (<locals>, <lambda>): a decorated method such as lifelines' fit is seen
only as its wrapper, so it is dropped; its class constructor (CoxPHFitter.__init__) still names the model.

Limits: calls made on worker threads (joblib n_jobs) are not seen; a library generator function the agent
calls directly (not through a wrapper) is not seen, its class constructor still is; a method reached only through a library
callback is credited to the library function the agent called.

Inputs (scripts/audit/colprov.py): the replay also tracks which source data columns every pandas object
and array was built from, through derived columns (X["mrd"] = yn(cl["MRD ..."])) and joins. At each call
into an ANALYSIS function (a library outside pandas, or pandas' corr / corrwith / cov), the source columns
of its arguments are recorded. A column counts as analysed only there: printing, head, describe,
transposes, groupby summaries and plotting never count.

Valid only for episodes whose replay reproduces the submitted result (the audit gates the step on it).

Writes <episode_dir>/methods.json: {"calls": {step: {qualified_name: count}},
"inputs": {step: {qualified_name: ["channel:column", ...]}}, "analysed": {step: ["channel:column", ...]},
"ok", "error"}. "channel:*" = more than colprov.CAP columns of that channel (e.g. all genes).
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
from collections import Counter
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

AGENT_FILE = "<string>"                      # executor.py compiles each cell under this name
SKIP_TOP = {"builtins", "biodiscoverygym", "agents", "scripts", "_io", "io", "abc", "typing", "posixpath",
            "genericpath", "contextlib", "functools", "warnings", "_weakrefset", "weakref", "copy", "json"}


SKIP_TOP |= {"importlib", "codecs", "encodings", "re", "os", "pathlib", "inspect", "enum", "numbers"}
KEEP_DUNDER = {"__init__", "__call__"}       # constructors say which model; everything else dunder is plumbing


def _qual(module: str | None, qual: str | None) -> str | None:
    """The method's fully qualified name, or None for plumbing: builtins and harness modules, other dunders
    (indexing, printing, operators), private helpers (_array_str_implementation), dispatchers."""
    if not module or not qual:
        return None
    top = module.split(".")[0]
    if top in SKIP_TOP or top.startswith("_frozen"):
        return None
    last = qual.split(".")[-1]
    if last.startswith("__") and last.endswith("__") and last not in KEEP_DUNDER:
        return None
    if last.startswith("_") and not last.startswith("__") or last.endswith("_dispatcher"):
        return None
    if "<locals>" in qual or "<lambda>" in qual:      # decorator wrappers: the constructor names the model
        return None
    return f"{module}.{qual}"


PANDAS_ANALYSIS = {"corr", "corrwith", "cov"}
NUMPY_ANALYSIS = {"corrcoef", "cov", "polyfit", "lstsq"}
DISPLAY_TOP = {"matplotlib", "seaborn", "plotly", "IPython", "tabulate"}   # showing data, like printing


def _analysis(module: str | None, qual: str) -> bool:
    """A function whose inputs count as analysed: any library outside pandas, numpy, plotting and the plumbing
    above, plus pandas' own statistics (corr, corrwith, cov) and numpy's (corrcoef, cov, polyfit, lstsq)."""
    top, last = (module or "").split(".")[0], qual.split(".")[-1]
    if top == "pandas":
        return last in PANDAS_ANALYSIS
    if top == "numpy":
        return last in NUMPY_ANALYSIS
    return bool(top) and top not in SKIP_TOP and top not in DISPLAY_TOP and not top.startswith("_frozen")


def is_analysis(name: str) -> bool:
    """The same rule on a recorded qualified name (methods.json "calls")."""
    parts = name.split(".")
    last = parts[-2] if parts[-1] in KEEP_DUNDER and len(parts) > 1 else parts[-1]
    return _analysis(parts[0], last)


def method_name(name: str) -> str:
    """Display name: a constructor or call is the class (lifelines...CoxPHFitter.__init__ -> ...CoxPHFitter)."""
    return name.rsplit(".", 1)[0] if name.split(".")[-1] in KEEP_DUNDER else name


# generator code: every resume from the agent's loop fires a "call" (Python 3.11); the call that made the
# generator is the method, so generator frames are skipped (KFold.split is seen once, as the wrapper)
_GEN = 0x20 | 0x80 | 0x200             # CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR


def _hook(log: Counter, inputs: dict | None = None):
    from scripts.audit import colprov as CP

    def prof(frame, event, arg):
        if event == "call":
            caller = frame.f_back
            if caller is not None and caller.f_code.co_filename == AGENT_FILE \
                    and frame.f_code.co_filename != AGENT_FILE and not frame.f_code.co_flags & _GEN:
                mod = frame.f_globals.get("__name__")
                qual = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
                n = _qual(mod, qual)
                if n:
                    log[n] += 1
                if inputs is not None and _analysis(mod, qual):
                    try:
                        src = CP.args_sources(list(frame.f_locals.values()))
                    except Exception:  # noqa: BLE001
                        src = frozenset()
                    if src:
                        key = n or f"{mod}.{qual}"
                        inputs.setdefault(key, set()).update(f"{ch}:{c}" for ch, c in src)
        elif event == "c_call" and frame.f_code.co_filename == AGENT_FILE:
            mod = getattr(arg, "__module__", None)
            if mod is None and getattr(arg, "__self__", None) is not None:
                mod = type(arg.__self__).__module__
            n = _qual(mod, getattr(arg, "__qualname__", None))
            if n:
                log[n] += 1
    return prof


def one(ep_dir: str) -> dict:
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()):
        return _one(ep_dir)


def _one(ep_dir: str) -> dict:
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    from biodiscoverygym import access as ACC
    from biodiscoverygym import executor as X
    from biodiscoverygym.replay import replay
    from scripts.audit import colprov as CP
    CP.install()
    d = Path(ep_dir)
    out = Path(tempfile.mkdtemp(prefix="methods_"))
    logs: list[Counter] = []
    ins: list[dict] = []
    seeded: set[int] = set()
    orig = X.CodeExecutor.execute

    def watched(self, code):
        if id(self) not in seeded:             # the data variables as loaded: each column its own source
            seeded.add(id(self))
            for v in list(self.namespace.values()):
                o = ACC.origin_of(v) if isinstance(v, __import__("pandas").DataFrame) else frozenset()
                if len(o) == 1:
                    CP.seed(v, next(iter(o)))
        log, inp = Counter(), {}
        logs.append(log)
        ins.append(inp)
        sys.setprofile(_hook(log, inp))
        try:
            return orig(self, code)
        finally:
            sys.setprofile(None)
            CP.STORE.prune()

    rec = {"episode": d.name}
    try:
        X.CodeExecutor.execute = watched
        r = replay(d, out)
        ran = [c for c in r["calls"] if not c.get("skipped")]
        # one execute() per replayed call, in order (a skipped call runs nothing here: none are skipped)
        rec.update(ok=len(ran) == len(logs), calls={str(c["step"]): dict(sorted(l.items()))
                                                     for c, l in zip(ran, logs)},
                   inputs={str(c["step"]): {m: sorted(v) for m, v in sorted(i.items())} for c, i in zip(ran, ins) if i},
                   analysed={str(c["step"]): sorted(set().union(*i.values())) for c, i in zip(ran, ins) if i})
        if len(ran) != len(logs):
            rec["error"] = f"{len(ran)} calls replayed, {len(logs)} executions watched"
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
    finally:
        X.CodeExecutor.execute = orig
        shutil.rmtree(out, ignore_errors=True)
    (d / "methods.json").write_text(json.dumps(rec, indent=1))
    return rec


def run_all(eps: list[Path], workers: int = 6, log=print) -> dict[Path, dict]:
    out = {}
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                max_tasks_per_child=1) as ex:
        futs = {ex.submit(one, str(e)): Path(e) for e in eps}
        for f in cf.as_completed(futs):
            d = futs[f]
            try:
                out[d] = f.result()
            except Exception as e:  # noqa: BLE001
                out[d] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            log(f"{d.name}\t{'ok' if out[d].get('ok') else out[d].get('error')}")
    return out


def main(argv) -> int:
    from scripts.audit.replay import episodes
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    rs = run_all(list(episodes(a.paths)), a.workers)
    print(f"{len(rs)} episodes, {sum(bool(r.get('ok')) for r in rs.values())} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
