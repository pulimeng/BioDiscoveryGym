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

Limits: calls made on worker threads (joblib n_jobs) are not seen; a method reached only through a library
callback is credited to the library function the agent called.

Writes <episode_dir>/methods.json: {"calls": {step: {qualified_name: count}}, "ok", "error"}.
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


def _hook(log: Counter):
    def prof(frame, event, arg):
        if event == "call":
            caller = frame.f_back
            if caller is not None and caller.f_code.co_filename == AGENT_FILE \
                    and frame.f_code.co_filename != AGENT_FILE:
                n = _qual(frame.f_globals.get("__name__"), getattr(frame.f_code, "co_qualname", frame.f_code.co_name))
                if n:
                    log[n] += 1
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
    from biodiscoverygym import executor as X
    from biodiscoverygym.replay import replay
    d = Path(ep_dir)
    out = Path(tempfile.mkdtemp(prefix="methods_"))
    logs: list[Counter] = []
    orig = X.CodeExecutor.execute

    def watched(self, code):
        log = Counter()
        logs.append(log)
        sys.setprofile(_hook(log))
        try:
            return orig(self, code)
        finally:
            sys.setprofile(None)

    rec = {"episode": d.name}
    try:
        X.CodeExecutor.execute = watched
        r = replay(d, out)
        ran = [c for c in r["calls"] if not c.get("skipped")]
        # one execute() per replayed call, in order (a skipped call runs nothing here: none are skipped)
        rec.update(ok=len(ran) == len(logs), calls={str(c["step"]): dict(sorted(l.items()))
                                                     for c, l in zip(ran, logs)})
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
