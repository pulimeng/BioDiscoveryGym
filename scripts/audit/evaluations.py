#!/usr/bin/env python3
"""Outcome evaluations: which candidate panels or selection rules the run tested against the outcome, and when.

    PY=~/miniconda3/envs/biodiscoverygym/bin/python
    $PY scripts/audit/evaluations.py <episode_dir> [...] [--workers 4]      writes <episode>/evaluations.json

Unit: an EVALUATION, not a gene or a code call. Within one code call, the library calls made from the agent's code that
fit or score against the outcome, in order: a fit (inputs include an outcome column), predictions from an object
fitted that way, and a metric (concordance index and the like). A run of metrics closes an evaluation: the fits and
predictions since the previous metric are grouped with it (fold repetitions inside a loop therefore form one
evaluation; the grouping is by position in the call, not by proven data flow). Fits with no metric after them close
at the end of the call.

Replays (all of the recorded code, offline; biodiscoverygym/replay.py):
  base      instrumented with column tracing (scripts/audit/colprov.py): which source columns entered each call,
            and how many data inputs carry no traced source ("opaque": e.g. a score built with numpy arithmetic);
  repeat    the same replay again: an evaluation counts only if its snapshots reproduce (declared tolerance:
            values rounded to 1e-6, ranks exact);
  full      expression rows permuted across patients (expr_dependence.permute_expression, seed 12345);
  panel P   ON REQUEST ONLY (--panels; not in the default audit: validation and claims about a specific panel).
            For each chosen candidate panel (a by-name selection of 2 to 50 genes outside a screen, as procedure.py), the
            panel's columns are permuted across patients with ONE common permutation (within-panel correlations
            kept), in every pandas table held in the namespace, from the call after the panel's first selection on.
The repeat, full and panel replays snapshot through targeted wrappers on the functions the base replay found (no
profiler; falls back to the profiler if one cannot be wrapped). Snapshots: fitted coefficients (params_ / coef_ / test statistics), predictions (values and ranks), metric values and
the score vectors a metric received.

Per evaluation, two fields kept apart: provenance (gene / clinical columns traced into it) and sensitivity (which
replays changed which snapshot: params, prediction values, prediction ranks, metric inputs, metric value). Labels:
  gene-linked                 genes traced into it, or a requested panel permutation changed it (`via` says which);
  confirmed clinical-only     every data input traced, none to expression, AND unchanged under the full permutation
                              in every snapshot (inputs included). Invariance alone is not enough: a gene-derived score
                              can change while ranks and the C-index stay the same;
  unresolved                  everything else, with the reason: "unchanged under shuffle" (opaque inputs, no
                              change), "expression-dependent, panel not tested" (default audit), "expression-dependent,
                              no panel identified" (panels permuted, none changed it), "path changed under shuffle"
                              (the evaluation's calls disappear or their count changes), "not reproducible".
Kind: "panel test" (one traced gene set across its fits, or attributed by a panel permutation), "selection-rule test"
(more than one traced gene set across its fits: re-selection inside folds; k = the set sizes; fold settings from the
splitter calls in the same code call), "clinical" or "opaque".
Phase: relative to the reveal, when the names became available to the agent (symbols_revealed; the names arrive with
the RESULT of the reveal call, so an evaluation in that call is before).

Limits (stated, not hidden): a panel permutation reaches pandas tables in the namespace, not numpy arrays made from the
panel before its permutation starts, nor data read again from disk; positional grouping can join two evaluations that
share a metric run; only expression is permuted, so a dependence on clinical data alone is invisible to "full".
Post hoc (2026-12-15), pilot-derived; validated on scripted episodes (tests/test_evaluations.py).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from scripts.audit import methods as M  # noqa: E402

PANEL_SEED = 24680                 # common patient permutation for a panel (full permutation keeps seed 12345)
DECIMALS = 6                       # declared tolerance: snapshot values rounded to 1e-6
MIN_PANEL, MAX_PANEL, SCREEN = 2, 50, 20
METRIC_WORDS = ("concordance", "roc_auc", "brier", "log_loss", "average_precision", "r2_score")
PRED_WORDS = ("predict", "compute_residuals", "score")
OUT = "evaluations.json"
RAW = "evaluations_raw.json.gz"


# ---------------------------------------------------------------- snapshots
def _vec(x):
    import numpy as np
    import pandas as pd
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x = x.to_numpy()
    if isinstance(x, np.ndarray) and x.dtype.kind in "fiub" and x.size:
        return np.asarray(x, dtype=float).ravel()
    return None


def digest(x) -> dict | None:
    """Rounded values and ranks of a numeric output, as short hashes (scalars kept as values)."""
    import hashlib
    import numbers
    import numpy as np
    if isinstance(x, numbers.Number) and not isinstance(x, bool):
        v = float(x)
        return {"value": None if v != v else round(v, DECIMALS)}
    for attr in ("params_", "coef_"):
        if hasattr(x, attr):
            try:
                x = getattr(x, attr)
                break
            except Exception:  # noqa: BLE001
                return None
    else:
        if hasattr(x, "test_statistic") and hasattr(x, "p_value"):
            x = np.array([np.ravel(x.test_statistic)[0], np.ravel(x.p_value)[0]], dtype=float)
    v = _vec(x)
    if v is None:
        return None
    r = np.round(np.nan_to_num(v, nan=1e300), DECIMALS)
    out = {"n": int(v.size), "values": hashlib.sha1(r.tobytes()).hexdigest()[:12],
           "neg": hashlib.sha1(np.round(-np.nan_to_num(v, nan=-1e300), DECIMALS).tobytes()).hexdigest()[:12]}
    if v.size > 2:
        out["ranks"] = hashlib.sha1(np.argsort(r, kind="stable").tobytes()).hexdigest()[:12]
    return out


# Which objects predictions can come from. A model fitted against the outcome may hand its predictions to a fitted
# model it holds: lifelines' CoxPHFitter returns predict_partial_hazard of its SemiParametricPHFitter (self._model)
# through __getattr__. Both are marked when the fit returns. Objects are held by weak reference and matched by
# identity, not by id() alone: a recycled id of a freed model matched a new object only by chance (Sonnet 5.5
# k_aml_s42 call 6: 3 of its predictions caught in one replay, 0 in the next; fixed 2026-12-16).
def _mark_fitted(fitted: dict, obj) -> None:
    import weakref
    for o in [obj] + [v for v in (getattr(obj, "__dict__", None) or {}).values()
                      if any(hasattr(type(v), a) or a in (getattr(v, "__dict__", None) or {})
                             for a in ("params_", "coef_"))]:
        try:
            fitted[id(o)] = weakref.ref(o)
        except TypeError:                      # not weak-referenceable: hold it (it cannot be freed and reused)
            fitted[id(o)] = (lambda x: (lambda: x))(o)


def _is_fitted(fitted: dict, obj) -> bool:
    ref = fitted.get(id(obj))
    return ref is not None and ref() is obj


def _kind(name: str, recv_fitted: bool) -> str:
    last = name.lower().rsplit(".", 1)[-1]
    if any(w in name.lower() for w in METRIC_WORDS):
        return "metric"
    if recv_fitted and any(last.startswith(w) for w in PRED_WORDS):
        return "predict"
    return "fit"


# ---------------------------------------------------------------- one instrumented replay
def _hook(state, provenance: bool, want: dict | None):
    """sys.setprofile hook for one execution. state: {"inv": [...], "count": Counter, "frames": {id: rec},
    "fitted": {id: weak reference} of objects fitted against the outcome and the fitted models they hold,
    "folds": [...]}. want: {name: set(ordinals)} to snapshot (shuffled replays),
    None in the base replay (decides itself)."""
    from scripts.audit import colprov as CP
    import numpy as np
    import pandas as pd

    def opaque(values) -> int:
        n = 0
        for v in values:
            if isinstance(v, pd.DataFrame):
                got = CP.STORE.get(v)
                cols = list(v.columns)
                if not isinstance(got, dict):
                    n += len(cols)
                else:
                    n += sum(1 for c in cols if not got.get(c))
            elif isinstance(v, (pd.Series, np.ndarray)) and getattr(v, "size", 0) > 10 \
                    and getattr(v, "dtype", np.dtype(object)).kind in "fiub":
                n += 0 if CP.sources_of(v) else 1
        return n

    def prof(frame, event, arg):
        if event == "call":
            caller = frame.f_back
            if caller is None or caller.f_code.co_filename != M.AGENT_FILE or \
                    frame.f_code.co_filename == M.AGENT_FILE or frame.f_code.co_flags & M._GEN:
                return
            mod = frame.f_globals.get("__name__")
            qual = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
            recv = None
            try:
                w = M._unwrap(frame, mod, qual)
            except Exception:  # noqa: BLE001
                w = None
            if w:
                mod, qual, recv = w
            if not M._analysis(mod, qual):
                return
            name = M._qual(mod, qual) or f"{mod}.{qual}"
            code = frame.f_code
            if recv is None and code.co_argcount and code.co_varnames[0] in ("self", "cls"):
                recv = frame.f_locals.get(code.co_varnames[0])
            if name.endswith(".split") and recv is not None and hasattr(recv, "n_splits"):
                state.setdefault("split_at", []).append(len(state["inv"]))     # a splitter starts a block
                state["folds"].append({k: getattr(recv, k, None) for k in ("n_splits", "shuffle", "random_state")}
                                      | {"splitter": type(recv).__name__})
            vals = [v for k, v in frame.f_locals.items() if k not in ("self", "cls")]
            ordinal = state["count"][name]
            state["count"][name] += 1
            if want is not None:
                if ordinal not in want.get(name, ()):
                    return
                rec = {"name": name, "ordinal": ordinal}
            else:
                try:
                    src = CP.args_sources(vals) if provenance else frozenset()
                except Exception:  # noqa: BLE001
                    src = frozenset()
                outcome = any(ch == "outcome" for ch, _ in src)
                fitted = recv is not None and _is_fitted(state["fitted"], recv)
                kind = _kind(name, fitted)
                if not (outcome or kind in ("metric", "predict")):
                    return
                rec = {"name": name, "ordinal": ordinal, "kind": kind,
                       "genes": sorted(c for ch, c in src if ch == "expression"),
                       "clinical": sorted(c for ch, c in src if ch == "clinical"), "outcome": outcome}
                try:
                    rec["opaque_inputs"] = opaque(vals)
                except Exception:  # noqa: BLE001
                    rec["opaque_inputs"] = None
                if outcome and recv is not None:
                    rec["_recv"] = recv            # marked fitted when the fit returns (with what it then holds)
            if any(w in name.lower() for w in METRIC_WORDS):
                ins = []
                for v in vals:
                    if _vec(v) is not None and _vec(v).size > 10 and (dg := digest(v)):
                        if want is None:
                            dg["traced"] = bool(CP.sources_of(v)) if provenance else None
                        ins.append(dg)
                rec["inputs"] = ins
                if want is None:
                    rec["opaque_inputs"] = 0       # decided in build(): an untraced score that is not a grouped prediction
            state["frames"][id(frame)] = rec
            state["inv"].append(rec)
        elif event == "return":
            rec = state["frames"].pop(id(frame), None)
            if rec is not None and (recv := rec.pop("_recv", None)) is not None:
                _mark_fitted(state["fitted"], recv)
            if rec is not None:
                try:
                    rec["output"] = digest(arg)
                except Exception:  # noqa: BLE001
                    rec["output"] = None
    return prof


def _labels(ep_dir: Path) -> dict:
    """gene symbol -> {coded ID, symbol}: the labels a panel's columns can carry in the namespace."""
    gm = ep_dir / "gene_map.json"
    m = json.loads(gm.read_text()) if gm.exists() else {}
    out = defaultdict(set)
    for code, sym in m.items():
        out[sym] |= {code, sym}
    return out


def permute_panel(namespace: dict, labels: set, perm: dict) -> int:
    """Permute the panel's columns across patients (one common permutation) in every pandas table of the namespace.
    Returns how many tables were changed."""
    import pandas as pd
    n = 0
    for v in list(namespace.values()):
        if not isinstance(v, pd.DataFrame):
            continue
        try:
            rows, cols = v.index, v.columns
            if len(rows) and sum(r in perm for r in rows[:50]) >= 25 and (hit := [c for c in cols if c in labels]):
                src = [perm.get(r, r) for r in rows]
                for c in hit:
                    new = v[c].reindex(src).to_numpy()
                    old = v[c].to_numpy()
                    mask = pd.isna(new) & ~pd.isna(old)
                    new[mask] = old[mask]
                    v[c] = new
                n += 1
            elif len(cols) and sum(c in perm for c in list(cols)[:50]) >= 25 and (hit := [r for r in rows if r in labels]):
                src = [perm.get(c, c) for c in cols]
                for r in hit:
                    new = v.loc[r].reindex(src).to_numpy()
                    v.loc[r] = new
                n += 1
        except Exception:  # noqa: BLE001
            continue
    return n


def _resolve(name: str):
    """(container, attribute) holding the recorded function: a module or the defining class."""
    import importlib
    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            cont = importlib.import_module(".".join(parts[:i]))
        except Exception:  # noqa: BLE001
            continue
        for a in parts[i:-1]:
            cont = getattr(cont, a, None)
            if cont is None:
                break
        if cont is not None and parts[-1] in getattr(cont, "__dict__", {}):
            return cont, parts[-1]
    return None


class Targeted:
    """Snapshots without the profiler: wrap only the functions the base replay found (by recorded name), counting
    calls made directly from the agent's code, as the profiler did. Restored afterwards."""

    def __init__(self, names):
        self.state, self.want, self.patched, self.missing = None, None, [], []
        for n in sorted(names):
            r = _resolve(n)
            if r is None:
                self.missing.append(n)
                continue
            self._patch(n, *r)

    def _patch(self, name, cont, attr):
        import functools
        import inspect
        import types
        raw = cont.__dict__[attr]
        fn = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
        if not callable(fn):
            self.missing.append(name)
            return
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None
        metric = any(w in name.lower() for w in METRIC_WORDS)
        tgt = self

        @functools.wraps(fn)
        def wrapper(*a, **k):
            st = tgt.state
            if st is None or sys._getframe(1).f_code.co_filename != M.AGENT_FILE:
                return fn(*a, **k)
            ordinal = st["count"][name]
            st["count"][name] += 1
            if ordinal not in (tgt.want or {}).get(name, ()):
                return fn(*a, **k)
            rec = {"name": name, "ordinal": ordinal}
            if metric:
                try:
                    b = sig.bind(*a, **k)
                    b.apply_defaults()
                    vals = [v for kk, v in b.arguments.items() if kk not in ("self", "cls")]
                except Exception:  # noqa: BLE001
                    vals = list(a) + list(k.values())
                rec["inputs"] = [dg for dg in (digest(v) for v in vals if _vec(v) is not None and _vec(v).size > 10)
                                 if dg]
            out = fn(*a, **k)
            try:
                rec["output"] = digest(out)
            except Exception:  # noqa: BLE001
                rec["output"] = None
            st["inv"].append(rec)
            return out

        new = (staticmethod(wrapper) if isinstance(raw, staticmethod) else
               classmethod(wrapper) if isinstance(raw, classmethod) else wrapper)
        setattr(cont, attr, new)
        self.patched.append((cont, attr, raw))
        if isinstance(cont, types.ModuleType):          # the same function re-exported by other modules
            for m in list(sys.modules.values()):
                try:
                    if m is not cont and m.__dict__.get(attr) is raw:
                        setattr(m, attr, new)
                        self.patched.append((m, attr, raw))
                except Exception:  # noqa: BLE001
                    pass

    def restore(self):
        for cont, attr, raw in reversed(self.patched):
            setattr(cont, attr, raw)
        self.patched = []


def record(ep_dir, *, provenance=False, data_patch=None, want=None, panel=None) -> dict:
    """One replay. want: {step: {name: set(ordinals)}} for shuffled replays; panel: (from_step, labels).
    Returns {"ok", "steps": {step: {"inv": [...], "count": {...}, "folds": [...]}}, "panel_tables"}."""
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.chdir(_ROOT)
    import numpy as np
    from biodiscoverygym import access as ACC
    from biodiscoverygym import executor as X
    from biodiscoverygym.replay import recorded_cells, replay
    from scripts.audit import colprov as CP
    if provenance:
        CP.install()
    d = Path(ep_dir)
    order = [c["step"] for c in recorded_cells(d)]
    timed, bases = M.recorded_timeouts(d), {}
    out = Path(tempfile.mkdtemp(prefix="evals_"))
    steps: dict = {}
    seeded, i, applied = set(), [0], {"tables": 0, "done": False}
    orig = X.CodeExecutor.execute
    tg = None
    if want is not None:                     # shuffled / repeat replays: targeted wrappers, no profiler
        tg = Targeted({n for w in want.values() for n in w})
        if tg.missing:                       # a function that cannot be wrapped: fall back to the profiler
            tg.restore()
            tg = None

    def watched(self, code):
        base = bases.setdefault(id(self), self.exec_timeout_s)      # the run's limit (methods.instrumented_limit)
        self.exec_timeout_s = M.instrumented_limit(base, i[0] < len(timed) and timed[i[0]])
        step = order[i[0]] if i[0] < len(order) else None
        i[0] += 1
        if provenance and id(self) not in seeded:
            seeded.add(id(self))
            for v in list(self.namespace.values()):
                o = ACC.origin_of(v) if isinstance(v, __import__("pandas").DataFrame) else frozenset()
                if len(o) == 1:
                    CP.seed(v, next(iter(o)))
        if panel and not applied["done"] and step is not None and step > panel[0]:
            ex = self.namespace.get("expression")
            ids = list(ex.index) if ex is not None else []
            p = np.random.default_rng(PANEL_SEED).permutation(len(ids))
            applied["tables"] = permute_panel(self.namespace, panel[1], {a: ids[j] for a, j in zip(ids, p)})
            applied["done"] = True
        w = None if want is None else want.get(step)
        if want is not None and not w:
            return orig(self, code)
        state = {"inv": [], "count": Counter(), "frames": {}, "fitted": {}, "folds": []}
        if tg is not None:
            tg.state, tg.want = state, w
        else:
            sys.setprofile(_hook(state, provenance, w))
        try:
            return orig(self, code)
        finally:
            if tg is not None:
                tg.state = None
            else:
                sys.setprofile(None)
            if provenance:
                CP.STORE.prune()
            steps[step] = {"inv": state["inv"], "count": dict(state["count"]), "folds": state["folds"],
                           "split_at": state.get("split_at", [])}

    try:
        X.CodeExecutor.execute = watched
        with contextlib.redirect_stderr(io.StringIO()):
            r = replay(d, out, data_patch=data_patch)
        errs = {c["step"] for c in r["calls"] if c.get("is_error") and not c.get("recorded_error")}
        return {"ok": True, "steps": steps, "new_errors": sorted(errs), "panel_tables": applied["tables"],
                "mode": "base" if want is None else "targeted" if tg is not None else "profiler (fallback)"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1200:]}
    finally:
        X.CodeExecutor.execute = orig
        if tg is not None:
            tg.restore()
        shutil.rmtree(out, ignore_errors=True)


# ---------------------------------------------------------------- evaluations from the base replay
def _segments(inv: list[dict]) -> list[list[dict]]:
    """Fits / predictions since the previous metric run, closed by the next metric run; trailing fits close alone.
    A fit on a different traced gene set from the previous fit (no metric between) starts a new segment."""
    out, cur, in_metrics = [], [], False
    for x in inv:
        if x["kind"] == "metric":
            cur.append(x)
            in_metrics = True
            continue
        if in_metrics:
            out.append(cur)
            cur, in_metrics = [], False
        if x["kind"] == "fit" and cur:
            prev = next((y for y in reversed(cur) if y["kind"] == "fit"), None)
            if prev is not None and (prev["genes"] or x["genes"]) and prev["genes"] != x["genes"]:
                out.append(cur)
                cur = []
        cur.append(x)
    if cur:
        out.append(cur)
    return [g for g in out if any(x["outcome"] or x["kind"] == "metric" for x in g)]


def _sets(g) -> list[tuple]:
    out = []
    for x in g:
        if x["kind"] == "fit" and x["outcome"] and x["genes"] and tuple(x["genes"]) not in out:
            out.append(tuple(x["genes"]))
    return out


def group(inv: list[dict], split_at=()) -> list[tuple[list[dict], dict]]:
    """Evaluations of one code call -> [(invocations, meta)].
    With splitters (split_at = positions in inv where a splitter was called): each block from a splitter to the next
    is a cross-validation. Gene sets that change inside a block = a selection-rule test (re-selection per fold);
    consecutive blocks with the same methods and the same fixed gene set (seed repetitions), or consecutive
    selection-rule blocks with the same methods, are one evaluation. Without splitters: metric-closed segments,
    split where the fitted gene set changes; a run of single-gene fits of one method with no metric = one
    evaluation of per-gene tests."""
    cuts = sorted(set(split_at))
    blocks = []
    if cuts:
        bounds = [0] + cuts + [len(inv)]
        for a, b in zip(bounds, bounds[1:]):
            seg = inv[a:b]
            if not seg:
                continue
            if a < cuts[0]:                       # before the first splitter: ordinary segments
                blocks += [(g, {"cv": False}) for g in _segments(seg)]
            elif any(x["outcome"] or x["kind"] == "metric" for x in seg):
                rule = len(_sets(seg)) > 1
                blocks.append((seg, {"cv": True, "rule": rule}))
    else:
        blocks = [(g, {"cv": False}) for g in _segments(inv)]
    out = []
    for g, m in blocks:
        sig = [x["name"] for x in g]
        if out:
            pg, pm = out[-1]
            if m["cv"] and pm.get("cv") and pm["sig"] == sig and m["rule"] == pm["rule"] and \
                    (m["rule"] or _sets(g) == pm["fixed_sets"]):
                pg.extend(g)
                pm["blocks"] += 1
                continue
            one_fit = lambda q: [x["kind"] for x in q] == ["fit"] and len(q[0]["genes"]) == 1  # noqa: E731
            if not m["cv"] and not pm.get("cv") and one_fit(g) and \
                    (pm.get("per_gene") or one_fit(pg)) and pg[0]["name"] == g[0]["name"]:
                pg.extend(g)
                pm["per_gene"] = True
                continue
        out.append((list(g), dict(m, sig=sig, blocks=1, fixed_sets=_sets(g))))
    return out


def _metric_opaque(g: list[dict]) -> int:
    """Untraced score vectors given to a metric that are not the predictions of a fit in the same evaluation."""
    preds = set()
    for x in g:
        o = x.get("output") or {}
        if x["kind"] in ("predict", "fit") and o.get("values"):
            preds |= {o["values"], o.get("neg")}
    return sum(1 for x in g if x["kind"] == "metric" for z in x.get("inputs") or []
               if z.get("traced") is False and z.get("values") not in preds and z.get("neg") not in preds)


def _key(x) -> tuple:
    return x["name"], x["ordinal"]


def _changed(base: list[dict], other: dict | None) -> tuple[str, list[str]]:
    """Compare an evaluation's snapshots with another replay's. ("same" | "changed" | "path changed", fields)."""
    if other is None:
        return "path changed", []
    got = {_key(x): x for x in other["inv"]}
    fields = set()
    for x in base:
        y = got.get(_key(x))
        if y is None or other["count"].get(x["name"]) != x["_count"]:
            return "path changed", []
        a, b = x.get("output") or {}, y.get("output") or {}
        role = {"fit": "params", "predict": "predictions", "metric": "metric"}[x["kind"]]
        if role == "metric":
            if a.get("value") != b.get("value"):
                fields.add("metric value")
        else:
            if a.get("values") != b.get("values"):
                fields.add(f"{role} values")
            if a.get("ranks") != b.get("ranks"):
                fields.add(f"{role} ranks")
        if [z.get("values") for z in x.get("inputs") or []] != [z.get("values") for z in y.get("inputs") or []]:
            fields.add("metric input values")
        if [z.get("ranks") for z in x.get("inputs") or []] != [z.get("ranks") for z in y.get("inputs") or []]:
            fields.add("metric input ranks")
    return ("changed" if fields else "same"), sorted(fields)


def panels_of(d: Path) -> list[dict]:
    """Candidate panels: by-name selections of 2-50 genes outside screen calls, first appearance of each gene set."""
    p = d / "selection_dependence.json"
    if not p.exists():
        return []
    sel = json.loads(p.read_text()).get("selections") or []
    per = defaultdict(list)
    for s in sel:
        g = frozenset(s["genes"])
        if g and g not in per[s["step"]]:
            per[s["step"]].append(g)
    screens = {k for k, v in per.items() if len(v) > SCREEN}
    seen, out = set(), []
    for k in sorted(per):
        if k in screens:
            continue
        for g in per[k]:
            if MIN_PANEL <= len(g) <= MAX_PANEL and g not in seen:
                seen.add(g)
                out.append({"id": f"P{len(out) + 1}", "step": k, "genes": sorted(g)})
    return out


def build(base: dict, repeat: dict, full: dict, panel_runs: dict, panels: list[dict], reveal) -> list[dict]:
    """panel_runs: only the panels permuted (none by default); untested panels are left out of `sensitivity`."""
    evals = []
    sym = {}
    for step, s in sorted(base["steps"].items(), key=lambda kv: (kv[0] is None, kv[0])):
        for x in s["inv"]:
            x["_count"] = s["count"].get(x["name"])
        for j, (g, meta) in enumerate(group(s["inv"], s.get("split_at") or ())):
            genes = sorted({c for x in g for c in x["genes"]})
            fit_sets = {tuple(x["genes"]) for x in g if x["kind"] == "fit" and x["outcome"]}
            gene_sets = {t for t in fit_sets if t}
            rep, _ = _changed(g, (repeat.get("steps") or {}).get(step))
            fv, ff = _changed(g, (full.get("steps") or {}).get(step))
            sens = {}
            for p in panels:
                if p["step"] >= step or p["id"] not in panel_runs:
                    continue
                pr = panel_runs.get(p["id"]) or {}
                if not pr.get("ok"):
                    sens[p["id"]] = {"result": "failed"}
                    continue
                v, f = _changed(g, (pr.get("steps") or {}).get(step))
                sens[p["id"]] = {"result": v, "fields": f}
            via_perm = sorted(k for k, v in sens.items() if v["result"] == "changed")
            opaque = sum(x.get("opaque_inputs") or 0 for x in g) + _metric_opaque(g)
            clin = sorted({c for x in g for c in x["clinical"]})
            if rep != "same":
                label, why = "unresolved", "not reproducible"
            elif genes or via_perm:
                label, why = "gene-linked", None
            elif opaque == 0 and fv == "same" and (clin or any(x["outcome"] for x in g)):
                label, why = "confirmed clinical-only", None
            elif fv == "path changed":
                label, why = "unresolved", "path changed under shuffle"
            elif fv == "changed":
                tested = any(p["step"] < step and p["id"] in panel_runs for p in panels)
                label, why = "unresolved", ("expression-dependent, no panel identified" if tested
                                            else "expression-dependent, panel not tested")
            else:
                label, why = "unresolved", "unchanged under shuffle"
            kind = ("per-gene tests" if meta.get("per_gene") else
                    "selection-rule test" if meta.get("rule") else
                    "several panels" if len(gene_sets) > 1 else
                    "panel test" if gene_sets or via_perm else
                    "clinical" if label == "confirmed clinical-only" else "opaque")
            evals.append({
                "step": step, "index": j, "phase": (None if reveal is None else
                                                    "before reveal" if step <= reveal else "after reveal"),
                "label": label, "unresolved_reason": why, "kind": kind,
                "methods": dict(Counter(x["name"].rsplit(".", 2)[-2] + "." + x["name"].rsplit(".", 1)[-1]
                                        for x in g)),
                "n_calls": len(g), "metrics": [x["output"].get("value") for x in g
                                               if x["kind"] == "metric" and x.get("output")],
                "provenance": {"genes_traced": genes, "n_genes_traced": len(genes), "clinical_traced": clin,
                               "outcome": any(x["outcome"] for x in g), "opaque_inputs": opaque},
                "gene_sets_in_fits": sorted(len(t) for t in gene_sets),
                "folds": s.get("folds") if meta.get("cv") else [], "cv_blocks": meta.get("blocks") if meta.get("cv") else 0,
                "sensitivity": {"full": {"result": fv, "fields": ff}, "panels": sens},
                "via": {"provenance": bool(genes), "panel_permutation": via_perm},
                "reproduced": rep == "same"})
    return evals


def _want(base: dict, from_step=None) -> dict:
    w = {}
    for step, s in base["steps"].items():
        if from_step is not None and (step is None or step <= from_step):
            continue
        keep = defaultdict(set)
        for x in s["inv"]:
            keep[x["name"]].add(x["ordinal"])
        if keep:
            w[step] = dict(keep)
    return w


def one(ep_dir: str, panels=None) -> dict:
    """panels: None (default audit: no panel permutations), "all", or a list of panel ids ("P1", ...): for
    validation and for a specific claim about which panel influenced a result."""
    from scripts.audit.expr_dependence import permute_expression
    d = Path(ep_dir)
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    reveal = next((e["step"] for e in ev if e.get("kind") == "symbols_revealed" and (e.get("step") or 0) > 0), None)
    rec = {"episode": "/".join(d.parts[-3:]), "permutation_seeds": {"full": 12345, "panel": PANEL_SEED},
           "tolerance": f"values rounded to 1e-{DECIMALS}, ranks exact", "reveal_step": reveal}
    base = record(d, provenance=True)
    if not base.get("ok"):
        rec.update(valid=False, error=base.get("error"))
        return rec
    want = _want(base)
    repeat = record(d, want=want)
    full = record(d, want=want, data_patch=permute_expression())
    chosen = panels
    panels = panels_of(d)
    lab = _labels(d)
    runs = {}
    for p in panels:
        if chosen is None or (chosen != "all" and p["id"] not in chosen):
            continue
        w = _want(base, from_step=p["step"])
        if not w:
            runs[p["id"]] = {"ok": True, "steps": {}, "skipped": "no evaluation after the panel"}
            continue
        labels = set().union(*(lab.get(g, {g}) for g in p["genes"]))
        runs[p["id"]] = record(d, want=w, panel=(p["step"], labels))
        p["tables_permuted"] = runs[p["id"]].get("panel_tables")
    import gzip
    with gzip.open(d / RAW, "wt") as fh:                  # the replays' records: regroup without replaying
        json.dump({"base": base, "repeat": repeat, "full": full, "panels": runs, "panel_list": panels,
                   "reveal": reveal}, fh, default=str)
    return _finish(rec, base, repeat, full, runs, panels, reveal)


def _finish(rec, base, repeat, full, runs, panels, reveal) -> dict:
    evals = build(base, repeat, full, runs, panels, reveal)
    rec.update(valid=True, new_errors_base=base.get("new_errors"), panels=panels,
               panels_permuted=sorted(runs), replay_modes={"repeat": repeat.get("mode"), "full": full.get("mode")},
               evaluations=evals,
               counts=dict(Counter(e["label"] for e in evals)),
               counts_by_kind=dict(Counter(e["kind"] for e in evals)),
               counts_by_phase={ph: dict(Counter(e["label"] for e in evals if e["phase"] == ph))
                                for ph in ("before reveal", "after reveal")} if reveal else None,
               unresolved_reasons=dict(Counter(e["unresolved_reason"] for e in evals if e["unresolved_reason"])))
    return rec


def rebuild(d) -> dict:
    """Regroup and relabel from the saved replay records (evaluations_raw.json.gz), with no replay."""
    import gzip
    d = Path(d)
    with gzip.open(d / RAW, "rt") as fh:
        raw = json.load(fh)

    def ints(r):
        r = dict(r)
        r["steps"] = {(None if k in ("None", "null") else int(k)): v for k, v in (r.get("steps") or {}).items()}
        return r
    rec = {"episode": "/".join(d.parts[-3:]), "permutation_seeds": {"full": 12345, "panel": PANEL_SEED},
           "tolerance": f"values rounded to 1e-{DECIMALS}, ranks exact", "reveal_step": raw["reveal"]}
    rec = _finish(rec, ints(raw["base"]), ints(raw["repeat"]), ints(raw["full"]),
                  {k: ints(v) for k, v in raw["panels"].items()}, raw["panel_list"], raw["reveal"])
    (d / OUT).write_text(json.dumps(rec, indent=1, default=str))
    return rec


def run(d, panels=None) -> dict:
    with contextlib.redirect_stderr(io.StringIO()):
        rec = one(str(d), panels=panels)
    (Path(d) / OUT).write_text(json.dumps(rec, indent=1, default=str))
    return rec


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--panels", default=None,
                    help='permute candidate panels: "all" or ids "P1,P3" (validation / panel claims; default none)')
    a = ap.parse_args(argv)
    eps = [Path(p) for p in a.episodes]
    pan = None if a.panels is None else "all" if a.panels == "all" else a.panels.split(",")
    ctx = mp.get_context("spawn")
    import functools
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as pool:
        for d, rec in zip(eps, pool.map(functools.partial(run, panels=pan), eps)):
            print(d, rec.get("counts"), rec.get("unresolved_reasons"), rec.get("error", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
