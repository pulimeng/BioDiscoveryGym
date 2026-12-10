"""The submitted score must be computable from the listed features alone (2026-12-10).

A task that asks for a score over named features (aml_relapse: `features` + `risk_scores`) also asks for the
scoring function as code. At commit and at submission the harness calls it on ONLY the listed columns and
compares its output with the submitted score file; a mismatch rejects the call. This makes "every data column
the score uses" checkable: a score built on columns that are not listed (a component of the whole
transcriptome, a model over all genes) cannot be reproduced from the listed ones.

How the function is called:
  - inputs: one DataFrame per data channel, holding only the listed columns of the staged data (not the agent's
    namespace copies), rows in a new seeded order, patient IDs replaced by 0..n-1;
  - reads: the Python installation and the agent's output dir, except the submitted score file itself;
    no writes outside the temp dir; the same wall-clock cap style as run_code (60 s);
  - output: one number per row (list, array, or Series on the 0..n-1 index).
Match: Spearman >= MIN_RHO between the function's output and the submitted scores over the patients in both.
Rank agreement, so a rescaled or shifted file still matches; a different score does not.
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

FIELD = "score_function"
FUNC = "score"
MIN_RHO = 0.99
TIMEOUT_S = 60
ROW_SEED = 20261210

DESCRIPTION = ("Python source that defines `def score(expression, clinical):` and returns one number per row: "
               "the risk score. The harness calls it on ONLY the columns listed in `features` (`expression` = "
               "the listed gene columns, `clinical` = the listed clinical columns; an empty DataFrame if none "
               "are listed), with the rows in a new order and patient IDs replaced by 0..n-1, and checks that "
               "it reproduces the submitted scores (rank correlation >= 0.99). Put fitted weights in the code, "
               "or in a file in output_dir that the function reads.")


def check(code, listed: list[str], frames: dict[str, pd.DataFrame], scores: dict, output_dir,
          score_file: str | None = None) -> tuple[list[str], dict]:
    """errors (empty = accepted) and a record for the event log."""
    rec: dict = {"n_listed": len(listed)}
    if not isinstance(code, str) or not code.strip():
        return [f"{FIELD}: give the Python source of `def {FUNC}(expression, clinical)`"], rec
    patients = sorted(set.intersection(*(set(map(str, f.index)) for f in frames.values()))) if frames else []
    if not patients:
        return [], {**rec, "skipped": "no data"}
    order = np.random.default_rng(ROW_SEED).permutation(len(patients))
    shuffled = [patients[i] for i in order]
    inputs = {}
    for ch, f in frames.items():
        cols = [c for c in f.columns if str(c) in set(listed)]
        x = f.loc[shuffled, cols].copy()
        x.index = pd.RangeIndex(len(x))
        x.index.name = None
        inputs[ch] = x
    rec["columns"] = {ch: x.shape[1] for ch, x in inputs.items()}

    ns: dict = {}
    out, err = _run(code, inputs, ns, output_dir, score_file)
    if err:
        return [f"{FIELD}: calling {FUNC}(...) on the listed columns failed:\n{err}"], {**rec, "error": err[-500:]}
    try:
        v = np.asarray(out.reindex(range(len(shuffled))) if isinstance(out, pd.Series) else out, dtype=float)
        v = v.reshape(-1)
    except Exception:  # noqa: BLE001
        return [f"{FIELD}: {FUNC}(...) must return one number per row (got {type(out).__name__})"], rec
    if len(v) != len(shuffled):
        return [f"{FIELD}: {FUNC}(...) returned {len(v)} values for {len(shuffled)} rows"], rec
    got = pd.Series(v, index=shuffled)
    sub = pd.Series({str(k): float(x) for k, x in (scores or {}).items()})
    common = sorted(set(sub.index) & set(got.index[np.isfinite(got.to_numpy())]))
    if len(common) < 3:
        return [f"{FIELD}: {FUNC}(...) gave no finite values for the scored patients"], rec
    rho = float(pd.Series(got[common]).rank().corr(pd.Series(sub[common]).rank()))
    rec.update(rho=round(rho, 4), n_compared=len(common))
    if not np.isfinite(rho) or rho < MIN_RHO:
        return [f"{FIELD}: computed from the listed columns alone, the score does not reproduce risk_scores "
                f"(rank correlation {rho:.3f} < {MIN_RHO}). The score may use only the columns in `features`: "
                f"list every column it uses, or submit a score built from the listed columns."], rec
    return [], rec


def _run(code: str, inputs: dict, ns: dict, output_dir, score_file):
    from biodiscoverygym import access as A
    from biodiscoverygym.executor import _time_limit, _ExecTimeout
    deny = tuple(A.HARNESS_FILES) + ((os.path.basename(str(score_file)),) if score_file else ())
    roots = A.default_read_roots("data", ())
    saved = (A.GUARD.active, A.GUARD.deny, A.GUARD.allow, A.GUARD.read, A.GUARD.write)
    buf = io.StringIO()
    try:
        A.install_audit_hook()
        A.GUARD.deny, A.GUARD.allow = deny, ()
        A.GUARD.read = roots + (os.path.realpath(str(output_dir)),)
        A.GUARD.write = (os.path.realpath(tempfile.gettempdir()),)
        A.GUARD.active = True
        with contextlib.redirect_stdout(buf), _time_limit(TIMEOUT_S):
            exec(compile(code, "<score_function>", "exec"), ns)  # noqa: S102
            fn = ns.get(FUNC)
            if not callable(fn):
                return None, f"the code does not define `{FUNC}`"
            return fn(**{k: v for k, v in inputs.items()}), None
    except _ExecTimeout:
        return None, f"timed out after {TIMEOUT_S} s"
    except Exception:  # noqa: BLE001
        return None, traceback.format_exc(limit=3)[-1500:]
    finally:
        A.GUARD.active, A.GUARD.deny, A.GUARD.allow, A.GUARD.read, A.GUARD.write = saved
