"""
CodeExecutor: stateful Python execution environment for Task A (cohort analysis) agents.

- Maintains a persistent namespace across calls (variables survive between run_code invocations)
- Pre-loads expression + metadata from this process's staging dir (biodiscoverygym/paths.py)
- Captures stdout and returns it as a string
- Blocks access to internal keys, raw TCGA source files, and prior scored results
- Network access blocking is handled externally by sandbox.py

Task B (target discovery) uses TargetDiscoveryExecutor in executor_target.py, which has
its own block list covering the reference datasets it pre-loads with anonymized gene names.
"""

from __future__ import annotations

import contextlib
import io
import os
import signal
import threading
import time
import traceback
from pathlib import Path


def rng_fingerprint() -> dict:
    """Hashes of the global random generators' state: NumPy's legacy global (np.random.*, and
    scikit-learn / scipy with random_state=None) and Python's `random`. Reading the state does not
    advance it."""
    import hashlib
    import random
    out = {}
    try:
        import numpy as np
        name, keys, pos, has_gauss, cached = np.random.get_state()
        out["numpy"] = hashlib.sha1(keys.tobytes() + f"{name}{pos}{has_gauss}{cached}".encode()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        pass
    out["python"] = hashlib.sha1(repr(random.getstate()).encode()).hexdigest()[:16]
    return out


def rng_advanced(before: dict | None) -> list[str]:
    if not before:
        return []
    after = rng_fingerprint()
    return sorted(k for k in after if before.get(k) != after[k])

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before any other matplotlib import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from biodiscoverygym.paths import episode_data_dir
from biodiscoverygym.tools.multimodal import multimodal_cluster


# Paths the Task A cohort agent must not read.
# data/tcga, data/external — raw source files contain real gene/sample names and could
#   reveal cohort identity or bypass anonymization entirely.
# results/ and _evaluation — block traversal to prior scored episodes and gene maps.
# Geneset paths are gated (see _GENESET_BLOCKS below) and lifted at Stage 5 codebook reveal.
# Reference databases (depmap, gtex, gnomad, etc.) are NOT blocked here — Task A agents
# may cross-reference them legitimately after the codebook is revealed. Task B has its own
# executor (executor_target.py) with a separate block list covering those paths.
_BLOCKED_SUBSTRINGS = (
    "data/sealed",
    ".biodiscoverygym/vault",
    "episode_key",
    "data/tcga",
    "data/external",  # raw source files with real gene/sample names
    "data/subtypes",
    "data/genesets",
    "data/cancer_genes",
    "gene_map.json",
    "_gene_map",
    "_evaluation",
    "results/",
)

# Blocks that are lifted when the gene codebook is revealed at Stage 5.
# Genesets are blocked during anonymized stages to prevent inference of gene
# identity from pathway membership (e.g., reading KRAS signaling members to
# identify GENE_XXXXX = KRAS before the codebook is released).
_GENESET_BLOCKS = ("data/genesets", "data/cancer_genes")

# Reference folders under data/ an agent may read (gene sets / cancer genes stay gated by
# _GENESET_BLOCKS until the codebook is delivered). Everything else under data/ is refused at open time.
REFERENCE_DIRS = ("genesets", "cancer_genes", "opentargets", "networks")

# Staging files the core loads under fixed names (the TCGA cohort layout).
_CORE_FILES = ("expression", "mutations", "methylation", "cna")

# Hard cap on output length returned to Claude (characters)
_MAX_OUTPUT_CHARS = 20_000

# Wall-clock cap on a SINGLE run_code call. Agents occasionally write correct but
# pathologically slow analyses: a per-gene t-test loop plus a CNA enrichment loop that
# re-evaluated `[('amp', cc>0), ('del', cc<0)]` (two full copy-number matrix comparisons)
# inside its innermost loop once ran 21.4h and returned *successfully* — silently
# dominating a 21.5h episode whose science was otherwise correct. Observed healthy calls:
# median 0.1s, p99 37.5s — 600s leaves ~16x headroom over the p99 while bounding the tail.
_EXEC_TIMEOUT_S = 600

_TIMEOUT_MSG = (
    "TimeoutError: this run_code call exceeded the {t}s wall-clock limit and was interrupted.\n"
    "Any stdout above is partial (printed before the interrupt), and the namespace may now hold "
    "partially-assigned variables from this call — re-assign anything you intend to reuse.\n"
    "The usual cause is an un-vectorized loop over genes/samples. Prefer array operations: e.g. a "
    "per-gene `for g in genes: stats.ttest_ind(a[g], b[g])` over thousands of genes should become a "
    "single `stats.ttest_ind(A, B, axis=0)` on the stacked arrays, which is ~1000x faster.\n"
    "Rewrite the analysis vectorized and call run_code again."
)


@contextlib.contextmanager
def _threaded_joblib():
    try:
        import joblib
        ctx = joblib.parallel_config(backend="threading") if hasattr(joblib, "parallel_config") \
            else joblib.parallel_backend("threading")
    except Exception:
        yield
        return
    with ctx:
        yield


class _ExecTimeout(BaseException):
    """Raised inside exec() by the SIGALRM handler when a call overruns.

    BaseException, not Exception (2026-11-09): agent code that wraps a loop in
    `try: ... except Exception: continue` swallowed the one-shot timeout and ran on unbounded
    (a Sonnet rebuttal episode at 99% CPU for 45 min past the 600 s cap). The alarm also
    re-fires every 30 s after the cap, so even a bare `except:` loop is eventually broken.
    Only episodes that would otherwise hang are affected."""


@contextlib.contextmanager
def _time_limit(seconds: int):
    """
    Wall-clock cap on one exec() call, via SIGALRM.

    exec() runs in-process so the namespace persists across run_code calls, which rules
    out the usual subprocess-with-timeout approach. SIGALRM raises at the next bytecode
    boundary — that catches the Python-level loops which are the actual hazard here. A
    single long-running C call (one huge BLAS/numpy op) won't interrupt until it returns
    to the interpreter; that's an accepted gap, since those aren't the observed failure.

    No-ops where SIGALRM can't be used (non-Unix, or off the main thread).
    """
    if (
        seconds <= 0
        or not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return

    def _handler(signum, frame):  # noqa: ARG001
        raise _ExecTimeout

    prev = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds, 30)  # then every 30 s until the block exits
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)


class CodeExecutor:
    """
    Stateful Python sandbox.

    Usage:
        executor = CodeExecutor(data_dir="data")
        out = executor.execute("print(expression.shape)")
        # → "(1095, 19938)\\n"
    """

    def __init__(
        self,
        data_dir: str | Path = "data",
        output_dir: str | Path | None = None,
        exec_timeout_s: int = _EXEC_TIMEOUT_S,
        extra_blocked: tuple[str, ...] = (),
        extra_references: tuple[str, ...] = (),
    ):
        data_dir = Path(data_dir)
        self.output_dir = Path(output_dir) if output_dir else Path("results") / "misc"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._blocked: list[str] = list(_BLOCKED_SUBSTRINGS) + [b for b in extra_blocked
                                                                  if b not in _BLOCKED_SUBSTRINGS]
        self.namespace: dict = self._build_namespace(data_dir)
        self.timing_log: list[dict] = []
        # Runtime access log (biodiscoverygym/access.py): per call, which data channels were USED
        # (pandas operations / numpy conversion on tagged data, or numpy arrays derived from it),
        # which were only referenced, and which files were opened for reading.
        self.access_log: list[dict] = []
        self.delivered_files: dict[str, str] = {}   # output-dir file -> delivered item name
        self._data_vars: dict[str, int] = {}         # name -> call that bound it from data
        from biodiscoverygym import access as _access
        _access.install_audit_hook()
        _access.install_reader_guards()
        self._allow_roots = tuple(os.path.realpath(p) for p in (self.output_dir, episode_data_dir(data_dir)))
        # Read ALLOWLIST (access.GUARD): the episode's dirs, the Python install, fonts / temp, and the
        # reference folders below; everything else in the repo and the home dir is refused. Gated
        # references (gene sets before the codebook) are refused by the blocked tokens on top.
        self._read_roots = _access.default_read_roots(data_dir, REFERENCE_DIRS + tuple(extra_references))
        self._write_roots = tuple(os.path.realpath(p) for p in {__import__("tempfile").gettempdir()})
        self._exec_count: int = 0
        self.exec_timeout_s = exec_timeout_s  # per-call wall-clock cap; <=0 disables

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_variable(self, name: str, value) -> None:
        """Put data into the agent's namespace mid-episode (a scheduled release), tagged with its
        channel for runtime access logging like the data loaded at the start."""
        from biodiscoverygym.access import tag
        self.namespace[name] = tag(value, name) if isinstance(value, pd.DataFrame) else value

    def add_delivered(self, name: str, value: dict, file: str | None = None) -> None:
        """A harness-delivered item (codebook) into the namespace, and optionally to a file in the
        output dir; reads of either are recorded as `delivered` (not data) in the access log."""
        from biodiscoverygym.access import tag_delivered
        self.namespace[name] = tag_delivered(dict(value), name)
        if file:
            self.delivered_files[file] = name

    def unblock_genesets(self) -> None:
        """Lift the geneset file blocks after the gene codebook has been revealed."""
        self._blocked = [b for b in self._blocked if b not in _GENESET_BLOCKS]

    def execute(self, code: str) -> str:
        """
        Execute code in the persistent namespace. Returns stdout (truncated
        to _MAX_OUTPUT_CHARS) or an error traceback string.
        """
        violation = self._check_blocked_paths(code)
        if violation:
            output = f"PermissionError: access to '{violation}' is not permitted during an episode."
            self.timing_log.append({
                "call_num": self._exec_count,
                "exec_time_s": 0.0,
                "output_chars": len(output),
                "is_error": True,
            })
            self.access_log.append({"call_num": self._exec_count, "used": [], "used_derived": [],
                                    "referenced_only": [], "files": [], "blocked": True})
            self._exec_count += 1
            return output

        from biodiscoverygym import access as A
        try:   # compile once to know which names the cell can load; same "<string>" filename as exec
            code_obj = compile(code, "<string>", "exec")
            names = A.names_in(code_obj)
        except SyntaxError:
            code_obj, names = None, set()
        before = {n: id(self.namespace.get(n)) for n in names}
        self._free = A.free_names(code)          # read-before-assigned names: the variable chain
        self._mutated = A.mutated_names(code)    # names changed in place by the cell
        self._keys_before = set(self.namespace)
        A.REC.used, A.REC.files, A.REC.writes, A.REC.delivered, A.REC.columns = set(), [], [], set(), {}
        A.REC.listed = []
        A.REC.analysed, A.REC.analysed_all = {}, set()
        buf = io.StringIO()
        self._rng_before = rng_fingerprint()
        t0 = time.perf_counter()
        timed_out = False
        try:
            A.REC.active = True
            A.GUARD.deny, A.GUARD.allow = tuple(self._blocked), self._allow_roots
            A.GUARD.read, A.GUARD.write, A.GUARD.active = self._read_roots, self._write_roots, True
            # joblib on threads, not worker processes: n_jobs=-1 keeps working while no process is
            # started (a child process would run without the file guard)
            with contextlib.redirect_stdout(buf), _time_limit(self.exec_timeout_s), _threaded_joblib():
                exec(code if code_obj is None else code_obj, self.namespace)  # noqa: S102
            is_error = False
        except _ExecTimeout:
            # Recoverable by design: surfaced to the agent as a normal tool error so it can
            # rewrite the call vectorized and continue, rather than aborting the episode.
            buf.write("\n" + _TIMEOUT_MSG.format(t=self.exec_timeout_s))
            is_error = True
            timed_out = True
        except Exception:
            buf.write(traceback.format_exc())
            is_error = True
        finally:
            # Free any matplotlib figures the call created. pyplot keeps every figure
            # alive in its global registry until explicitly closed; across ~100 stateful
            # run_code calls on a large cohort that accumulation is a real memory leak
            # (a contributor to OOM kills on big cohorts like BRCA). Agents save figures
            # within the same call, so closing here is safe.
            A.GUARD.active = False
            plt.close("all")
            A.REC.active = False
        exec_time = time.perf_counter() - t0
        self._record_access(A, names, before)

        output = buf.getvalue()
        if is_error:
            output = f"Error:\n{output}"
        if len(output) > _MAX_OUTPUT_CHARS:
            output = output[:_MAX_OUTPUT_CHARS] + f"\n... [truncated — {len(output)} chars total]"
        output = output if output else "(no output)"

        self.timing_log.append({
            "call_num": self._exec_count,
            "exec_time_s": round(exec_time, 4),
            "output_chars": len(output),
            "is_error": is_error,
            "timed_out": timed_out,
        })
        self._exec_count += 1
        return output

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _record_access(self, A, names: set, before: dict) -> None:
        used, derived = set(A.REC.used), set()
        for n in names:                    # numpy arrays the cell referenced (identity, any name)
            v = self.namespace.get(n)
            if isinstance(v, np.ndarray):
                o, exact = A.REC.array_hit(v)
                (used if exact else derived).update(o)
        derived -= used
        if used:                           # arrays newly bound in this call, not traceable by identity
            for n in names:
                v = self.namespace.get(n)
                if isinstance(v, np.ndarray) and id(v) != before.get(n) and not A.REC.array_origin(v):
                    A.REC.register_array(v, used, exact=False)
        referenced = set(A.objects_origin(self.namespace, names)) - used - derived
        files = sorted({f for f in A.REC.files if "site-packages" not in f and "/lib/python" not in f})
        out = os.path.realpath(str(self.output_dir))
        written = sorted({os.path.relpath(os.path.realpath(f), out) for f in A.REC.writes
                          if os.path.realpath(f).startswith(out.rstrip("/") + "/")})
        delivered = set(A.REC.delivered) | {self.delivered_files[os.path.relpath(os.path.realpath(f), out)]
                                            for f in A.REC.files
                                            if os.path.relpath(os.path.realpath(f), out) in self.delivered_files}
        # live variable chain: names this call bound are data-derived when the call used data or
        # loaded a data-derived name; later calls that load them rest on data (and on that call)
        free = getattr(self, "_free", None)
        loaded = {n: self._data_vars[n] for n in names if n in self._data_vars and (free is None or n in free)}
        bound = ({n for n in names if n in self.namespace and id(self.namespace.get(n)) != before.get(n)}
                 | (set(self.namespace) - getattr(self, "_keys_before", set(self.namespace)))
                 # changed in place (x[k] = v, x.append(...)): this call is now its latest writer
                 | {n for n in (getattr(self, "_mutated", None) or ()) if n in self.namespace})
        if used or derived or loaded:
            for n in bound:
                self._data_vars[n] = self._exec_count
        else:
            for n in bound:
                self._data_vars.pop(n, None)
        A.REC.prune()
        from biodiscoverygym.provenance import file_sha256
        self.access_log.append({"call_num": self._exec_count, "used": sorted(used),
                                "used_derived": sorted(derived),
                                "referenced_only": sorted(referenced), "files": files,
                                "listed": list(A.REC.listed),
                                "files_written": written, "delivered": sorted(delivered),
                                "data_vars_loaded": dict(sorted(loaded.items())),
                                # columns selected by name, per channel (capped; whole-matrix ops: none)
                                "columns": {ch: sorted(c) for ch, c in sorted(A.REC.columns.items())},
                                # data columns that went into numpy (models, correlations), per channel;
                                # channels with more than access.ANALYSED_CAP such columns: analysed_all
                                "columns_analysed": {ch: sorted(c) for ch, c in sorted(A.REC.analysed.items())},
                                "analysed_all": sorted(A.REC.analysed_all),
                                # content at the end of the call: links a claim's file to the call
                                # that wrote that exact content (biodiscoverygym/provenance.py)
                                "files_written_sha256": {w: file_sha256(Path(out) / w) for w in written},
                                # global random generators this call advanced (drew from or reseeded).
                                # No variable carries them, so the variable chain cannot see that an
                                # unseeded call shifts a later one's draws; lineage links these calls.
                                "rng_advanced": rng_advanced(getattr(self, "_rng_before", None))})

    def _build_namespace(self, data_dir: Path) -> dict:
        """
        Seed the execution namespace with episode data + standard imports.
        expression and metadata are the only data pre-loaded — everything
        else is accessed by the agent via file reads.
        """
        episode_dir = episode_data_dir(data_dir)   # per-process; see biodiscoverygym/paths.py
        expression = None
        metadata = None

        expr_path = episode_dir / "expression.parquet"
        if expr_path.exists():
            expression = pd.read_parquet(expr_path)

        meta_path = episode_dir / "metadata.tsv"
        if meta_path.exists():
            metadata = pd.read_csv(meta_path, sep="\t", index_col=0)

        mutation = None
        mut_path = episode_dir / "mutations.parquet"
        if mut_path.exists():
            mutation = pd.read_parquet(mut_path)

        methylation = None
        meth_path = episode_dir / "methylation.parquet"
        if meth_path.exists():
            methylation = pd.read_parquet(meth_path)

        cna = None
        cna_path = episode_dir / "cna.parquet"
        if cna_path.exists():
            cna = pd.read_parquet(cna_path)

        from biodiscoverygym.access import tag
        ns: dict = {
            # Episode data, tagged with their channel for runtime access logging (invisible to the
            # agent: same values, same printing, same type names)
            "expression":  tag(expression, "expression"),
            "metadata":    tag(metadata, "metadata"),
            "mutation":    tag(mutation, "mutation"),        # samples × genes binary matrix (or None)
            "methylation": tag(methylation, "methylation"),  # samples × CpGs beta values (or None)
            "cna":         tag(cna, "cna"),                  # samples × genes int8 CNA calls (or None)
            # Task-specific data staged by a task adapter (TaskAdapter.stage): every other
            # <name>.parquet in the staging dir becomes the variable <name>
            **{f.stem: tag(pd.read_parquet(f), f.stem) for f in sorted(episode_dir.glob("*.parquet"))
               if f.stem not in _CORE_FILES},
            # Output directory — save all plots/tables here
            "output_dir": self.output_dir,
            # Standard scientific imports available without extra import
            "pd": pd,
            "np": np,
            "plt": plt,
            "matplotlib": matplotlib,
            # Multi-modal integrative clustering tool (MOFA+ / SNF / concat_pca)
            "multimodal_cluster": multimodal_cluster,
            # builtins available implicitly via exec — no need to re-add
        }
        return ns

    def _check_blocked_paths(self, code: str) -> str | None:
        """Return the first blocked substring found in code, or None."""
        for blocked in self._blocked:
            if blocked in code:
                return blocked
        return None
