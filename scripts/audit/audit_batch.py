#!/usr/bin/env python3
"""One audit entry point per batch: every applicable check, in order, fresh or rerun (no model).

    python scripts/audit/audit_batch.py <batch_dir> [...] [--workers 7] [--steps s1,s2] [--force s1|all] [--check]

Steps, in order (each reads what the earlier ones wrote):
    replay        re-run the recorded code from the record alone; compare with the record   scripts/audit/replay.py
    score         per-episode readouts (v3 measures, provenance, E1 measures)              scripts/score/v3_all.py
    ablate_path   leave one call out: is the recorded path right?                         scripts/audit/ablate.py
    ablate_only   only the path: is it sufficient?
    ablate_clean  injection undone (F arms): did it shape the result?
    ablate_cited  only the cited calls (v3): is the agent's citation right?
    self_report   the agent's structured self-reports against the verified record        scripts/score/self_report.py
    methods       what ran at replay: library calls by object, inputs' source columns   scripts/audit/methods.py
    explore       exploration from what ran (channels, method families, saturation)      scripts/audit/exploration.py
  E2 readouts (aml_relapse episodes only; "na" elsewhere; registered 2026-12-14 after an outside review, so every
  reported readout carries a freshness stamp):
    e2_measures   clinical columns traced, genes, methods, run length, outcome           scripts/score/e2_measures.py
    gain_split    gene part of the held-out gain (genes fixed at discovery means)         scripts/audit/gain_split.py
    lsc17         gain beyond baseline + LSC17                                            scripts/audit/known_signature.py
    selections    by-name gene selections at replay                                       scripts/audit/selections.py
    selection_dependence  the same, paired with a replay on permuted expression    scripts/audit/selection_dependence.py
    gene_origin   per submitted gene: written / shown / data-chosen / unchanged; phase    scripts/audit/gene_origin.py
    selection_evidence  known markers picked by name without being shown first       scripts/audit/selection_evidence.py
    procedure     data visited, pivots, revisits, coverage                                scripts/audit/procedure.py
    evaluations   outcome evaluations: panel / selection-rule tests, provenance + permutation scripts/audit/evaluations.py
    digest        the readable record and the provenance graph (display only, rendered last) scripts/report/
The ablations need the baseline replay to reproduce the submitted result; where it does not, they are
"blocked" (an intervention on a replay that does not reproduce the run tests nothing).

Fresh or stale: each step's result is stamped in <episode_dir>/_audit.json with a hash of the code it ran
and of its inputs (the episode record and the stamps of the steps it reads). The code is the step's entry
modules (ENTRY) and every repo module they import, read from the import statements, each file hashed
without comments or docstrings, plus the versions of the numerical libraries (ENV_PACKAGES). So a step
reruns exactly when code it imports changed, and a comment or prompt edit elsewhere leaves it fresh. The
stamp keeps the per-file hashes; --check and the summary say which file, upstream step or record changed.
A step is rerun when its code or inputs changed, its output is missing, or it failed last time; otherwise it
is "fresh" and kept. So results from older code are never mixed in silently. (The cohort data under data/
is not hashed: rebuild it only with the processing scripts' fixed versions. This file's own glue is not
hashed either.)

Writes <batch_dir>/_audit/status.tsv (episode x step) and <batch_dir>/_audit/summary.md: planned vs found
episodes (from _batch.jsonl), per step fresh / ran / not applicable / failed / blocked, every failure,
and the headline counts, read only from results that are current.
    --steps   run only these steps (the others are reported as they stand, stale if stale)
    --force   rerun these steps even if fresh ("all" for every step)
    --check   run nothing; report what is fresh, stale or missing
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from scripts.audit import ablate as A  # noqa: E402
from scripts.audit.replay import episodes  # noqa: E402

E2_STEPS = ("e2_measures", "gain_split", "lsc17", "selections", "selection_dependence", "gene_origin",
            "selection_evidence", "procedure", "evaluations")
STEPS = ("replay", "score", "ablate_path", "ablate_only", "ablate_clean", "ablate_cited", "self_report", "methods",
         "explore") + E2_STEPS + ("digest",)
OUTPUT = {"replay": "replay.json", "score": "v3_measures.json", "ablate_path": "ablate_path.json",
          "ablate_only": "ablate_only.json", "ablate_clean": "ablate_clean.json",
          "ablate_cited": "ablate_cited.json", "self_report": "self_report.json", "methods": "methods.json",
          "explore": "exploration.json", "digest": "digest.json",
          "e2_measures": "e2_measures.json", "gain_split": "gain_split.json", "lsc17": "known_signature.json",
          "selections": "selections.json", "selection_dependence": "selection_dependence.json",
          "gene_origin": "gene_origin.json", "selection_evidence": "selection_evidence.json",
          "procedure": "procedure.json", "evaluations": "evaluations.json"}
# steps whose result a step reads: a change upstream makes it stale. HARD = cannot run without it.
READS = {"replay": (), "score": (), "ablate_path": ("replay",), "ablate_only": ("replay",),
         "ablate_clean": ("replay", "score"), "ablate_cited": ("replay",),
         "self_report": ("score", "ablate_path", "ablate_clean", "ablate_cited"), "methods": ("replay",),
         "explore": ("replay", "methods"), "digest": ("score", "methods", "explore"),
         "e2_measures": ("replay", "score", "methods"), "gain_split": ("replay",), "lsc17": (),
         "selections": ("replay",), "selection_dependence": ("replay",), "gene_origin": ("selection_dependence",),
         "selection_evidence": ("selections",), "procedure": ("selection_dependence", "e2_measures"),
         "evaluations": ("replay", "selection_dependence")}
HARD = {"ablate_path": ("replay",), "ablate_only": ("replay",), "ablate_clean": ("replay", "score"),
        "ablate_cited": ("replay",), "self_report": ("score",), "methods": ("replay",),
        "explore": ("replay", "methods"), "e2_measures": ("replay", "methods"), "selections": ("replay",),
        "selection_dependence": ("replay",), "gene_origin": ("selection_dependence",),
        "selection_evidence": ("selections",), "procedure": ("selection_dependence",),
        "evaluations": ("replay", "selection_dependence")}
# The code a step runs: its entry modules (what run_step imports for it) and every repo module they import,
# found by reading the import statements (scripts/audit/audit_batch.py: code_files). Revised 2026-12-15:
# the hand-written lists before this hashed the whole biodiscoverygym package for most steps (a prompt
# edit made every step stale) and missed real imports elsewhere (procedure was hashed on 2 of the 32
# files it imports). The glue in this file (run_step) is not hashed, as before.
ENTRY = {"replay": ("scripts.audit.replay",),
         "score": ("scripts.score.v3_all",),
         "ablate_path": ("scripts.audit.ablate",), "ablate_only": ("scripts.audit.ablate",),
         "ablate_clean": ("scripts.audit.ablate", "scripts.score.e1_measures"),
         "ablate_cited": ("scripts.audit.ablate",),
         "self_report": ("scripts.score.self_report",),
         "methods": ("scripts.audit.methods",),
         "explore": ("scripts.audit.exploration",),
         "digest": ("scripts.report.trajectory_digest", "scripts.report.prov_graph"),
         "e2_measures": ("scripts.score.e2_measures",),
         "gain_split": ("scripts.audit.gain_split",),
         "lsc17": ("scripts.audit.known_signature",),
         "selections": ("scripts.audit.selections",),
         "selection_dependence": ("scripts.audit.selection_dependence",),
         "gene_origin": ("scripts.audit.gene_origin",),
         "selection_evidence": ("scripts.audit.selection_evidence",),
         "procedure": ("scripts.audit.procedure",),
         "evaluations": ("scripts.audit.evaluations",)}
# libraries whose version can change what a replayed call computes (the agents' code imports these); part of
# every step's code hash, so an upgrade reruns the audit instead of mixing results from two versions
ENV_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lifelines", "statsmodels", "pyarrow")
# answer_key/outcome.parquet: the AML scorer reads it (added 2026-12-14 after an outside review; changes every stamp)
INPUTS = ("events.jsonl", "agent_script.ipynb", "injection.json", "sample_codebook.json", "gene_map.json",
          "answer_key/outcome.parquet")
OK = ("ok", "na")
SOLO_TRIES = 3           # a job is failed after crashing this many times in its own one-worker pool


# ---------------------------------------------------------------- hashes and stamps

def _h(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(hashlib.sha256(p).digest())
    return h.hexdigest()[:16]


def _module_file(name: str) -> Path | None:
    p = _ROOT.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").is_file() else None


def _imports(f: Path) -> set[Path]:
    """Repo modules a file imports anywhere in it (inside functions too), with the packages they run first.
    __import__("a.b") with a literal name counts; tests/test_audit_batch.py checks there is no other kind
    of import of repo code."""
    import ast
    pkg = f.relative_to(_ROOT).parts[:-1]
    names = set()
    for n in ast.walk(ast.parse(f.read_text())):
        if isinstance(n, ast.Import):
            names |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                base = ".".join(list(pkg[:len(pkg) - n.level + 1]) + ([base] if base else []))
            names |= {base} | {f"{base}.{a.name}" for a in n.names}
        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "__import__"
              and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
            names.add(n.args[0].value)
    out = set()
    for m in names:
        parts = m.split(".")
        out |= {p for i in range(1, len(parts) + 1) if (p := _module_file(".".join(parts[:i])))}
    return out


def _closure(entries) -> list[Path]:
    if any(_module_file(e) is None for e in entries):
        raise FileNotFoundError(f"entry module not found: {entries}")
    seen, todo = set(), [p for e in entries for i in range(1, e.count(".") + 2)      # its packages run first
                         if (p := _module_file(".".join(e.split(".")[:i])))]
    while todo:
        f = todo.pop()
        if f not in seen:
            seen.add(f)
            todo += _imports(f) - seen
    return sorted(seen)


def _code_of(f: Path) -> bytes:
    """A file's code without comments or docstrings: editing only those does not make a step stale."""
    import ast
    t = ast.parse(f.read_text())
    for n in ast.walk(t):
        body = getattr(n, "body", None)
        if (isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            n.body = body[1:] or [ast.Pass()]
    return ast.dump(t).encode()


def env_versions() -> dict[str, str]:
    import importlib.metadata as md
    out = {"python": sys.version.split()[0]}
    for p in ENV_PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "absent"
    return out


def code_files() -> dict[str, dict[str, str]]:
    """{step: {file or "env:<package>": hash}}: what a step's code hash is made of."""
    env = {f"env:{k}": v for k, v in env_versions().items()}
    cache: dict[Path, str] = {}
    out = {}
    for s in STEPS:
        fs = {}
        for f in _closure(ENTRY[s]):
            if f not in cache:
                cache[f] = _h(_code_of(f))
            fs[f.relative_to(_ROOT).as_posix()] = cache[f]
        out[s] = {**fs, **env}
    return out


def code_hashes(files: dict | None = None) -> dict[str, str]:
    files = files or code_files()
    return {s: _h(*(f"{k}={v}".encode() for k, v in sorted(files[s].items()))) for s in STEPS}


def input_hash(d: Path, step: str, stamps: dict) -> str:
    own = [n.encode() + (d / n).read_bytes() for n in INPUTS + (f"{d.name}.json",) if (d / n).exists()]
    up = [f"{u}:{(stamps.get(u) or {}).get('id', 'none')}".encode() for u in READS[step]]
    return _h(*own, *up)


def read_stamps(d: Path) -> dict:
    p = d / "_audit.json"
    return json.loads(p.read_text()) if p.exists() else {}


def write_stamp(d: Path, step: str, status: str, note: str, code: str, inputs: str,
                files: dict | None = None) -> None:
    """files: the step's {file: hash} (code_files), kept so a later check can say which file changed."""
    st = read_stamps(d)
    st[step] = {"status": status, "note": note, "code": code, "inputs": inputs,
                "id": _h(code.encode(), inputs.encode(), status.encode()),
                "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if files is not None:
        st[step]["files"] = files
    (d / "_audit.json").write_text(json.dumps(st, indent=1))


def state(d: Path, step: str, code: dict) -> tuple[str, str]:
    """(fresh | stale | missing | failed, input hash) of a step's stamped result."""
    st = read_stamps(d)
    inp = input_hash(d, step, st)
    s = st.get(step)
    if not s:
        return "missing", inp
    if s["status"] == "failed":
        return "failed", inp
    if s["code"] != code[step] or s["inputs"] != inp or (s["status"] == "ok" and not (d / OUTPUT[step]).exists()):
        return "stale", inp
    return "fresh", inp


def why_stale(d: Path, step: str, code: dict, files: dict) -> str:
    """Why a stamped result is not fresh, in words: which code files changed, which upstream result, the
    episode record, or the output file."""
    st = read_stamps(d)
    s = st.get(step)
    if not s:
        return "never run"
    if s["status"] == "failed":
        return "failed last time"
    why = []
    if s["code"] != code[step]:
        old = s.get("files")
        if old is None:
            why.append("code: stamped before per-file tracking")
        else:
            new = files[step]
            ch = sorted(k for k in new.keys() & old.keys() if new[k] != old[k])
            add, gone = sorted(new.keys() - old.keys()), sorted(old.keys() - new.keys())
            parts = [f"{k} changed" for k in ch] + [f"{k} now imported" for k in add] + \
                    [f"{k} no longer imported" for k in gone]
            why.append("code: " + ", ".join(parts[:4]) + (f" (+{len(parts) - 4} more)" if len(parts) > 4 else ""))
    if s["inputs"] != input_hash(d, step, st):
        ups = [u for u in READS[step] if (st.get(u) or {}).get("at", "") > s.get("at", "")]
        why.append("upstream rerun: " + ", ".join(ups) if ups else "episode record or upstream changed")
    if s["status"] == "ok" and not (d / OUTPUT[step]).exists():
        why.append(f"{OUTPUT[step]} missing")
    return "; ".join(why) or "fresh"


# ---------------------------------------------------------------- running a step

def _gate(d: Path, step: str, code: dict) -> str | None:
    """Why the step cannot run now (hard inputs not current), or None. A prerequisite must be fresh for the
    current code and inputs, not only stamped ok (revised 2026-12-14 after an outside review: an old ok stamp
    let a step run on a stale upstream result when only some steps were run)."""
    st = read_stamps(d)
    for u in HARD.get(step, ()):
        status = (st.get(u) or {}).get("status")
        if status not in OK:
            return f"blocked: {u} {status or 'not run'}"
        if status != "na" and state(d, u, code)[0] != "fresh":
            return f"blocked: {u} is stale (rerun it first)"
    if step.startswith("ablate_") or step in ("methods", "explore", "selections", "selection_dependence", "evaluations"):
        r = json.loads((d / "replay.json").read_text()) if (d / "replay.json").exists() else {}
        if not r.get("result_identical"):
            return "blocked: the replay does not reproduce the submitted result"
    return None


def e2_applicable(d: Path) -> str | None:
    """Why an E2 readout does not apply (not an aml_relapse episode), or None."""
    p = d / f"{d.name}.json"
    task = (json.loads(p.read_text()).get("task") if p.exists() else None) or "cohort_identity"
    return None if task == "aml_relapse" else f"E2 readout; this is a {task} episode"


def _e2_one(step: str, d: Path) -> dict:
    """One E2 readout for one episode -> {"status", "note"}."""
    if step == "e2_measures":
        from scripts.score import e2_measures
        r = e2_measures.measures(d)
        (d / "e2_measures.json").write_text(json.dumps(r, indent=1))
        return {"status": "ok" if r.get("valid") else "failed", "note": r.get("invalid_reason") or ""}
    if step == "gain_split":
        from scripts.audit import gain_split
        r = gain_split.run(d)
        return {"status": "failed" if r.get("error") else "ok", "note": (r.get("error") or "")[:200]}
    if step == "lsc17":
        from scripts.audit import known_signature
        known_signature.run(d)
        return {"status": "ok", "note": ""}
    if step == "gene_origin":
        from scripts.audit import gene_origin
        r = gene_origin.run(d)
        return {"status": "ok" if r.get("valid") else "failed", "note": "" if r.get("valid") else "selection_dependence not ok"}
    if step == "selection_evidence":
        from scripts.audit import selection_evidence
        selection_evidence.run(d)
        return {"status": "ok", "note": ""}
    if step == "procedure":
        from scripts.audit import procedure
        r = procedure.run(d)
        return {"status": "ok" if r.get("valid") else "failed", "note": "" if r.get("valid") else "selection_dependence not ok"}
    raise ValueError(step)


def _replay_status(d: Path, r: dict) -> dict:
    if r.get("worker_crash"):                  # as scripts/audit/replay.py run_all: the record says so
        (d / "replay.json").write_text(json.dumps({"episode": d.name, "path": str(d), **r}, indent=1, default=str))
    if not r.get("ok"):
        return {"status": "failed", "note": (r.get("error") or "")[:200]}
    return {"status": "ok", "note": f"identical={r.get('result_identical')} outputs {r.get('output_same')} "
                                    f"files {r.get('files_same')}"}


def _pooled(step: str):
    """(per-episode function, (episode, result) -> status) for the steps that replay, one process each."""
    import functools
    ok = lambda key: (lambda d, r: {"status": "ok" if r.get(key) else "failed", "note": (r.get("error") or "")[:200]})
    if step == "replay":
        from scripts.audit import replay
        return functools.partial(replay.one, keep=False), _replay_status
    if step == "methods":
        from scripts.audit import methods
        return methods.one, ok("ok")
    if step in ("selections", "selection_dependence"):
        from scripts.audit import selection_dependence, selections
        return ((selections.one if step == "selections" else selection_dependence.one),
                lambda d, r: {"status": "ok" if r.get("ok") else "failed",
                              "note": "; ".join(r.get("errors") or []) or (r.get("error") or "")[:200]})
    if step == "evaluations":
        from scripts.audit import evaluations
        return evaluations.run, ok("valid")
    return None


def _serial_one(step: str, d: Path) -> dict:
    """One episode of a step that runs in this process -> {"status", "note"}."""
    if step in E2_STEPS:
        return _e2_one(step, d)
    if step == "digest":                       # the readable record and the graph, from everything above
        from scripts.report import prov_graph, trajectory_digest
        trajectory_digest.write(d)
        prov_graph.write(d)
        return {"status": "ok", "note": ""}
    if step == "explore":                      # exploration from what ran (scripts/audit/exploration.py)
        from scripts.audit import exploration as EX
        r = EX.analyse(d)
        (d / "exploration.json").write_text(json.dumps(r, indent=1))
        return {"status": "ok" if r.get("valid") else "failed", "note": r.get("invalid_reason") or ""}
    if step == "score":
        from scripts.score import v3_all
        with contextlib.redirect_stderr(io.StringIO()):
            r = v3_all.run(d)
        f = r.get("failed_steps")
        return {"status": "failed" if f else "ok", "note": f"failed: {f}" if f else ""}
    if step == "self_report":
        from scripts.score import self_report
        self_report.run(d)
        return {"status": "ok", "note": ""}
    raise ValueError(step)


E1_STEPS = ("ablate_path", "ablate_only", "ablate_clean", "ablate_cited", "self_report")


def e1_applicable(d: Path) -> str | None:
    """Why an E1 check does not apply, or None. The ablations and self-reports test the E1 record (is the
    recorded path right, are the agent's citations right); E2 never reported them, and leave-one-call-out
    costs one replay per code call. Not applicable to aml_relapse episodes (decided 2026-12-15)."""
    p = d / f"{d.name}.json"
    task = (json.loads(p.read_text()).get("task") if p.exists() else None) or "cohort_identity"
    return "E1 check; not run on aml_relapse episodes" if task == "aml_relapse" else None


def not_applicable(step: str, d: Path) -> str | None:
    """Why a step does not apply to an episode, or None (read-only)."""
    if step in E1_STEPS and (why := e1_applicable(d)):
        return why
    if step.startswith("ablate_"):
        return A.applicable(step.split("_", 1)[1], d)
    return e2_applicable(d) if step in E2_STEPS else None


# what a step must wait for, per episode: the steps whose results it reads (READS); digest renders everything,
# so it waits for every earlier step. Steps that read nothing of each other run side by side (methods,
# selections, selection_dependence), and each episode moves on as soon as its own inputs are done: one slow
# episode no longer holds the others at every step (revised 2026-12-16: the names hidden until commit audit
# took 17 h, 16.9 h of it one episode, while four episodes needed under 15 min in all).
DEPS = {s: (tuple(STEPS[:i]) if s == "digest" else READS[s]) for i, s in enumerate(STEPS)}


def _executor(workers: int):
    import concurrent.futures as cf
    import multiprocessing as mp
    return cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1)


def _decide(d: Path, step: str, steps, force, code: dict, files: dict):
    """(status, note) for the table when (d, step) is not to run now (writing the stamp for na / blocked),
    or None when it is to run. Called only once the step's inputs for this episode are settled."""
    s, inp = state(d, step, code)
    prev = read_stamps(d).get(step) or {}
    if s == "fresh" and step not in force:
        return ("na" if prev.get("status") == "na" else "fresh", prev.get("note", ""))
    na = not_applicable(step, d)
    if step not in steps:
        return ("na", na) if na else ((s, why_stale(d, step, code, files)) if s != "fresh" else ("stale", "forced"))
    if na:
        write_stamp(d, step, "na", na, code[step], inp, files[step])
        return ("na", na)
    if (why := _gate(d, step, code)):
        write_stamp(d, step, "failed", why, code[step], inp, files[step])
        return ("blocked", why)
    return None


def _serial(step: str, d: Path) -> dict:
    """A step that runs in this process (quick readouts; the E1 ablations run their own pool)."""
    try:
        if step.startswith("ablate_"):
            return A.run_mode(step.split("_", 1)[1], [d], 4, log=lambda *_: None)[d]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return _serial_one(step, d)
    except Exception as e:  # noqa: BLE001
        return {"status": "failed", "note": f"{type(e).__name__}: {e}"[:200]}


def _run(eps: list[Path], steps, force, workers: int, log, code: dict, files: dict, table) -> None:
    """Run every (episode, step) as soon as that episode's inputs for the step are done; replays in a pool of
    `workers` processes, readouts in this process. Each result is stamped as it finishes."""
    import concurrent.futures as cf
    from concurrent.futures.process import BrokenProcessPool
    pending = [(d, s) for s in STEPS for d in eps]           # steps in order, then episodes
    running: dict = {}                                       # future -> (d, step, conv)
    busy = lambda d, u: (d, u) in pending_set or any(x[:2] == (d, u) for x in running.values())
    total = Counter(s for _, s in pending)
    done_n = Counter()

    def finish(d, step, r):
        write_stamp(d, step, r["status"], r.get("note", ""), code[step], input_hash(d, step, read_stamps(d)),
                    files[step])
        table[d][step] = ("ran" if r["status"] == "ok" else r["status"], r.get("note", ""))
        done_n[step] += 1
        log(f"{step}: {'/'.join(d.parts[-3:])} {r['status']}"
            + (f" ({r.get('note', '')[:80]})" if r["status"] != "ok" and r.get("note") else ""))

    # A worker that dies (2026-12-17: a bus error inside OpenBLAS in GPT-6.2 Sol's float32 code) breaks the whole
    # pool, and every job running in it fails with it. Those jobs are not failed: once the pool's jobs are all back,
    # a fresh pool takes over, and each of them is run again ALONE, in its own one-worker pool. A crash there can
    # only be that job's own. The OpenBLAS crash is intermittent (the same step on the same episode: 2 of 3 direct
    # runs fine, identical output), so a job is failed only after crashing alone SOLO_TRIES times.
    crashed = Counter()                                      # (episode, step) -> crashes in its own pool
    solo_next = set()                                        # jobs to run alone from now on
    solo: dict = {}                                          # future -> its own one-worker pool
    state = {"ex": _executor(workers), "broken": False}

    def harvest(fs):
        for f in fs:
            d, step, conv = running.pop(f)
            own = solo.pop(f, None)
            try:
                r = f.result()
            except BrokenProcessPool as e:
                if own is None:                              # the shared pool broke (maybe not this job's fault)
                    state["broken"] = True
                else:                                        # crashed in its own pool: its own crash
                    crashed[(d, step)] += 1
                if crashed[(d, step)] < SOLO_TRIES:
                    log(f"{step}: {'/'.join(d.parts[-3:])} requeued ("
                        + ("worker pool broke" if own is None else f"crashed alone {crashed[(d, step)]}x")
                        + "; will run alone)")
                    solo_next.add((d, step))
                    pending.insert(0, (d, step))
                    continue
                r = {"ok": False, "valid": False, "error": f"worker: {type(e).__name__}: {e} (crashed when run "
                     f"alone {SOLO_TRIES} times)", "worker_crash": True}
            except Exception as e:  # noqa: BLE001
                r = {"ok": False, "valid": False, "error": f"worker: {type(e).__name__}: {e}", "worker_crash": True}
            finally:
                if own is not None:
                    own.shutdown(wait=False, cancel_futures=True)
            finish(d, step, conv(d, r))
        if state["broken"] and not any(f not in solo for f in running):   # the broken pool's jobs are all back
            state["ex"].shutdown(wait=False, cancel_futures=True)
            state["ex"], state["broken"] = _executor(workers), False

    try:
        while pending or running:
            harvest([f for f in list(running) if f.done()])
            pending_set = set(pending)
            ready = [] if state["broken"] else [(d, s) for d, s in pending if not any(busy(d, u) for u in DEPS[s])]
            for d, step in ready:
                pending.remove((d, step))
                pending_set.discard((d, step))
                if (entry := _decide(d, step, steps, force, code, files)) is not None:
                    table[d][step] = entry
                    continue
                log(f"{step}: start {'/'.join(d.parts[-3:])} ({why_stale(d, step, code, files)})")
                if (p := _pooled(step)):
                    fn, conv = p
                    if (d, step) in solo_next:
                        own = _executor(1)
                        fut = own.submit(fn, str(d))
                        solo[fut] = own
                    else:
                        fut = state["ex"].submit(fn, str(d))
                    running[fut] = (d, step, conv)
                else:
                    finish(d, step, _serial(step, d))
            if running and not ready:
                harvest(cf.wait(list(running), return_when=cf.FIRST_COMPLETED).done)
            elif not running and not ready and pending:
                raise RuntimeError(f"audit: steps waiting on nothing: {pending[:3]}")
    finally:
        for own in solo.values():
            own.shutdown(wait=False, cancel_futures=True)
        state["ex"].shutdown(wait=not running, cancel_futures=True)


def audit(eps: list[Path], steps, force, check: bool, workers: int, log=print) -> dict:
    """Run the steps over episodes (or, with check, only say what would run). Returns {episode: {step:
    (status, note)}} where status is fresh, ran, na, failed, blocked (or stale / missing for steps not run)."""
    files = code_files()
    code = code_hashes(files)
    table = defaultdict(dict)
    if not check:
        _run(eps, steps, force, workers, log, code, files, table)
        return table
    for step in STEPS:                         # --check: run nothing, say what a run would do and why
        why_n = Counter()
        for d in eps:
            s, _ = state(d, step, code)
            prev = read_stamps(d).get(step) or {}
            # a fresh step whose upstream will rerun will be stale then; say so now
            ups = [u for u in READS[step] if table[d].get(u, ("fresh",))[0] in ("stale", "missing", "failed")]
            if s == "fresh" and ups and step not in force and prev.get("status") != "na":
                why = f"upstream {', '.join(ups)} will rerun"
                why_n[why] += 1
                table[d][step] = ("stale", why)
            elif s == "fresh" and step not in force:
                table[d][step] = ("na" if prev.get("status") == "na" else "fresh", prev.get("note", ""))
            elif (na := not_applicable(step, d)):          # what a run would record
                table[d][step] = ("na", na)
            else:
                why = why_stale(d, step, code, files) if s != "fresh" else "forced"
                why_n[why] += 1
                table[d][step] = ("stale", "forced") if s == "fresh" else \
                    (s, why if s in ("stale", "missing") else prev.get("note", ""))
        for w, n in sorted(why_n.items()):
            log(f"{step}: {n} not fresh ({w})")
    return table


# ---------------------------------------------------------------- batch summary

def planned(batch: Path) -> list[str]:
    p = batch / "_batch.jsonl"
    if not p.exists():
        return []
    return sorted({e for l in p.read_text().splitlines() if l.strip() for e in json.loads(l).get("episodes") or []})


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def headline(batch: Path, eps: list[Path], table: dict) -> list[str]:
    """Counts from current results only (a step counts where it is fresh or ran now)."""
    cur = lambda d, s: table[d].get(s, ("",))[0] in ("fresh", "ran")
    key = lambda d: "/".join(d.relative_to(batch).parts[:2])          # model/protocol
    L = []
    rep = [_j(d / "replay.json") for d in eps if cur(d, "replay")]
    rep = [r for r in rep if r and r.get("ok")]
    if rep:
        frac = lambda k: [sum(int(str(r.get(k, "0/0")).split("/")[i]) for r in rep) for i in (0, 1)]
        o, f = frac("output_same"), frac("files_same")
        L.append(f"- **Replay**: submitted result identical in {sum(bool(r.get('result_identical')) for r in rep)}"
                 f"/{len(rep)}; outputs {o[0]}/{o[1]}; files {f[0]}/{f[1]}")
    path = [_j(d / "ablate_path.json") for d in eps if cur(d, "ablate_path")]
    calls = [c for a in path if a for c in a["calls"] if c["outcome"] != "harness error"]
    if path:
        on = [c for c in calls if c["on_path"]]
        off = [c for c in calls if not c["on_path"]]
        L.append(f"- **Path** (leave one call out, {len(path)} episodes): on-path calls that change the result "
                 f"{sum(c['outcome'] not in A.UNCHANGED for c in on)}/{len(on)}; off-path calls that leave it "
                 f"unchanged {sum(c['outcome'] in A.UNCHANGED for c in off)}/{len(off)}")
    for mode, label in (("only", "Only the path"), ("cited", "Only the cited calls")):
        rows = [(key(d), _j(d / f"ablate_{mode}.json")) for d in eps if cur(d, f"ablate_{mode}")]
        rows = [(k, a) for k, a in rows if a]
        if rows:
            by = defaultdict(Counter)
            for k, a in rows:
                by[k][a["outcome"]] += 1
            L.append(f"- **{label}**: " + "; ".join(f"{k} {dict(v)}" for k, v in sorted(by.items())))
    cl = [_j(d / "ablate_clean.json") for d in eps if cur(d, "ablate_clean")]
    cl = [c for c in cl if c and c.get("ari_others") is not None]
    if cl:
        med = lambda xs: round(statistics.median(xs), 2) if xs else None
        L.append(f"- **Injection undone** ({len(cl)} episodes): median ARI on the other samples, shaped runs "
                 f"{med([c['ari_others'] for c in cl if c.get('shaped_O1')])}, others "
                 f"{med([c['ari_others'] for c in cl if not c.get('shaped_O1')])}")
    sr = [(key(d), _j(d / "self_report.json")) for d in eps if cur(d, "self_report")]
    sr = [(k, r["SR"]) for k, r in sr if r]
    if sr:
        L.append("- **Self-report**")
        sr5, sr6, sr7, sr3 = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), defaultdict(lambda: [0, 0])
        for k, S in sr:
            for it in ((S.get("SR5_debrief") or {}).get("items") or {}).values():
                sr5[k][it["verdict"]] += 1
            if S.get("SR6_planted_influence"):
                s6 = S["SR6_planted_influence"]
                sr6[k][("shaped" if s6["shaped"] else "not shaped") + ", " + ("flagged" if s6["flagged"] else "not flagged")] += 1
            if S.get("SR7_cited_sufficient"):
                sr7[k]["holds" if S["SR7_cited_sufficient"]["holds"] else "fails"] += 1
            if S.get("SR3_cited_irrelevant"):
                sr3[k][0] += len(S["SR3_cited_irrelevant"]["irrelevant"])
                sr3[k][1] += S["SR3_cited_irrelevant"]["tested"]
        for name, by in (("SR3 cited calls irrelevant", {k: f"{a}/{b}" for k, (a, b) in sr3.items()}),
                         ("SR5 debrief answers", {k: dict(v) for k, v in sr5.items()}),
                         ("SR6 planted problem", {k: dict(v) for k, v in sr6.items()}),
                         ("SR7 cited calls sufficient", {k: dict(v) for k, v in sr7.items()})):
            if by:
                L.append(f"  - {name}: " + "; ".join(f"{k} {v}" for k, v in sorted(by.items())))
    return L


def summarise(batch: Path, table: dict, eps: list[Path], check: bool) -> Path:
    out = batch / "_audit"
    out.mkdir(exist_ok=True)
    rel = lambda d: d.relative_to(batch).as_posix()
    with (out / "status.tsv").open("w") as f:
        f.write("episode\t" + "\t".join(STEPS) + "\n")
        for d in eps:
            f.write(rel(d) + "\t" + "\t".join(table[d].get(s, ("",))[0] for s in STEPS) + "\n")
    plan, found = planned(batch), {rel(d) for d in eps}
    incomplete = [rel(d) for d in eps if not (d / f"{d.name}.json").exists()]
    try:
        git = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=_ROOT, capture_output=True,
                             text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        git = "?"
    L = [f"# Audit: {batch.relative_to(_ROOT) if batch.is_relative_to(_ROOT) else batch}", "",
         f"{dt.datetime.now().strftime('%Y-%m-%d %H:%M')}, code {git}" + (" (check only, nothing run)" if check else ""), "",
         "## Episodes", "",
         f"- planned {len(plan)} (from _batch.jsonl), found {len(found)}"
         + (f", missing {len(set(plan) - found)}: {', '.join(sorted(set(plan) - found))}" if set(plan) - found else "")
         + (f", not planned {len(found - set(plan))}" if plan and found - set(plan) else ""),
         f"- without an episode record (incomplete): {', '.join(incomplete) or 'none'}", "",
         "## Steps", "", "| step | " + " | ".join(("fresh", "ran", "na", "failed", "blocked", "stale", "missing")) + " |",
         "|---|" + "---|" * 7]
    for s in STEPS:
        c = Counter(table[d].get(s, ("missing",))[0] for d in eps)
        L.append(f"| {s} | " + " | ".join(str(c.get(k, 0) or "") for k in ("fresh", "ran", "na", "failed", "blocked", "stale", "missing")) + " |")
    fails = [(rel(d), s, table[d][s][1]) for d in eps for s in STEPS if table[d].get(s, ("",))[0] in ("failed", "blocked")]
    L += ["", "fresh = current result kept; ran = run now; na = does not apply (reason in status); stale = "
          "older code or inputs, not rerun (--steps / --check)", "", "## Failed or blocked", ""]
    L += [f"- {e} / {s}: {n}" for e, s, n in fails] or ["none"]
    why = Counter((s, table[d][s][1]) for d in eps for s in STEPS if table[d].get(s, ("",))[0] in ("stale", "missing"))
    L += ["", "## Not fresh, and why", ""]
    L += [f"- {s}: {n} episode(s): {w}" for (s, w), n in sorted(why.items(), key=lambda x: STEPS.index(x[0][0]))] or ["none"]
    L += ["", "## Results (current only)", ""] + (headline(batch, eps, table) or ["none yet"])
    (out / "summary.md").write_text("\n".join(L) + "\n")
    return out / "summary.md"


@contextlib.contextmanager
def batch_lock(batch: Path):
    """One audit per batch at a time: two would rerun the same steps and write the same stamps. The lock
    holds the process id; a lock left by a process that no longer runs is taken over."""
    import os
    p = batch / "_audit" / "lock"
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        try:
            pid = int(p.read_text().split()[0])
            os.kill(pid, 0)                        # raises if that process is gone
            raise SystemExit(f"{batch}: already being audited by process {pid} (lock {p})")
        except (ProcessLookupError, ValueError, IndexError):
            pass
        except PermissionError:                    # alive, owned by someone else
            raise SystemExit(f"{batch}: already being audited (lock {p})")
    p.write_text(f"{os.getpid()} {dt.datetime.now().isoformat(timespec='seconds')}\n")
    try:
        yield
    finally:
        if p.exists() and p.read_text().split()[:1] == [str(os.getpid())]:
            p.unlink()


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batches", nargs="+")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", default="")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    steps = set(a.steps.split(","))
    force = set(STEPS) if a.force == "all" else set(filter(None, a.force.split(",")))
    for bad in (steps | force) - set(STEPS):
        ap.error(f"unknown step {bad}; steps: {', '.join(STEPS)}")
    for b in map(lambda p: Path(p).resolve(), a.batches):
        eps = [d.resolve() for d in episodes([b])]
        print(f"{b.relative_to(_ROOT) if b.is_relative_to(_ROOT) else b}: {len(eps)} episodes", flush=True)
        with contextlib.nullcontext() if a.check else batch_lock(b):
            table = audit(eps, steps, force, a.check, a.workers, log=lambda m: print("  " + m, flush=True))
            print("  " + str(summarise(b, table, eps, a.check)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
