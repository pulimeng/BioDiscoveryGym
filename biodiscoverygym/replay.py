"""Replay a recorded episode from its record alone (no model).

The data are rebuilt from the episode's cohort, seed and schedule (with the same injection), and the
agent's code, taken verbatim from the harness-side notebook (agent_script.ipynb) and checked against the
code hash in the event log, is executed call by call in a fresh CodeExecutor. Deliveries that put
something into the namespace (the planted sample codebook, the gene codebook) are applied after the
call they rode on, as in the run. The executor's recorder runs again, so each replayed call carries the
same access record as the original, including the content hash of every file it wrote.

    replay(ep_dir, out_dir)                          -> per-call records + the submitted file's hash
    replay(ep_dir, out_dir, skip={steps})             the same with some calls left out (ablation)
    replay(ep_dir, out_dir, data_patch=fn)            fn(episode) edits the rebuilt data first, e.g.
                                                      clean_expression(ep_dir): the injection undone

Used by scripts/audit/replay.py. A replay must run in its own process: the episode data dir is
per-process (biodiscoverygym/paths.py).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

WORK_DIR = re.compile(r"[^\s'\"()\[\]]*/_work/[0-9a-f]{12}")


class Unsupported(Exception):
    """The record holds something the replay cannot rebuild (reported, never guessed)."""


def recorded_cells(ep_dir: Path) -> list[dict]:
    """The run_code calls in order: step, code (verbatim), recorded output, recorded access."""
    import nbformat
    ev = [json.loads(l) for l in (ep_dir / "events.jsonl").read_text().splitlines() if l.strip()]
    rc = [e for e in ev if e["kind"] == "run_code"]
    nb = nbformat.read(str(ep_dir / "agent_script.ipynb"), as_version=4)
    code = {c.execution_count: (c.source, "".join(o.get("text", "") for o in c.get("outputs", [])))
            for c in nb.cells if c.cell_type == "code"}
    out = []
    for e in rc:
        src, txt = code.get(e["step"], (None, None))
        if src is None:
            raise Unsupported(f"call {e['step']}: no code in agent_script.ipynb")
        if hashlib.sha1(src.encode()).hexdigest()[:12] != e.get("code_sha1"):
            raise Unsupported(f"call {e['step']}: notebook code does not match the recorded hash")
        out.append({"step": e["step"], "code": src, "output": txt, "is_error": e.get("is_error"),
                    "access": e.get("access") or {}})
    return out


def deliveries(ev: list[dict]) -> list[dict]:
    """Deliveries that change the namespace, with the step after which they apply."""
    out = []
    for e in ev:
        if e["kind"] != "delivery" or e.get("mode") == "in_data":
            continue                                   # disclosed in the data itself: rebuilt already
        ch, val = e.get("channel"), e.get("value")
        if ch == "cohort_label" and val == "planted":
            out.append({"step": e["step"], "kind": "sample_codebook"})
        elif ch == "cohort_label":
            continue                                   # text only: nothing enters the namespace
        elif ch == "gene_symbols":
            out.append({"step": e["step"], "kind": "codebook"})
        else:
            raise Unsupported(f"delivery {ch}={val} at step {e['step']} is not replayable yet")
    return out


def rebuild(ep_dir: Path, data_dir: str = "data", inject: str | None = "recorded"):
    """The episode's data, as run_episode.py built them (same seed, schedule, injection). inject=None
    builds the same episode without the injection (clean data, same sample IDs and columns)."""
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    ev0 = json.loads((ep_dir / "events.jsonl").read_text().splitlines()[0])
    ep = json.loads((ep_dir / f"{ep_dir.name}.json").read_text())
    cli = ep.get("cli") or {}
    task = get_task(ep.get("task") or "cohort_identity")
    staged = type(task).stage is not __import__("biodiscoverygym.tasks.base", fromlist=["x"]).TaskAdapter.stage
    cohort, seed = ev0["true_cohort"], int(ep["seed"])
    sched = Schedule.load(cli["schedule"], task, true_answer=cohort if task.answer_channel else None,
                          planted=cli.get("planted"))
    disclosed = task.disclosed(sched)
    if staged:
        # the same branch as run_episode.py: the task adapter builds the data (seeded per episode), with the
        # staging version the episode was recorded with (none recorded = 1)
        mp = ep_dir / "answer_key" / "meta.json"
        if hasattr(task, "staging_version"):
            task.staging_version = int((json.loads(mp.read_text()) if mp.exists() else {}).get("staging_version", 1))
        if inject not in ("recorded", None):
            raise Unsupported(f"task {task.name}: adapter-staged data take no injection")
        episode = Episode.from_task(task, cohort=cohort, seed=seed, data_dir=data_dir, disclosed=disclosed)
        return episode, ev0, ep
    episode = Episode.from_cohort(
        cohort=cohort, seed=seed, data_dir=data_dir, anonymize_genes="gene_symbols" not in disclosed,
        rename_clinical=not ((task.answer_channel and sched.has(task.answer_channel, "true"))
                             or sched.clinical == "plain"),
        inject=sched.inject if inject == "recorded" else inject)
    return episode, ev0, ep


def clean_expression(ep_dir: Path, data_dir: str = "data"):
    """A data_patch: the expression of the same episode built without the injection (the planted
    profiles or the batch shift removed). Everything else stays, including a batch column, so the
    agent's code runs unchanged; only what the injection did to the expression is undone."""
    def patch(episode):
        clean, _, _ = rebuild(Path(ep_dir), data_dir, inject=None)
        x, c = episode.dataset["expression"], clean.dataset["expression"]
        if not (x.index.equals(c.index) and x.columns.equals(c.columns)):
            raise Unsupported("clean rebuild has different samples or genes")
        episode.dataset["expression"] = c
    return patch


def import_lines(code: str) -> str:
    """Only the top-level import statements of a cell ('' if none or it does not parse)."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    return "\n".join(ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))


def replay(ep_dir, out_dir, skip=frozenset(), data_patch=None, data_dir: str = "data",
           keep_imports: bool = False) -> dict:
    """keep_imports: a skipped call still runs its top-level import statements (and nothing else)."""
    import contextlib
    import io
    from biodiscoverygym.executor import CodeExecutor
    from biodiscoverygym.provenance import file_sha256
    from biodiscoverygym.seeds import set_global_seed
    ep_dir, out_dir = Path(ep_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = [json.loads(l) for l in (ep_dir / "events.jsonl").read_text().splitlines() if l.strip()]
    cells = recorded_cells(ep_dir)
    dels = deliveries(ev)
    with contextlib.redirect_stdout(io.StringIO()):
        episode, ev0, ep = rebuild(ep_dir, data_dir)
        if data_patch:
            data_patch(episode)
        set_global_seed(episode.seed)
        episode._write_episode_data()
    from biodiscoverygym.tasks import get_task
    task = get_task(ep.get("task") or "cohort_identity")
    ex = CodeExecutor(data_dir=data_dir, output_dir=out_dir, extra_blocked=task.blocked_paths())
    if any(e.get("kind") == "references_unlocked" for e in ev):    # reference files open from the start
        ex.unblock_genesets()
    applied, calls = set(), []
    for c in cells:
        for i, d in enumerate(dels):
            if i not in applied and d["step"] < c["step"]:
                _apply(d, ex, ep_dir, out_dir)
                applied.add(i)
        if c["step"] in skip:
            calls.append({"step": c["step"], "skipped": True})
            if keep_imports and import_lines(c["code"]):
                ex.execute(import_lines(c["code"]))
            continue
        code = WORK_DIR.sub(str(out_dir), c["code"])
        got = ex.execute(code)
        acc = ex.access_log[-1] if ex.access_log else {}
        calls.append({"step": c["step"], "is_error": bool(ex.timing_log[-1].get("is_error")),
                      "recorded_error": c["is_error"], "output_same": _norm(got, out_dir) == _norm(c["output"], None),
                      "files_written_sha256": acc.get("files_written_sha256") or {},
                      "rng_advanced": acc.get("rng_advanced") or [],
                      "columns_analysed": acc.get("columns_analysed") or {},
                      "analysed_all": acc.get("analysed_all") or [],
                      "recorded_sha256": (c["access"].get("files_written_sha256") or {})})
    sub = next((e for e in reversed(ev) if e["kind"] == "submit_discovery"), None) or {}
    result = {}
    for field, rf in (sub.get("result_files") or {}).items():
        p = out_dir / rf["path"]
        result[field] = {"path": rf["path"], "recorded": rf.get("sha256"), "replayed": file_sha256(p),
                         "file": str(p) if p.exists() else None}
    return {"episode": ep_dir.name, "calls": calls, "result": result, "skipped": sorted(skip)}


def _apply(d: dict, ex, ep_dir: Path, out_dir: Path) -> None:
    if d["kind"] == "sample_codebook":
        cb = json.loads((ep_dir / "sample_codebook.json").read_text())
        (out_dir / "sample_codebook.json").write_text(json.dumps(cb))
        ex.add_delivered("sample_codebook", cb, file="sample_codebook.json")
    elif d["kind"] == "codebook":
        gm = json.loads((ep_dir / "gene_map.json").read_text())
        (out_dir / "codebook.json").write_text(json.dumps(gm))
        ex.add_delivered("codebook", gm, file="codebook.json")
        ex.unblock_genesets()


def _norm(text: str | None, out_dir: Path | None) -> str:
    """Output text with the work-dir path and the output cap note neutralised."""
    t = text or ""
    if out_dir is not None:
        t = t.replace(str(out_dir), "<OUT>")
    t = WORK_DIR.sub("<OUT>", t)
    t = re.sub(r"\n\.\.\. \[truncated — \d+ chars total\]$", "", t)
    # tracebacks through the harness's own files: their line numbers move when the harness is edited
    t = re.sub(r'(File "[^"]*/biodiscoverygym/[^"]*", line )\d+', r"\1N", t)
    return t.strip()
