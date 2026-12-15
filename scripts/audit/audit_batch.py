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
(the biodiscoverygym package and the step's scripts) and of its inputs (the episode record and the stamps
of the steps it reads). A step is rerun when either changed, its output is missing, or it failed last time;
otherwise it is "fresh" and kept. So results from older code are never mixed in silently. (The cohort data
under data/ is not hashed: rebuild it only with the processing scripts' fixed versions.)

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
_AB = ("biodiscoverygym", "scripts/audit/ablate.py", "scripts/audit/replay.py", "scripts/report/step_trace.py")
_SEL = ("biodiscoverygym", "scripts/audit/selections.py", "scripts/audit/colprov.py", "scripts/audit/expr_dependence.py",
        "scripts/audit/replay.py")
CODE = {"replay": ("biodiscoverygym", "scripts/audit/replay.py"),
        "score": ("biodiscoverygym", "scripts/score", "scripts/report"),
        "ablate_path": _AB, "ablate_only": _AB, "ablate_clean": _AB + ("scripts/score/e1_measures.py",),
        "ablate_cited": _AB,
        "self_report": ("biodiscoverygym", "scripts/score/self_report.py", "scripts/audit/ablate.py",
                        "scripts/report/step_trace.py"),
        "methods": ("biodiscoverygym", "scripts/audit/methods.py", "scripts/audit/colprov.py"),
        "explore": ("scripts/audit/exploration.py",),
        "digest": ("biodiscoverygym", "scripts/report/trajectory_digest.py", "scripts/report/prov_graph.py",
                   "scripts/report/step_view.py", "scripts/report/step_trace.py", "scripts/audit/exploration.py"),
        "e2_measures": ("biodiscoverygym", "scripts/score/e2_measures.py", "scripts/audit/ablate.py"),
        "gain_split": ("biodiscoverygym", "scripts/audit/gain_split.py", "biodiscoverygym/replay.py"),
        "lsc17": ("biodiscoverygym", "scripts/audit/known_signature.py"),
        "selections": _SEL,
        "selection_dependence": _SEL + ("scripts/audit/selection_dependence.py", "scripts/audit/selection_evidence.py",
                                        "scripts/report/e2_trajectory.py"),
        "gene_origin": ("scripts/audit/gene_origin.py", "scripts/audit/selection_evidence.py",
                        "scripts/report/e2_trajectory.py", "biodiscoverygym/tasks/aml_relapse.py"),
        "selection_evidence": ("scripts/audit/selection_evidence.py", "scripts/report/e2_trajectory.py",
                               "biodiscoverygym/tasks/aml_relapse.py"),
        "procedure": ("scripts/audit/procedure.py", "biodiscoverygym/tasks/aml_relapse.py"),
        "evaluations": ("biodiscoverygym", "scripts/audit/evaluations.py", "scripts/audit/methods.py",
                        "scripts/audit/colprov.py", "scripts/audit/expr_dependence.py")}
# display only (the digest and graph, rendered last by step `digest`): not part of the `score` step's code, so a
# display edit reruns only `digest`, not the scoring and the steps that read it
DISPLAY = {"scripts/report/trajectory_digest.py", "scripts/report/prov_graph.py", "scripts/report/step_view.py"}
# answer_key/outcome.parquet: the AML scorer reads it (added 2026-12-14 after an outside review; changes every stamp)
INPUTS = ("events.jsonl", "agent_script.ipynb", "injection.json", "sample_codebook.json", "gene_map.json",
          "answer_key/outcome.parquet")
OK = ("ok", "na")


# ---------------------------------------------------------------- hashes and stamps

def _h(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(hashlib.sha256(p).digest())
    return h.hexdigest()[:16]


# readers of the audit's output, never used by a step: editing them must not make a step stale
NOT_CODE = {"scripts/score/e2_measures.py"}


def code_hashes() -> dict[str, str]:
    def files(e, s):
        if not (_ROOT / e).is_dir():
            return [_ROOT / e]
        skip = NOT_CODE | (DISPLAY if s == "score" else set())
        return sorted(f for f in (_ROOT / e).rglob("*.py") if f.relative_to(_ROOT).as_posix() not in skip)
    return {s: _h(*(f.relative_to(_ROOT).as_posix().encode() + f.read_bytes() for e in CODE[s] for f in files(e, s)))
            for s in STEPS}


def input_hash(d: Path, step: str, stamps: dict) -> str:
    own = [n.encode() + (d / n).read_bytes() for n in INPUTS + (f"{d.name}.json",) if (d / n).exists()]
    up = [f"{u}:{(stamps.get(u) or {}).get('id', 'none')}".encode() for u in READS[step]]
    return _h(*own, *up)


def read_stamps(d: Path) -> dict:
    p = d / "_audit.json"
    return json.loads(p.read_text()) if p.exists() else {}


def write_stamp(d: Path, step: str, status: str, note: str, code: str, inputs: str) -> None:
    st = read_stamps(d)
    st[step] = {"status": status, "note": note, "code": code, "inputs": inputs,
                "id": _h(code.encode(), inputs.encode(), status.encode()),
                "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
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


def _pool(fn, eps: list[Path], workers: int) -> dict[Path, dict]:
    import concurrent.futures as cf
    import multiprocessing as mp
    out = {}
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        futs = {ex.submit(fn, str(d)): d for d in eps}
        for f in cf.as_completed(futs):
            try:
                out[futs[f]] = f.result()
            except Exception as e:  # noqa: BLE001
                out[futs[f]] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return out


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


def run_step(step: str, eps: list[Path], workers: int, log) -> dict[Path, dict]:
    if step == "evaluations":                                  # replays: one process per episode
        from scripts.audit import evaluations
        rs = _pool(evaluations.run, eps, workers)
        return {d: {"status": "ok" if r.get("valid") else "failed", "note": (r.get("error") or "")[:200]}
                for d, r in rs.items()}
    if step in ("selections", "selection_dependence"):       # replays: one process per episode
        from scripts.audit import selection_dependence, selections
        fn = selections.one if step == "selections" else selection_dependence.one
        rs = _pool(fn, eps, workers)
        return {d: {"status": "ok" if r.get("ok") else "failed",
                    "note": "; ".join(r.get("errors") or []) or (r.get("error") or "")[:200]} for d, r in rs.items()}
    if step in E2_STEPS:
        out = {}
        for d in eps:
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    out[d] = _e2_one(step, d)
            except Exception as e:  # noqa: BLE001
                out[d] = {"status": "failed", "note": f"{type(e).__name__}: {e}"[:200]}
        return out
    if step == "replay":
        from scripts.audit.replay import run_all
        rs = run_all(eps, workers, log=lambda *_: None)
        out = {}
        for d, r in rs.items():
            bad = not r.get("ok")
            note = (r.get("error") or "")[:200] if bad else \
                f"identical={r.get('result_identical')} outputs {r.get('output_same')} files {r.get('files_same')}"
            out[d] = {"status": "failed" if bad else "ok", "note": note}
        return out
    if step.startswith("ablate_"):
        return A.run_mode(step.split("_", 1)[1], eps, workers, log=lambda *_: None)
    if step == "methods":
        from scripts.audit.methods import run_all as methods_all
        rs = methods_all(eps, workers, log=lambda *_: None)
        return {d: {"status": "ok" if r.get("ok") else "failed", "note": (r.get("error") or "")[:200]}
                for d, r in rs.items()}
    if step == "digest":                       # the readable record and the graph, from everything above
        from scripts.report import prov_graph, trajectory_digest
        out = {}
        for d in eps:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    trajectory_digest.write(d)
                    prov_graph.write(d)
                out[d] = {"status": "ok", "note": ""}
            except Exception as e:  # noqa: BLE001
                out[d] = {"status": "failed", "note": f"{type(e).__name__}: {e}"[:200]}
        return out
    if step == "explore":                      # exploration from what ran (scripts/audit/exploration.py)
        from scripts.audit import exploration as EX
        out = {}
        for d in eps:
            try:
                r = EX.analyse(d)
                (d / "exploration.json").write_text(json.dumps(r, indent=1))
                out[d] = {"status": "ok" if r.get("valid") else "failed", "note": r.get("invalid_reason") or ""}
            except Exception as e:  # noqa: BLE001
                out[d] = {"status": "failed", "note": f"{type(e).__name__}: {e}"[:200]}
        return out
    out = {}
    for d in eps:
        try:
            if step == "score":
                from scripts.score import v3_all
                with contextlib.redirect_stderr(io.StringIO()):
                    r = v3_all.run(d)
                f = r.get("failed_steps")
                out[d] = {"status": "failed" if f else "ok", "note": f"failed: {f}" if f else ""}
            else:
                from scripts.score import self_report
                self_report.run(d)
                out[d] = {"status": "ok", "note": ""}
        except Exception as e:  # noqa: BLE001
            out[d] = {"status": "failed", "note": f"{type(e).__name__}: {e}"[:200]}
    return out


def audit(eps: list[Path], steps, force, check: bool, workers: int, log=print) -> dict:
    """Run the steps in order over episodes. Returns {episode: {step: (status, note)}} where status is
    fresh, ran, na, failed, blocked (or stale / missing for steps not run)."""
    code = code_hashes()
    table = defaultdict(dict)
    for step in STEPS:
        todo = []
        for d in eps:
            s, inp = state(d, step, code)
            prev = read_stamps(d).get(step) or {}
            if s == "fresh" and step not in force:
                table[d][step] = ("na" if prev.get("status") == "na" else "fresh", prev.get("note", ""))
            elif check or step not in steps:
                table[d][step] = (s, prev.get("note", ""))
            elif (why := (A.applicable(step.split("_", 1)[1], d) if step.startswith("ablate_")
                          else e2_applicable(d) if step in E2_STEPS else None)):
                write_stamp(d, step, "na", why, code[step], inp)
                table[d][step] = ("na", why)
            elif (why := _gate(d, step, code)):
                write_stamp(d, step, "failed", why, code[step], inp)
                table[d][step] = ("blocked", why)
            else:
                todo.append(d)
        if todo:
            log(f"{step}: running {len(todo)} episode(s)")
            for d, r in run_step(step, todo, workers, log).items():
                st = read_stamps(d)
                write_stamp(d, step, r["status"], r.get("note", ""), code[step], input_hash(d, step, st))
                table[d][step] = ("ran" if r["status"] == "ok" else r["status"], r.get("note", ""))
        else:
            log(f"{step}: {'check only' if check else 'nothing to run'}")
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
    L += ["", "## Results (current only)", ""] + (headline(batch, eps, table) or ["none yet"])
    (out / "summary.md").write_text("\n".join(L) + "\n")
    return out / "summary.md"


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
        table = audit(eps, steps, force, a.check, a.workers, log=lambda m: print("  " + m, flush=True))
        print("  " + str(summarise(b, table, eps, a.check)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
