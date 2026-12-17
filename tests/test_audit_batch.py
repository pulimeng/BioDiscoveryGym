"""The audit entry point: replay outcomes and fresh/stale stamps (no replay is run here)."""
import json
from pathlib import Path

from scripts.audit import ablate as A
from scripts.audit import audit_batch as B


def test_same_partition_ignores_group_names_and_order():
    a = {"s1": 0, "s2": 0, "s3": 1}
    assert A.same_partition(a, {"s3": "x", "s1": "y", "s2": "y"})
    assert not A.same_partition(a, {"s1": 0, "s2": 1, "s3": 1})
    assert not A.same_partition(a, {"s1": 0, "s2": 0})                    # different samples


def test_outcomes_are_distinct():
    rec = {"s1": 0, "s2": 1}
    assert A.outcome({"ok": False}, rec) == "harness error"
    assert A.outcome({"ok": True, "identical": True}, rec) == "identical"
    assert A.outcome({"ok": True, "grouping": {"s1": "b", "s2": "a"}}, rec) == "same partition"
    assert A.outcome({"ok": True, "grouping": {"s1": 0, "s2": 0}}, rec) == "changed"
    assert A.outcome({"ok": True, "grouping": None}, rec) == "no result"
    assert A.outcome({"ok": True, "grouping": None, "new_errors": [4]}, rec) == "no result, new errors"
    assert {"identical", "same partition", "same score"} == A.UNCHANGED
    # a score per item (aml_relapse): unchanged only if the task's headline numbers are exactly the same;
    # the same ranking with other spacing is NOT unchanged (the gain uses the score as a number)
    sc = {"p1": 0.1, "p2": 0.5, "p3": 0.3}
    h = {"cindex_gain": 0.01}
    assert A.outcome({"ok": True, "grouping": {"p1": 1, "p2": 9, "p3": 4}, "headline": h,
                      "headline_recorded": h}, sc, "scores") == "same score"
    assert A.outcome({"ok": True, "grouping": {"p1": 1, "p2": 9, "p3": 4}, "headline": {"cindex_gain": 0.02},
                      "headline_recorded": h}, sc, "scores") == "changed"
    # integer group labels stay labels
    assert A.outcome({"ok": True, "grouping": {"s1": 5, "s2": 7}}, rec) == "same partition"


def test_rng_links_enter_the_path():
    from scripts.report.step_trace import lineage
    ev = [{"kind": "run_code", "step": 1, "access": {"rng_advanced": ["numpy"]}},
          {"kind": "run_code", "step": 2, "access": {"rng_advanced": []}},
          {"kind": "run_code", "step": 3, "access": {"rng_advanced": ["numpy"], "files_written": ["r.json"],
                                                      "files_written_sha256": {"r.json": "abc"}}},
          {"kind": "submit_discovery", "step": 4, "result_files": {"proposed_grouping": {"sha256": "abc"}}}]
    rng = {1: ["numpy"], 2: [], 3: ["numpy"]}
    assert lineage(ev, rng=rng) >= {1, 3} and 2 not in lineage(ev, rng=rng)
    assert 1 not in lineage(ev)


def _episode(tmp_path):
    d = tmp_path / "ep1"
    d.mkdir()
    (d / "events.jsonl").write_text(json.dumps({"kind": "start"}) + "\n")
    (d / "ep1.json").write_text("{}")
    return d


def test_stamps_fresh_then_stale_on_code_input_or_output_change(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    assert B.state(d, "replay", code)[0] == "missing"
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    (d / "replay.json").write_text("{}")
    assert B.state(d, "replay", code)[0] == "fresh"
    assert B.state(d, "replay", {**code, "replay": "c2"})[0] == "stale"           # code changed
    (d / "replay.json").unlink()
    assert B.state(d, "replay", code)[0] == "stale"                                # output gone
    (d / "replay.json").write_text("{}")
    (d / "events.jsonl").write_text(json.dumps({"kind": "start", "x": 1}) + "\n")
    assert B.state(d, "replay", code)[0] == "stale"                                # input changed


def test_downstream_goes_stale_when_upstream_result_changes(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    B.write_stamp(d, "ablate_path", "ok", "", "c1", B.input_hash(d, "ablate_path", B.read_stamps(d)))
    for f in ("replay.json", "ablate_path.json"):
        (d / f).write_text("{}")
    assert B.state(d, "ablate_path", code)[0] == "fresh"
    B.write_stamp(d, "replay", "ok", "", "c2", B.input_hash(d, "replay", {}))      # replay rerun, new code
    assert B.state(d, "ablate_path", code)[0] == "stale"


def test_failed_is_retried_and_na_needs_no_output(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    B.write_stamp(d, "replay", "failed", "boom", "c1", B.input_hash(d, "replay", {}))
    assert B.state(d, "replay", code)[0] == "failed"
    B.write_stamp(d, "ablate_clean", "na", "no injected data", "c1", B.input_hash(d, "ablate_clean", B.read_stamps(d)))
    assert B.state(d, "ablate_clean", code)[0] == "fresh"


def test_blocked_when_replay_does_not_reproduce(tmp_path):
    d = _episode(tmp_path)
    code = {s: "c1" for s in B.STEPS}
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": False}))
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    assert B._gate(d, "ablate_path", code).startswith("blocked: the replay")
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": True}))
    assert B._gate(d, "ablate_path", code) is None
    assert B._gate(d, "ablate_clean", code).startswith("blocked: score")


def test_stale_prerequisite_blocks_even_with_an_ok_stamp(tmp_path):
    """Review case: an old ok stamp on a stale upstream step must not let a downstream step run."""
    d = _episode(tmp_path)
    (d / "replay.json").write_text(json.dumps({"ok": True, "result_identical": True}))
    B.write_stamp(d, "replay", "ok", "", "c1", B.input_hash(d, "replay", {}))
    assert B._gate(d, "ablate_path", {s: "c1" for s in B.STEPS}) is None
    assert B._gate(d, "ablate_path", {s: "c2" for s in B.STEPS}).startswith("blocked: replay is stale")


def test_replay_counts_a_recorded_file_the_replay_did_not_write():
    """Review case: the original wrote two files, the replay one. That is 1 of 2, not 1 of 1."""
    from scripts.audit.replay import file_matches
    calls = [{"files_written_sha256": {"a.json": "x"}, "recorded_sha256": {"a.json": "x", "b.json": "y"}}]
    assert file_matches(calls) == [("a.json", True), ("b.json", False)]


def test_e2_readouts_are_registered_steps_with_freshness():
    """Review case: every reported E2 readout carries a stamp; each has an output, its inputs and its code."""
    for s in B.E2_STEPS:
        assert s in B.STEPS and s in B.OUTPUT and s in B.READS and s in B.ENTRY
    assert B.STEPS.index("selection_dependence") < B.STEPS.index("gene_origin") < B.STEPS.index("digest")
    assert B.STEPS.index("e2_measures") < B.STEPS.index("procedure")
    assert B.READS["gene_origin"] == ("selection_dependence",)
    assert set(B.code_hashes()) == set(B.STEPS)


def test_e2_readouts_do_not_apply_to_cohort_identity(tmp_path):
    d = _episode(tmp_path)
    assert B.e2_applicable(d).startswith("E2 readout")
    (d / "ep1.json").write_text(json.dumps({"task": "aml_relapse"}))
    assert B.e2_applicable(d) is None


def test_stale_selection_dependence_blocks_gene_origin(tmp_path):
    d = _episode(tmp_path)
    (d / "selection_dependence.json").write_text("{}")
    B.write_stamp(d, "selection_dependence", "ok", "", "c1", B.input_hash(d, "selection_dependence", {}))
    assert B._gate(d, "gene_origin", {s: "c1" for s in B.STEPS}) is None
    assert B._gate(d, "gene_origin", {s: "c2" for s in B.STEPS}).startswith("blocked: selection_dependence is stale")


# ---------------------------------------------------------------- code hashes from the import graph (2026-12-15)

def _rel(files):
    return {k for k in files if not k.startswith("env:")}


def test_each_step_hashes_the_modules_it_imports():
    """colprov reaches exactly the steps that trace columns; a prompt module reaches only what imports it."""
    F = B.code_files()
    tracing = {s for s in B.STEPS if "scripts/audit/colprov.py" in F[s]}
    assert tracing == {"methods", "selections", "selection_dependence", "evaluations"}
    assert "biodiscoverygym/commit.py" not in F["replay"]
    assert "biodiscoverygym/replay.py" in F["procedure"]             # imported deep down; the old list missed it
    assert all(f"env:{p}" in F[s] for s in B.STEPS for p in B.ENV_PACKAGES)
    assert set(B.code_hashes(F)) == set(B.STEPS)


def test_comments_and_docstrings_do_not_change_the_code_hash(tmp_path):
    def h(src):
        f = tmp_path / "m.py"
        f.write_text(src)
        return B._code_of(f)
    base = h('"""Doc."""\ndef f(x):\n    """What f does."""\n    return x + 1\n')
    assert h('"""Other doc."""\n# a comment\ndef f(x):\n    """Changed."""\n    return x + 1  # note\n') == base
    assert h('"""Doc."""\ndef f(x):\n    """What f does."""\n    return x + 2\n') != base     # code
    assert h('"""Doc."""\ndef f(x):\n    """What f does."""\n    s = "prompt"\n    return x + 1\n') != base


def test_a_new_import_inside_a_function_is_followed(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_ROOT", tmp_path)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "a.py").write_text("def f():\n    return 1\n")
    (tmp_path / "pkg" / "b.py").write_text("X = 1\n")
    (tmp_path / "pkg" / "c.py").write_text("Y = 2\n")
    names = lambda: {p.name for p in B._closure(["pkg.a"])}
    assert names() == {"a.py", "__init__.py"}
    (tmp_path / "pkg" / "a.py").write_text("def f():\n    from pkg import b\n    from . import c\n    return b.X\n")
    assert names() == {"a.py", "b.py", "c.py", "__init__.py"}
    (tmp_path / "pkg" / "a.py").write_text('def f():\n    return __import__("pkg.b").b.X\n')
    assert "b.py" in names()


def test_no_import_of_repo_code_by_a_computed_name():
    """The import graph is read from the source, so every repo import must be visible there. A computed
    name (importlib.import_module(x), __import__(x)) is allowed only where it loads libraries."""
    import ast
    allowed = {("biodiscoverygym/access.py", "install_reader_guards"),   # pandas / pyarrow readers
               ("scripts/audit/evaluations.py", "_resolve")}            # recorded library function names
    found = set()
    for top in ("biodiscoverygym", "scripts", "agents"):
        for f in (B._ROOT / top).rglob("*.py"):
            t = ast.parse(f.read_text())
            for fn in [n for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))] + [t]:
                for n in ast.walk(fn):
                    if not isinstance(n, ast.Call) or not n.args or isinstance(n.args[0], ast.Constant):
                        continue
                    name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                    if name in ("import_module", "__import__"):
                        found.add((f.relative_to(B._ROOT).as_posix(), getattr(fn, "name", "<module>")))
    found = {x for x in found if x[1] != "<module>" or not any(x[0] == a for a, _ in allowed)}
    assert found <= allowed, found - allowed


def test_why_stale_names_the_changed_file_and_the_upstream(tmp_path):
    d = _episode(tmp_path)
    files = {s: {"a.py": "h1", "env:pandas": "2"} for s in B.STEPS}
    code = B.code_hashes(files)
    B.write_stamp(d, "replay", "ok", "", code["replay"], B.input_hash(d, "replay", {}), files["replay"])
    (d / "replay.json").write_text("{}")
    assert B.why_stale(d, "replay", code, files) == "fresh"
    files2 = {s: {"a.py": "h2", "b.py": "h3", "env:pandas": "2"} for s in B.STEPS}
    w = B.why_stale(d, "replay", B.code_hashes(files2), files2)
    assert "a.py changed" in w and "b.py now imported" in w
    B.write_stamp(d, "replay", "ok", "", "old", B.input_hash(d, "replay", {}))           # an old-style stamp
    assert "before per-file tracking" in B.why_stale(d, "replay", code, files)


def test_check_reports_a_fresh_step_whose_upstream_will_rerun(tmp_path):
    d = _episode(tmp_path)
    files = B.code_files()
    code = B.code_hashes(files)
    B.write_stamp(d, "replay", "ok", "", "old code", B.input_hash(d, "replay", {}))
    B.write_stamp(d, "methods", "ok", "", code["methods"], B.input_hash(d, "methods", B.read_stamps(d)),
                  files["methods"])
    for f in ("replay.json", "methods.json"):
        (d / f).write_text("{}")
    assert B.state(d, "methods", code)[0] == "fresh"
    t = B.audit([d], set(B.STEPS), set(), True, 1, log=lambda *_: None)
    assert t[d]["replay"][0] == "stale" and "per-file" in t[d]["replay"][1]
    assert t[d]["methods"] == ("stale", "upstream replay will rerun")


# ---------------------------------------------------------------- per-episode stamps, E1 checks, batch lock (2026-12-15)

def _eps(tmp_path, names, task=None):
    out = []
    for n in names:
        d = tmp_path / n
        d.mkdir()
        (d / "events.jsonl").write_text("{}\n")
        (d / f"{n}.json").write_text(json.dumps({"task": task} if task else {}))
        out.append(d)
    return out


def _threads(monkeypatch):
    import concurrent.futures as cf
    monkeypatch.setattr(B, "_executor", lambda w: cf.ThreadPoolExecutor(w))


def test_each_episode_is_stamped_when_it_finishes_not_at_the_end(tmp_path, monkeypatch):
    """A stopped audit keeps the episodes that finished: ep1's replay finishes, then the run is stopped
    while ep2's is still running."""
    import time
    eps = _eps(tmp_path, ("ep1", "ep2"))
    _threads(monkeypatch)

    def fake_replay(ep):
        if ep.endswith("ep2"):
            time.sleep(0.5)
            raise KeyboardInterrupt
        (Path(ep) / "replay.json").write_text(json.dumps({"ok": True, "result_identical": True}))
        return {"ok": True}

    monkeypatch.setattr(B, "_pooled", lambda s: (fake_replay, B._replay_status) if s == "replay" else None)
    try:
        B.audit(eps, {"replay"}, set(), False, 2, log=lambda *_: None)
    except KeyboardInterrupt:
        pass
    code = B.code_hashes()
    assert B.state(eps[0], "replay", code)[0] == "fresh"
    assert B.state(eps[1], "replay", code)[0] == "missing"


def test_a_slow_episode_does_not_hold_the_others(tmp_path, monkeypatch):
    """Each episode moves to its next step as soon as its own inputs are done: the fast episode's explore
    (after its replay and methods) finishes while the slow episode's methods is still running."""
    import threading
    import time
    eps = _eps(tmp_path, ("fast", "slow"))
    _threads(monkeypatch)
    order, lock = [], threading.Lock()

    def note(x):
        with lock:
            order.append(x)

    def fake_replay(ep):
        (Path(ep) / "replay.json").write_text(json.dumps({"ok": True, "result_identical": True}))
        return {"ok": True}

    def fake_methods(ep):
        time.sleep(1.0 if ep.endswith("slow") else 0.0)
        (Path(ep) / "methods.json").write_text("{}")
        note(("methods", Path(ep).name))
        return {"ok": True}

    def fake_serial(step, d):
        (d / B.OUTPUT[step]).write_text("{}")
        note((step, d.name))
        return {"status": "ok", "note": ""}

    pooled = {"replay": (fake_replay, B._replay_status),
              "methods": (fake_methods, lambda d, r: {"status": "ok", "note": ""})}
    monkeypatch.setattr(B, "_pooled", lambda s: pooled.get(s))
    monkeypatch.setattr(B, "_serial_one", fake_serial)
    t = B.audit(eps, {"replay", "methods", "explore"}, set(), False, 2, log=lambda *_: None)
    assert order.index(("explore", "fast")) < order.index(("methods", "slow"))
    for d in ("fast", "slow"):
        assert order.index(("methods", d)) < order.index(("explore", d))
    assert all(t[d]["explore"][0] == "ran" for d in eps)


def test_steps_wait_for_what_they_read_and_digest_for_everything():
    assert B.DEPS["explore"] == ("replay", "methods")
    assert B.DEPS["evaluations"] == ("replay", "selection_dependence")
    assert "methods" not in B.DEPS["selections"] and "methods" not in B.DEPS["selection_dependence"]
    assert set(B.DEPS["digest"]) == set(B.STEPS) - {"digest"}
    for s, ups in B.HARD.items():                       # a step cannot start before what it needs
        assert set(ups) <= set(B.DEPS[s])


def test_a_call_that_timed_out_in_the_run_keeps_the_run_limit(tmp_path):
    from scripts.audit import methods as M
    assert M.instrumented_limit(600, False) == M.INSTRUMENTED_TIMEOUT_S
    assert M.instrumented_limit(600, True) == 600
    assert M.instrumented_limit(None, False) is None and M.instrumented_limit(0, True) == 0
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in (
        {"kind": "episode_start"}, {"kind": "run_code", "step": 1, "timed_out": False},
        {"kind": "model_turn"}, {"kind": "run_code", "step": 3, "timed_out": True}, {"kind": "run_code", "step": 4})) + "\n\n")
    assert M.recorded_timeouts(tmp_path) == [False, True, False]


def test_e1_checks_do_not_apply_to_aml_episodes(tmp_path):
    d = _episode(tmp_path)
    assert B.not_applicable("ablate_path", d) is None and B.not_applicable("self_report", d) is None
    assert B.not_applicable("e2_measures", d).startswith("E2 readout")
    (d / "ep1.json").write_text(json.dumps({"task": "aml_relapse"}))
    for s in B.E1_STEPS:
        assert B.not_applicable(s, d).startswith("E1 check")
    assert B.not_applicable("e2_measures", d) is None
    t = B.audit([d], set(B.STEPS), set(), True, 1, log=lambda *_: None)       # --check shows what a run records
    assert {t[d][s][0] for s in B.E1_STEPS} == {"na"}


def test_one_audit_per_batch(tmp_path):
    import os
    import pytest
    with B.batch_lock(tmp_path):
        assert (tmp_path / "_audit" / "lock").read_text().split()[0] == str(os.getpid())
        with pytest.raises(SystemExit, match="already being audited"):
            with B.batch_lock(tmp_path):
                pass
    assert not (tmp_path / "_audit" / "lock").exists()
    (tmp_path / "_audit" / "lock").write_text("999999 2026-12-15\n")             # left by a process that is gone
    with B.batch_lock(tmp_path):
        assert (tmp_path / "_audit" / "lock").read_text().split()[0] == str(os.getpid())


# ---------------------------------------------------------------- a crashed worker (2026-12-17)

def _crashing_replay(ep):
    """Module level so spawn workers can import it. Dies hard (no exception) in episodes named crash*: once
    for crash_once, twice for crash_twice (a counter file remembers), every time for crash_always; other
    episodes succeed."""
    import os
    import time
    p = Path(ep)
    n = int((p / "crashed").read_text()) if (p / "crashed").exists() else 0
    if p.name == "crash_always" or (p.name == "crash_once" and n < 1) or (p.name == "crash_twice" and n < 2):
        (p / "crashed").write_text(str(n + 1))
        time.sleep(0.3)                      # let the other episode's job be in the pool when it breaks
        os._exit(1)
    time.sleep(0.6)
    (p / "replay.json").write_text(json.dumps({"ok": True, "result_identical": True}))
    return {"ok": True}


def test_a_crashed_worker_fails_only_its_own_job(tmp_path, monkeypatch):
    """A worker that dies breaks the pool. The jobs that were running in it run again, each alone: a bystander,
    a one-off crash and an intermittent crash finish; a job that crashes every time is failed, alone."""
    eps = _eps(tmp_path, ("crash_once", "bystander", "crash_always", "crash_twice"))
    monkeypatch.setattr(B, "_pooled", lambda s: (_crashing_replay, B._replay_status) if s == "replay" else None)
    t = B.audit(eps, {"replay"}, set(), False, 3, log=lambda *_: None)
    assert t[eps[0]]["replay"][0] == "ran"
    assert t[eps[1]]["replay"][0] == "ran"
    assert t[eps[2]]["replay"][0] == "failed" and "crashed when run alone 3 times" in t[eps[2]]["replay"][1]
    # an intermittent crash (OpenBLAS, 2026-12-17) gets up to SOLO_TRIES runs alone: crash_twice crashes twice
    # (in the shared pool or alone; a job still queued when the pool breaks has not crashed) and then finishes
    assert t[eps[3]]["replay"][0] == "ran"
