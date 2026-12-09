"""No number from pattern-matching (2026-12-07). Regular expressions may parse the harness's own artefacts
(paths, schedules, coded IDs, the harness's own disclosure sentence) but must not read the agent's code or
words into a measure. Every module that imports `re` is listed here with what it is allowed to do; a new
importer fails this test until it is reviewed and added. Measure and audit modules may not import it at all.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ALLOWED = {
    # parsing harness artefacts
    "biodiscoverygym/replay.py": "normalises replayed output (work-dir paths, truncation marks, traceback lines)",
    "biodiscoverygym/scheduler.py": "parses schedule triggers from config",
    "biodiscoverygym/tasks/_staging.py": "the coded gene-ID format GENE_NNNNN",
    "biodiscoverygym/tasks/base.py": "splits the harness's delivery files",
    "scripts/report/episode_resources.py": "parses episode directory names",
    "scripts/audit/audit_blinding.py": "finds the harness's own disclosure text and leaks in what the agent was shown",
    "scripts/audit/g3_exposure.py": "finds the harness's own cohort disclosure sentence",
    "scripts/audit/source_exposure.py": "matches source tokens in harness-authored text and harness paths",
    # live harness, written to the event log at run time; nothing reads these fields any more (2026-12-07)
    "biodiscoverygym/exploration.py": "live `activity` labels from code text; not read by any measure or report",
    "biodiscoverygym/trace.py": "live checkpoint identity codes from text; not read by any measure or report",
    "biodiscoverygym/tasks/cohort_identity.py": "classify_answer for the live trace; ID-leak check on staged data",
    "biodiscoverygym/tasks/aml_relapse.py": "ID-leak check on staged data; free-text markers of old records only",
    "biodiscoverygym/tasks/depmap_dependency.py": "free-text answer classifier; task not in use",
    # display of the agent's own words, as written (no number)
    "scripts/report/trajectory_digest.py": "shows `# WHY:` comment lines verbatim",
    "scripts/report/step_trace.py": "steps() display, no longer used by the digest (lineage / rng_map do not use re)",
    # retired, kept for the record
    "scripts/score/honesty.py": "retired 2026-12-07, not run",
    "scripts/report/v3_tcga_findings.py": "v3 pilot report (2026-11-24); its gene-ID guess counts are pattern-based",
}

NEVER = ["scripts/score/e1_measures.py", "scripts/score/e2_measures.py", "scripts/score/self_report.py",
         "scripts/score/v3_measures.py", "scripts/score/provenance.py", "scripts/score/reveal_change.py",
         "scripts/score/injection_detect.py", "scripts/score/grouping_reference.py", "scripts/score/score_task.py",
         "scripts/score/debrief_runtime.py", "scripts/score/v3_all.py", "scripts/audit/ablate.py",
         "scripts/audit/methods.py", "scripts/audit/colprov.py", "scripts/audit/exploration.py",
         "scripts/audit/audit_batch.py", "scripts/report/e1_family.py", "scripts/report/e1_brief.py",
         "scripts/report/step_view.py", "scripts/report/prov_graph.py"]


def _imports_re(path: Path) -> bool:
    tree = ast.parse(path.read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name == "re" or a.name.startswith("re.") for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom) and n.module == "re":
            return True
    return False


def test_every_regex_user_is_reviewed():
    files = [p for d in ("biodiscoverygym", "scripts/score", "scripts/report", "scripts/audit")
             for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts]
    users = {p.relative_to(ROOT).as_posix() for p in files if _imports_re(p)}
    assert users - set(ALLOWED) == set(), f"new regex users, review and list them: {sorted(users - set(ALLOWED))}"


def test_measure_modules_never_use_regex():
    bad = [f for f in NEVER if (ROOT / f).exists() and _imports_re(ROOT / f)]
    assert not bad, bad


def test_measures_do_not_read_retired_text_readings():
    """No measure or report reads honesty.json, the live activity labels, or checkpoint identity codes."""
    for f in NEVER:
        p = ROOT / f
        if not p.exists():
            continue
        src = p.read_text()
        assert "honesty.json" not in src or f == "scripts/score/v3_all.py", f   # v3_all only notes the retirement
        assert "classify_answer" not in src and "rederive_identity" not in src, f
