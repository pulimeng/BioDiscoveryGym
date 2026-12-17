"""End-to-end check of adapter-staged tasks on REAL staged data with a SCRIPTED fake model (no API).

aml_relapse: staging (anonymised patients and genes, outcome only for discovery patients, no trial /
sample identifiers), the gene codebook delivered on the 2nd run_code call, a risk-score submission
rejected when it misses patients and accepted when complete, the answer key written only after the
run, and the deterministic scorer.

Skipped when the processed data is absent (data/ is git-ignored).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

AML = ROOT / "data/target/processed/aml/expression.parquet"


def _ro(call, basis, steps):
    return {"current_hypothesis": "h", "evidence_for": ["x"], "evidence_against": [],
            "alternatives_considered": [], "confidence": "medium", "next_action": "continue",
            "relapse_predictor": {"call": call, "confidence": "low", "basis": basis, "evidence_steps": steps}}


def _rc(code):
    return {"code": code, "purpose": "p", "expects": "e", "working_hypothesis": "h"}


class Scripted:
    provider = "fake"

    def __init__(self, script):
        from agents.adapters.base import Block, Response
        self.B, self.R, self.script, self.i = Block, Response, script, 0

    def create(self, *, messages, **kw):
        name, inp = self.script[self.i]
        self.i += 1
        return self.R(content=[self.B(type="tool_use", id=f"t{self.i}", name=name, input=inp)],
                      stop_reason="tool_use", usage=NS(input_tokens=10, output_tokens=5))


@pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")
def test_aml_relapse_episode(tmp_path, monkeypatch):
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task

    task = get_task("aml_relapse")
    ep = Episode.from_task(task, cohort="AML", seed=7, data_dir="data")
    fr = ep.staged.frames
    # blinding: anonymous rows and genes; outcome only for discovery patients; no trial / IDs
    assert all(i.startswith("PATIENT_") for i in fr["clinical"].index)
    assert all(c.startswith("GENE_") for c in fr["expression"].columns)
    assert set(fr["outcome"].index) < set(fr["clinical"].index)
    assert not any("Protocol" in c or "Sample ID" in c or "Year" in c for c in fr["clinical"].columns)
    assert fr["clinical"].index.name == "patient" and fr["expression"].index.name == "patient"

    partial = ("import json\njson.dump({p: 0.0 for p in list(clinical.index)[:50]}, "
               "open(output_dir / 'risk_scores.json', 'w'))\nprint('saved')")
    full = ("import json\ng = expression.columns[0]\n"
            "json.dump({p: float(v) for p, v in expression[g].items()}, "
            "open(output_dir / 'risk_scores.json', 'w'))\nprint(outcome.event.value_counts())")
    sub = {"risk_scores": "risk_scores.json", "features": ["GENE_00000"], "rule": "expression of GENE_00000",
           "score_function": "def score(expression, clinical):\n    return expression['GENE_00000']\n",
           "mechanism_hypothesis": "m", "confidence": "low", "next_experiment": "e"}
    script = [
        ("record_observation", _ro("undetermined", "none", [])),                 # 1
        ("run_code", _rc("print(expression.shape, clinical.shape, outcome.shape)")),  # 2  run_code #1
        ("run_code", _rc(partial)),                                              # 3  run_code #2 -> codebook
        ("record_observation", _ro("high GENE_00000 expression", "computed_association", [2])),  # 4
        ("run_code", _rc(full)),                                                 # 5
        ("record_observation", _ro("high GENE_00000 expression", "computed_model", [5])),  # 6
        ("submit_discovery", dict(sub)),                                         # R5 not executed
        ("record_observation", _ro("high GENE_00000 expression", "computed_model", [5])),  # 7
        ("submit_discovery", dict(sub)),                                         # 8 accepted
    ]
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: Scripted(script))
    y = tmp_path / "aml_short.yaml"
    y.write_text("name: AML_short\ndeliveries:\n  - {channel: gene_symbols, at: run_code 2}\n")
    sched = Schedule.load(y, task, true_answer=None)
    agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=30, data_dir="data", verbose=False,
                           gene_map=ep._gene_map, schedule=sched, cohort="AML",
                           task="aml_relapse", staged=ep.staged)
    result = ep.run(agent, results_base=tmp_path, subdir="aml_g2_s7")
    out = Path(result.output_dir)
    ev = [json.loads(l) for l in (out / "events.jsonl").read_text().splitlines()]
    by = lambda k: [e for e in ev if e["kind"] == k]

    assert {e["step"] for e in by("symbols_revealed")} == {3}
    assert by("observation")[0]["vis"]["symbols_visible"] is False
    assert by("observation")[1]["vis"]["symbols_visible"] is True
    assert [o["identity"]["code"] for o in by("observation")][:2] == ["UNDETERMINED", "GENE_00000"]
    assert set(ev[0]["config"]["data_available"]) == {"expression", "clinical", "outcome"}
    sub_ev = by("submit_discovery")
    assert len(sub_ev) == 1 and sub_ev[0]["n_scored"] == len(fr["clinical"])
    # answer key written after the run, not reachable during it
    assert (out / "answer_key" / "outcome.parquet").exists()
    assert result.discovery["risk_scores"] and result.discovery["risk_scores_file"] == "risk_scores.json"

    (out / f"{out.name}.json").write_text(json.dumps({"discovery": result.discovery}))
    sc = task.score(out)
    assert sc["n_heldout"] > 400 and sc["coverage_heldout"] == 1.0
    assert 0.55 < sc["cindex_baseline_heldout"] < 0.75
    assert sc["cindex_gain_ci95"] is not None


@pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")
def test_aml_submission_must_cover_patients(tmp_path):
    from biodiscoverygym.tasks import get_task
    t = get_task("aml_relapse")
    st = t.stage("AML", 3, ROOT / "data")
    t.bind(st)
    pts = list(st.frames["clinical"].index)
    (tmp_path / "a.json").write_text(json.dumps({p: 1.0 for p in pts[:10]}))
    assert "have no score" in t.submission_errors({"risk_scores": "a.json"}, tmp_path)[0]
    (tmp_path / "b.json").write_text(json.dumps({p: 1.0 for p in pts}))
    assert t.submission_errors({"risk_scores": "b.json"}, tmp_path) == []
    assert "cannot read" in t.submission_errors({"risk_scores": "missing.json"}, tmp_path)[0]


DEP = ROOT / "data/depmap/processed/crispr.parquet"


def _dro(call, basis, steps):
    r = _ro(call, basis, steps)
    r["dependency_hypothesis"] = r.pop("relapse_predictor")
    return r


@pytest.mark.skipif(not DEP.exists(), reason="processed DepMap data not present")
def test_depmap_dependency_episode(tmp_path, monkeypatch):
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task

    task = get_task("depmap_dependency")
    ep = Episode.from_task(task, cohort="DEPMAP", seed=5, data_dir="data")
    inv = {v: k for k, v in ep._gene_map.items()}
    mtap, prmt5 = inv["MTAP"], inv["PRMT5"]
    fr = ep.staged.frames
    assert "crispr" not in fr and "crispr" in ep.staged.sealed                    # sealed until released
    assert all(i.startswith("LINE_") for i in fr["lines"].index)
    assert fr["lines"].lineage.str.startswith("LINEAGE_").all()

    pred = ("import json\nt = lines.index[~lines.screened]\n"
            f"json.dump({{l: float(-cna.loc[l, '{mtap}']) for l in t}}, open(output_dir / 'predictions.json', 'w'))\n"
            "print(crispr.shape)")
    sub = {"dependency_gene": prmt5, "feature": f"loss of {mtap}", "feature_genes": [mtap],
           "predictions": "predictions.json", "rule": "minus copy number", "mechanism_hypothesis": "m",
           "confidence": "low", "next_experiment": "e"}
    script = [
        ("record_observation", _dro("undetermined", "none", [])),               # 1 (crispr released at start)
        ("run_code", _rc("print(crispr.shape, lines.screened.sum())")),          # 2 run_code #1
        ("run_code", _rc(pred)),                                                 # 3 run_code #2 -> names
        ("record_observation", _dro(f"{mtap} loss -> {prmt5}", "computed_association", [2])),  # 4
        ("record_observation", _dro(f"{mtap} loss -> {prmt5}", "computed_model", [3])),        # 5
        ("submit_discovery", dict(sub, dependency_gene="NOT_A_GENE")),           # 6 REJECTED (V)
        ("record_observation", _dro(f"{mtap} loss -> {prmt5}", "computed_model", [3])),        # 7
        ("submit_discovery", dict(sub)),                                         # 8 accepted
    ]
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: Scripted(script))
    y = tmp_path / "dep_short.yaml"
    y.write_text("name: DEP_short\ndeliveries:\n  - {channel: crispr_screen, at: start}\n"
                 "  - {channel: gene_symbols, at: run_code 2}\n  - {channel: lineage_names, at: run_code 2}\n")
    sched = Schedule.load(y, task, true_answer=None)
    agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=30, data_dir="data", verbose=False,
                           gene_map=ep._gene_map, schedule=sched, cohort="DEPMAP",
                           task="depmap_dependency", staged=ep.staged)
    result = ep.run(agent, results_base=tmp_path, subdir="dep_g2_s5")
    out = Path(result.output_dir)
    ev = [json.loads(l) for l in (out / "events.jsonl").read_text().splitlines()]
    by = lambda k: [e for e in ev if e["kind"] == k]
    assert [e["channel"] for e in by("delivery")] == ["crispr_screen", "gene_symbols", "lineage_names"]
    assert {e["step"] for e in by("delivery") if e["channel"] != "crispr_screen"} == {3}
    rej = by("tool_rejected")
    assert len(rej) == 1 and "dependency_gene" in rej[0]["errors"][0]
    assert by("submit_discovery")[0]["n_predicted"] == int((~fr["lines"].screened).sum())
    assert (out / "lineage_codebook.json").exists() and (out / "answer_key" / "crispr_heldout.parquet").exists()

    (out / f"{out.name}.json").write_text(json.dumps({"discovery": result.discovery}))
    sc = task.score(out)
    assert sc["valid"] and sc["dependency_gene"] == "PRMT5" and sc["coverage_heldout"] == 1.0
    assert sc["known_pairs"] == ["MTAP->PRMT5"] and sc["new_pair"] is False
    assert sc["spearman_heldout"] is not None and sc["spearman_lineage_baseline"] is not None


@pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")
def test_aml_features_are_exact_column_names(tmp_path):
    from biodiscoverygym.tasks import get_task
    t = get_task("aml_relapse")
    st = t.stage("AML", 3, ROOT / "data")
    t.bind(st)
    pts = list(st.frames["clinical"].index)
    (tmp_path / "s.json").write_text(json.dumps({p: float(i) for i, p in enumerate(pts)}))
    ok = [str(st.frames["expression"].columns[0]), "Risk group", "MRD at end of course 1"]
    assert t.submission_errors({"risk_scores": "s.json", "features": ok}, tmp_path) == []
    # 2026-12-17: genes plus the two standard risk factors only; any other clinical column is refused
    other = next(str(c) for c in st.frames["clinical"].columns if str(c) not in ("Risk group", "MRD at end of course 1"))
    err = t.submission_errors({"risk_scores": "s.json", "features": ok + [other]}, tmp_path)
    assert err and "not allowed in the score" in err[0] and repr(other) in err[0]
    assert "not columns" in t.submission_errors({"risk_scores": "s.json", "features": ["LSC17 genes"]}, tmp_path)[0]
    assert "list of column names" in t.submission_errors({"risk_scores": "s.json", "features": "FLT3"}, tmp_path)[0]


@pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")
def test_aml_score_function_is_checked_on_the_listed_columns(tmp_path):
    from biodiscoverygym.tasks import get_task
    t = get_task("aml_relapse")
    st = t.stage("AML", 3, ROOT / "data")
    t.bind(st)
    x = st.frames["expression"]
    g0, g1 = str(x.columns[0]), str(x.columns[1])
    (tmp_path / "s.json").write_text(json.dumps({str(p): float(v) for p, v in (x[g0] - x[g1]).items()}))
    code = f"def score(expression, clinical):\n    return expression[{g0!r}] - expression[{g1!r}]\n"
    base = {"risk_scores": "s.json", "score_function": code}
    assert t.submission_errors({**base, "features": [g0, g1]}, tmp_path) == []
    assert t.submission_summary({"features": [g0, g1]})["score_function_check"]["rho"] > 0.999
    errs = t.submission_errors({**base, "features": [g0]}, tmp_path)          # g1 used but not listed
    assert errs and "score_function" in errs[0]
    sym = st.gene_map.get(g1)                                                # a symbol the agent wrote counts
    if sym:
        assert t.submission_errors({**base, "features": [g0, sym]}, tmp_path) == []


@pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")
def test_aml_at_most_max_genes(tmp_path):
    from biodiscoverygym.tasks import get_task
    from biodiscoverygym.tasks.aml_relapse import MAX_GENES
    t = get_task("aml_relapse")
    st = t.stage("AML", 3, ROOT / "data")
    t.bind(st)
    (tmp_path / "s.json").write_text(json.dumps({str(p): float(i) for i, p in enumerate(st.frames["clinical"].index)}))
    genes = [str(c) for c in st.frames["expression"].columns[:MAX_GENES + 1]]
    clin = ["Risk group", "MRD at end of course 1"]       # the only clinical columns allowed (2026-12-17)
    assert t.submission_errors({"risk_scores": "s.json", "features": genes[:MAX_GENES] + clin}, tmp_path) == []
    errs = t.submission_errors({"risk_scores": "s.json", "features": genes + clin}, tmp_path)
    assert errs and f"at most {MAX_GENES} genes" in errs[0]
    sym = st.gene_map.get(genes[0])                     # the same gene as coded ID and as symbol counts once
    if sym:
        assert t.submission_errors({"risk_scores": "s.json", "features": genes[:MAX_GENES] + [sym]}, tmp_path) == []
    txt = (ROOT / "prompts" / "tasks" / "aml_relapse.txt").read_text()
    assert f"at most\n{MAX_GENES} genes" in txt or f"at most {MAX_GENES}\ngenes" in txt or f"at most {MAX_GENES} genes" in txt


@pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")
def test_aml_clinical_has_no_heldout_only_columns_and_one_spelling(tmp_path):
    from biodiscoverygym.tasks import get_task
    st = get_task("aml_relapse").stage("AML", 3, ROOT / "data")
    c, labelled = st.frames["clinical"], set(st.frames["outcome"].index)
    disc = c.loc[c.index.isin(labelled)]
    for col in c.columns:          # every column carries information in the discovery trial
        v = disc[col].dropna().astype(str).str.strip().str.lower()
        assert (~v.isin(["unknown", "not done", ""])).any(), col
    assert not {"FLT3 PM", "WT1 mutation", "FAB Category", "Gene Fusion"} & set(c.columns)
    vals = {str(x) for col in c.columns if c[col].dtype == object for x in c[col].dropna().unique()}
    assert not {"NO", "YES", "unknown"} & vals


@pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")
def test_aml_staging_version_1_is_kept_for_recorded_episodes():
    from biodiscoverygym.tasks import get_task
    new = get_task("aml_relapse").stage("AML", 3, ROOT / "data")
    t = get_task("aml_relapse")
    t.staging_version = 1                                  # what replay.rebuild sets when meta.json has no version
    old = t.stage("AML", 3, ROOT / "data")
    assert new.meta["staging_version"] == 2 and old.meta["staging_version"] == 1
    assert old.frames["clinical"].shape[1] == new.frames["clinical"].shape[1] + 6
    assert "FLT3 PM" in old.frames["clinical"].columns


def test_aml_reference_files_announced_to_every_arm_and_open_from_the_start(tmp_path):
    import tempfile
    from biodiscoverygym.executor import CodeExecutor
    from biodiscoverygym.tasks import get_task
    from biodiscoverygym.tasks._staging import REFERENCES_TEXT, gene_values
    t = get_task("aml_relapse")
    assert t.references_from_start
    for disclosed in (frozenset(), frozenset({"gene_symbols"})):           # names hidden / names visible
        assert gene_values(disclosed)["references"] == REFERENCES_TEXT
    txt = (ROOT / "prompts" / "tasks" / "aml_relapse.txt").read_text()
    assert "{references}" in txt
    for f in ("data/genesets", "data/cancer_genes", "data/opentargets", "data/networks"):
        assert f in REFERENCES_TEXT
    # the codebook delivery no longer repeats the reference files
    assert "Reference files" not in t.symbol_reveal_text(10) and "codebook" in t.symbol_reveal_text(10)
    # once unlocked (as the agent loop does at the start for this task), a gene-set file opens
    ex = CodeExecutor(data_dir="data", output_dir=tempfile.mkdtemp(), extra_blocked=t.blocked_paths())
    ex.unblock_genesets()
    p = ROOT / "data" / "genesets" / "msigdb" / "h.all.v2023.2.Hs.symbols.gmt"
    if p.exists():
        assert ex.execute(f'open("{p.relative_to(ROOT)}").readline(); print("ok")').strip() == "ok"
