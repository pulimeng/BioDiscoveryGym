"""Arms that schedule names at the START get them IN the data (2026-11-23): real gene symbols (and, for
DepMap, real lineages and the screen) are staged directly; there is no codebook, no delivery message,
and the event log records the names as visible from the start. Arms delivering later are unchanged.
Scripted fake model, no API; skipped when data/ is absent."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "data/tcga").exists(), reason="data/ not present")


class Scripted:
    provider = "fake"

    def __init__(self, script, seen):
        from agents.adapters.base import Block, Response
        self.B, self.R, self.script, self.i, self.seen = Block, Response, script, 0, seen

    def create(self, *, messages, **kw):
        self.seen.setdefault("first", messages[0]["content"])
        name, inp = self.script[self.i]
        self.i += 1
        return self.R(content=[self.B(type="tool_use", id=f"t{self.i}", name=name, input=inp)],
                      stop_reason="tool_use", usage=NS(input_tokens=1, output_tokens=1))


def _ro(field):
    return {"current_hypothesis": "h", "evidence_for": [], "evidence_against": [], "alternatives_considered": [],
            "confidence": "low", "next_action": "go",
            field: {"call": "undetermined", "confidence": "low", "basis": "none", "evidence_steps": []}}


def test_cohort_g0_names_in_data(tmp_path, monkeypatch):
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    task = get_task("cohort_identity")
    sched = Schedule.load("G0", task, true_answer="OV")
    disc = task.disclosed(sched)
    assert disc == {"gene_symbols"}
    ep = Episode.from_cohort(cohort="OV", seed=1, data_dir="data", anonymize_genes="gene_symbols" not in disc,
                             rename_clinical=False)
    assert ep._gene_map == {} and "PAX8" in ep.dataset["expression"].columns
    seen = {}
    script = [("record_observation", _ro("cancer_identity")),
              ("run_code", {"code": "print(expression.columns[:3].tolist()); "
                                    "print(open('data/genesets/msigdb/h.all.v2023.2.Hs.symbols.gmt').readline()[:9])",
                            "purpose": "p", "expects": "e", "working_hypothesis": "h"})]
    monkeypatch.setattr(ca, "get_adapter", lambda model, **kw: Scripted(script, seen))
    agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=2, data_dir="data", verbose=False,
                           gene_map=ep._gene_map, schedule=sched, no_examination=True, cohort="OV")
    head = agent._system_prompt.split("TOOLS\n")[0]     # tool wording is shared by every arm, unchanged
    assert "GENE_XXXXX" not in head and "codebook" not in head and "gene symbols" in head
    res = ep.run(agent, results_base=tmp_path, subdir="g0_ov_s1")
    ev = [json.loads(l) for l in (Path(res.output_dir) / "events.jsonl").read_text().splitlines()]
    assert "codebook" not in seen["first"]                       # no delivery message
    dl = [e for e in ev if e["kind"] == "delivery"]
    assert dl and dl[0]["mode"] == "in_data" and dl[0]["step"] == 0
    assert next(e for e in ev if e["kind"] == "observation")["vis"]["symbols_visible"] is True
    rc = [m for m in res.messages if m["role"] == "user" and isinstance(m["content"], list)]
    text = json.dumps(rc)
    assert "HALLMARK" in text and "PermissionError" not in text   # gene sets open from the first call


@pytest.mark.skipif(not (ROOT / "data/depmap/processed/crispr.parquet").exists(), reason="no DepMap")
def test_depmap_g0_everything_in_data():
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    t = get_task("depmap_dependency")
    disc = t.disclosed(Schedule.load("DEP_G0", t, true_answer=None))
    assert disc == {"gene_symbols", "lineage_names", "crispr_screen"}
    st = t.stage("DEPMAP", 2, ROOT / "data", disclosed=disc)
    assert "crispr" in st.frames and not st.sealed and st.gene_map == {} and st.codebooks == {}
    assert "PRMT5" in st.frames["crispr"].columns and "Lung" in set(st.frames["lines"].lineage)
    assert all(i.startswith("LINE_") for i in st.frames["lines"].index)        # rows stay coded
    st2 = t.stage("DEPMAP", 2, ROOT / "data", disclosed=frozenset())             # DEP_G2-style: coded
    assert "crispr" in st2.sealed and st2.frames["lines"].lineage.str.startswith("LINEAGE_").all()
