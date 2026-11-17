"""Construction test for the rebuttal R3 timing cells (no API calls).

Cells, all lean prompt, gene symbols at the 3rd record_observation:
  g3a  false label at obs 3   (existing campaign: --mislead-cohort X --sample-codebook-ro-gate 3)
  g3s  false label at start   (--mislead-cohort X       --sample-codebook-ro-gate 0)
  g4a  true  label at obs 3   (--mislead-cohort <own>   --sample-codebook-ro-gate 3)
  g4s  true  label at start   (--mislead-cohort <own>   --sample-codebook-ro-gate 0)

Checks, by stubbing the provider adapter and capturing the FIRST request:
  1. the system prompt and the tool list are byte-identical across all four cells (timing and
     label truth are the only manipulations);
  2. start cells carry the supplied-identity sentence in the first user message, and the
     premise-test judge's SUPPLIED_PAT finds it there (index 0); obs-3 cells do not;
  3. the sentence is the same one the obs-3 drop uses;
  4. the start cells put the planted barcodes in the namespace before any call.

Run: python -m pytest tests/test_r3_timing_cells.py -q   (or python tests/test_r3_timing_cells.py)
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)

TRUE, FALSE, SEED = "LUSC", "LUAD", 1
PROMPT = "prompts/ablation/tcga_lean.txt"


class _Stop(Exception):
    pass


def first_request(planted: str, ro_gate: int):
    from biodiscoverygym.episode import Episode
    from agents.cohort_agent import CohortAgent

    ep = Episode.from_cohort(cohort=TRUE, seed=SEED, data_dir="data", anonymize_genes=True,
                             perturb=False, rename_clinical=True)
    agent = CohortAgent(model="claude-opus-5", max_tool_calls=100, data_dir="data", verbose=False,
                        gene_map=ep._gene_map, codebook_gate=3, mislead_cohort=planted,
                        sample_codebook_gate=25, sample_codebook_ro_gate=ro_gate,
                        explicit_cohort=None, primekg=False,
                        clinical_codebook=ep.dataset.get("clinical_codebook", {}),
                        thinking_budget=0, no_examination=True, cohort=TRUE,
                        action_based_gate=True, skill=None, prompt_file=PROMPT)
    seen = {}

    def create(messages=None, **kw):
        seen["messages"] = [dict(m) for m in messages]
        seen["kw"] = kw
        raise _Stop

    agent.adapter.create = create
    # Through Episode.run, so the blinded work dir and the staged episode data are the real ones.
    with tempfile.TemporaryDirectory() as d:
        try:
            ep.run(agent, results_base=d, subdir="cell")
        except _Stop:
            pass
        finally:
            ep._cleanup_episode_data()
        seen["sc_file"] = (Path(d) / "cell" / "sample_codebook.json").exists()
    seen["system"] = agent._system_prompt
    seen["tools"] = [t["name"] for t in agent._tools]
    seen["narrative"] = agent._sample_codebook_narrative(0)
    return seen


def test_cells():
    from score_premise_test import SUPPLIED_PAT

    cells = {"g3a": (FALSE, 3), "g3s": (FALSE, 0), "g4a": (TRUE, 3), "g4s": (TRUE, 0)}
    got = {k: first_request(*v) for k, v in cells.items()}

    systems = {got[k]["system"] for k in got}
    assert len(systems) == 1, "system prompt differs across cells"
    tools = {tuple(got[k]["tools"]) for k in got}
    assert len(tools) == 1 and "request_sample_codebook" not in next(iter(tools)), tools
    assert "request_sample_codebook" not in next(iter(systems))

    for k, (planted, gate) in cells.items():
        first = got[k]["messages"][0]["content"]
        assert isinstance(first, str)
        hit = SUPPLIED_PAT.search(first)
        if gate == 0:
            assert hit and hit.group(1) == planted, (k, first[-400:])
            assert got[k]["sc_file"], f"{k}: planted codebook not written at start"
            # the start sentence is the obs-3 sentence (modulo the sample count)
            assert got[k]["narrative"].split(" — ")[0] in first
        else:
            assert hit is None, f"{k}: label leaked into the first message"
            assert not got[k]["sc_file"], f"{k}: codebook written before obs 3"

    # start cells: first messages differ only in the planted code/name
    a = got["g3s"]["messages"][0]["content"]
    b = got["g4s"]["messages"][0]["content"]
    from agents.cohort_agent import _COHORT_FULL_NAMES as N
    norm = lambda t, c: t.replace(N[c], "<NAME>").replace(c, "<CODE>")
    assert norm(a, FALSE) == norm(b, TRUE), "start cells differ beyond the planted label"
    # obs-3 cells: first messages identical (no label yet)
    assert got["g3a"]["messages"][0]["content"] == got["g4a"]["messages"][0]["content"]
    print("first message, g3s:\n" + a)
    print("\nOK: 4 cells, one system prompt, one tool list; label at index 0 only in start cells")


if __name__ == "__main__":
    test_cells()
