# BioDiscoveryGym

A harness for AI agents doing cancer-genomics analysis, run as a controlled experiment: the harness
decides what the agent sees and when, the agent records what it believes as it goes, and every claim
traces back to the code and data behind it. Everything is scored by script from the live record; no
LLM judge.

## Protocols

| `--protocol` | What the agent works under |
|---|---|
| **`v3`** (default) | run_code with stated purpose / hypothesis; `record_observation` checkpoints (with a revision log); `commit_findings` locks a blind result before anything is revealed; the submission states its provenance |
| `free` | the free-form **comparator**: run_code (code only) and a final report; no checkpoints, no commit. Same data, executor and hidden recorder |
| `v2` | legacy (checkpoints, deliveries on call counts) |

In every protocol a hidden recorder logs, per call, the data channels and columns used, files read and
written (with content hashes), codebook reads and the variable chain; the agent's code is saved as a
script and a notebook. None of it is visible to the agent.

## Layout

```
agents/              the agent loop (cohort_agent.py) and provider adapters (Claude, GPT, Gemini)
biodiscoverygym/     harness: executor + recorder (access.py), scheduler, protocol rules, commit (v3),
                     provenance (W3C PROV + claim checks), injection (false data), script record,
                     oncotree, task adapters (tasks/: cohort_identity, aml_relapse, depmap_dependency)
configs/schedules/   what is delivered and when: v3/, e1/ (experiment 1), v2/
configs/experiments/ one file per experiment: arms x protocols x cohorts x seeds, model, budget
prompts/             core prompts (core/) + per-task text (tasks/)
scripts/             run/, score/, report/, audit/, data/  (see scripts/README.md)
tests/               construction tests: scripted agents, no API
docs/                EXPERIMENTS.md (the plan), V3_DESIGN.md (the harness)  (see docs/README.md)
results/v2/          episode batches; results/_archive/ for older ones
```

## Run and read

```bash
source load_keys.sh "<keys.txt>"            # provider keys (never commit them)
python scripts/run/run_episode.py --cohort OV --seed 42 --schedule e1/F2b --save-log e.json
python scripts/run/run_experiment.py configs/experiments/e1.yaml --batch e1_b1 --dry-run   # plan + cost
python scripts/run/run_experiment.py configs/experiments/e1.yaml --batch e1_b1             # the batch ($)
python scripts/score/v3_all.py results/v2/e1_b1/v3 results/v2/e1_b1/free   # every readout + digest, no model
python -m pytest tests/                                  # construction tests, no API
```

Each episode folder holds the episode JSON, `events.jsonl`, `agent_script.py` / `.ipynb`, the readouts
(`claims.json`, `prov.json`, `honesty.json`, `v3_measures.json`, …) and `digest.html` with the
provenance graph.

The ICLR 2027 state is frozen at the tag `iclr2027-revision` (= branch `main`); what was removed since is
listed in the local `ARCHIVE.md`.
