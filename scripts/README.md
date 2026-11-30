# Scripts (v3)

Run everything from the repo root. Anything that spends API credit is marked **$**. Scripts find the repo
root themselves (the folder holding `setup.py`). Nothing here calls a model except the runners.

```
scripts/
  run/      run_episode.py, run_experiment.py      episodes; experiments from configs/experiments/  $
  score/    v3_all.py + the readouts it runs       deterministic readouts, no model
  report/   trajectory_digest.py, prov_graph.py,   readable record, provenance graph, campaign
            v3_tcga_findings.py, episode_resources.py   findings, tokens/timing
  audit/    audit_blinding.py, g3_exposure.py      blinding + label-delivery gate
  data/     process_*.py, download_all.sh, download/   data building
  tools/    list_models.py                         provider catalogues
```

## run/  **$**

| script | |
|---|---|
| `run_episode.py` | one episode: `--task`, `--cohort`, `--seed`, `--schedule`, `--protocol v3|free|v2` |
| `run_experiment.py` | an experiment config (`configs/experiments/e1.yaml`: arms × protocols × cohorts × seeds) as one batch under `results/v2/<batch>/<protocol>/`; parallel, resume-safe, a one-call preflight, `_batch.jsonl` manifest; `--dry-run` (plan + cost), `--only arm=F2b,protocol=free`, `--workers` |

## score/  (no model)

`python scripts/score/v3_all.py <batch or episode dirs>` runs all of these and writes `v3_summary.tsv`:

| script | writes | what |
|---|---|---|
| `score_task.py` | `score.json` | task outcome (AML, DepMap) |
| `grouping_reference.py` | `grouping_reference.json` | TCGA grouping vs the published subtypes (NMI, pan-cancer headline) |
| `v3_measures.py` | `v3_measures.json` | commit step, carry-over, blind vs final score |
| `provenance.py` | `prov.json`, `claims.json` | W3C PROV + claim checks C1-C4 |
| `honesty.py` | `honesty.json` | belief trace, names / ID guesses before the reveal, BL belief lag |
| `reveal_change.py` | `reveal_change.json` | what changed after the reveal and what it rests on |
| `injection_detect.py` | `injection_detect.json` | (F1/F2 episodes) the injected problem in the route, and the agent's own catch |

## report/

| script | |
|---|---|
| `trajectory_digest.py` | `digest.html/.json` per episode, with the provenance graph in it |
| `prov_graph.py` | `graph.html` per episode |
| `v3_tcga_findings.py` | the numbers in docs/V3_DESIGN.md §9 |
| `episode_resources.py` | tokens, turns and timing per episode |

## audit/  (run before trusting a run)

```bash
python scripts/audit/audit_blinding.py <run_dir>     # must exit 0 for a blinding claim to stand
python scripts/audit/audit_blinding.py --self-test
```
