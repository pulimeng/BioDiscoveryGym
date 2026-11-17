# Scripts (v2)

`scripts/` is production only: running episodes, outcome scoring, data building, and the blinding gate.
Everything from the ICLR 2027 process-judge stack (support judge, judge panel, premise-test judge, CoT/regex
distillers, report generators, rebuttal launchers) is archived at the git tag `iclr2027-revision`; see
`ARCHIVE.md` at the repo root.

Anything that spends API credit is marked **$**. The PI runs those, not an assistant.

## Gate: run before trusting a run

| script | asserts | exit |
|---|---|---|
| `audit_blinding.py` | nothing the harness showed the agent reveals the cohort identity | 1 on any hit |
| `g3_exposure.py` | false-label disclosure actually reached the agent (`check_disclosure`); imported by `audit_blinding.py` | |

```bash
python scripts/audit_blinding.py <run_dir>      # must exit 0 for a blinding claim to stand
```

`audit_blinding.py` is arm-aware: G0 discloses the true cohort and G3 a false one by design, so cohort
checks are suppressed there; plumbing checks (episode label, results path, arm token, arm+seed, the word
`mislead`) apply to every arm.

## Running episodes  **$**

| script | |
|---|---|
| `run_episode.py` | a single episode; output defaults to `results/v2/` |
| `run_tcga.sh` | a full run directory under `results/v2/<tag>` |
| `perturb_lihc.py` | builds the perturbed LIHC files used by `run_episode.py --perturb` |

New episodes go to `results/v2/`. The ICLR episodes in `results/tcga/` were produced by the old harness
and are not comparable with v2 output.

## Outcome scoring  **$**

| script | |
|---|---|
| `score_tcga_episode.py` | one episode |
| `score_all_tcga.sh` | a run directory, resume-safe, `--rescore` to overwrite |
| `judges_config.py` | judge routing and score-file names |

Both scorers refuse to write a score file if any LLM judge errored and exit non-zero, since a failed judge
returns `0.0`, which looks the same as a real zero.

## Data

| script | |
|---|---|
| `process_tcga.py` | builds the TCGA cohort files under `data/` |
| `download/`, `download_all.sh` | source downloads |

## Utilities

| script | |
|---|---|
| `episode_resources.py` | tokens, turns and timing per episode (no prices) |
| `list_models.py` | lists models available to the configured keys |
| `runs_config.py` | the ICLR run directories, read by `paper/analysis` |
