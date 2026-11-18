# Archive: what v2 left behind

The `v2` branch is the post-ICLR harness. Everything that produced the ICLR 2027 revision is frozen at the
git tag **`iclr2027-revision`** (commit `309f96f`, 2026-11-17): harness, scorers, judge stack, rebuttal
launchers, and `paper/` (analysis + figure code).

Get any archived file back with:

```bash
git show iclr2027-revision:scripts/support_judge.py          # print one file
git restore --source=iclr2027-revision scripts/support_judge.py   # bring it back into the tree
```

## Reproducing the paper

`paper/` is still tracked on `v2`, but 24 of its scripts import or call scripts listed below, so run paper
analysis from a worktree of the tag, not from `v2`:

```bash
git worktree add ../BioDiscovery-iclr2027 iclr2027-revision
cd ../BioDiscovery-iclr2027
ln -s ../BioDiscovery/data data; ln -s ../BioDiscovery/results results; ln -s ../BioDiscovery/manuscript manuscript
```

`prompts/ablation/` (the lean prompt) was never committed on purpose (local-only); it is on disk in the main
checkout only.

## Removed in v2, and why

| path | why |
|---|---|
| `scripts/support_judge.py`, `score_support.py`, `run_support_probes.py`, `support_probes.json` | D1/D2/D3 strategy + support judge. Its provenance labels (explore/exploit, `recall_type`) did not survive human audit (κ ≈ 0.05); v2 measures provenance from harness-recorded visibility instead |
| `scripts/panel_judges.py`, `panel_data.py`, `panel_status.py`, `audit_panel.py`, `run_judge.sh`, `remove_stale_judges.py`, `check_judge_integrity.py`, `check_judge_symmetry.py` | three-judge panel machinery for the above |
| `scripts/score_premise_test.py` | premise-test judge (G3 label handling) |
| `scripts/extract_cot.py`, `summarize_cot.py`, `cot_deepdive.py`, `cot_flow.py` | regex/LLM distillation of the reasoning text; replaced by the v2 event log |
| `scripts/audit_integrity.py` | audited errored gates in the old judge outputs; v2 scorer is to fail closed instead |
| `scripts/explore_exploit.py`, `reveal_mechanism.py`, `scaffold_outcome.py`, `shortcut_analysis.py`, `cluster_intervals.py` | ICLR analyses (copies live in `paper/analysis`) |
| `scripts/gen_*_report.py`, `svg_charts.py` | HTML report generators for the ICLR runs |
| `scripts/score_run.sh` | wrapper for outcome + support tracks; use `score_all_tcga.sh` |
| `scripts/smoke_ladder.sh`, `diagnose_anthropic.py`, `migrate_episode_layout.py` | one-off campaign/debug tools |
| `scripts/rebuttal/`, `tests/test_r3_timing_cells.py` | R3 timing-factorial launcher, scorer, test |
| `scripts/archive/`, `prompts/archive/`, `prompts/examination/archive/` | already archived before v2 |
| `prompts/agent_system.txt` | SGH-OS-era prompt; TCGA runs use `agent_system_tcga.txt` |
| `agents/claude_agent_target.py`, `biodiscoverygym/executor_target.py`, `biodiscoverygym/phases/`, `biodiscoverygym/examination/lihc.py` | Task B (target discovery), dormant. `tools/pcst.py` and `tools/opentargets.py` stay: the Task A agent is offered them |
| `tests/test_m0_milestone.py` | already broken (imported a module removed long ago) |
| `scripts/runs_config.py` | ICLR run directories for `paper/analysis` only (removed 2026-11-18; paper runs from the tag) |

## Scripts moved (2026-11-18)

`scripts/` is grouped by job: `run/`, `audit/`, `score/`, `judge/`, `report/`, `data/` (with `download/`),
`tools/`; `judges_config.py` moved to `biodiscoverygym/scoring/`. Paths in this file's tables and in
`paper/` refer to the old flat layout, which is what the tag contains.

## Data

`results/tcga/` (ICLR episodes) and `data/` are git-ignored and untouched. v2 writes to `results/v2/`.
