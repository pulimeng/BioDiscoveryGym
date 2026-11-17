# paper/ — analysis, figures and reports for the manuscripts

Everything here reads finished episodes under `results/` (via `scripts/runs_config.py` and
`scripts/panel_data.py`) and writes to `manuscript/figures/*.json`, `manuscript/*/figs/` or
`analysis/`. Nothing here runs an agent, calls a judge, or scores an episode — that is
`scripts/` (production: `run_*`, `score_*`, judges, data builders, audits).

| folder | what | typical call |
|---|---|---|
| `analysis/` | the numbers the paper cites, one script per question; each writes its JSON to `manuscript/figures/` | `python paper/analysis/explore_exploit.py` |
| `figures/` | figure generators for the ICLR drafts; `figstyle.py` is the shared publication style (v2, 2026-09-11) | `BDG_RUNS=clean BDG_FIGDIR=manuscript/iclr2026_method/figs python paper/figures/make_fig_blind.py` |
| `reports/` | HTML/Markdown report generators (manuscript, ablation, CoT, cost, ladder, summary) | `python paper/reports/gen_manuscript_report.py` |

Every script starts with `import _paths`, which puts `scripts/` and the three folders above on
`sys.path`, so the shared loaders stay in `scripts/` and siblings import each other by bare name.
Run from the repo root. Use the project env (`~/miniconda3/envs/biodiscoverygym`) — the system
python has no matplotlib.

Figure ownership (method draft): `make_fig_blind.py` → Fig 2; `make_fig2_channel.py` → Fig 3 and
`figA_decisions`; `make_fig3_scaffold.py` → Fig 4; `make_fig5_premise.py` → Fig 5;
`make_method_appendix_figs.py` → `fig3_scaffold`, `fig5_validity`, `fig6_arbitration`;
`make_fig1_protocol.py` → Fig 1. `make_paper_figs.py` / `make_gai_figs.py` draw the older
`iclr2026_gai` draft's figures in its own style and should not be pointed at the method figs dir.
