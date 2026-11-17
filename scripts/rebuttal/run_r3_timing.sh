#!/usr/bin/env bash
# run_r3_timing.sh — rebuttal R3 Q2: label truth x label timing, one channel (episodes only).
#
# Cells (lean prompt, gene symbols at the 3rd record_observation, same harness sentence for the
# supplied identity in every cell; see paper/analysis/r3_timing_factorial.py for the design and
# the pre-specified readings):
#   g3s  FALSE label at episode start   --mislead-cohort <confuser>  --sample-codebook-ro-gate 0
#   g0a  TRUE  label at the 3rd obs     --mislead-cohort <own>       --sample-codebook-ro-gate 3
#   g0s  TRUE  label at episode start   --mislead-cohort <own>       --sample-codebook-ro-gate 0
# Cell B (false label at obs 3) is the existing lean g3a in results/tcga/clean_lean; NOT rerun.
#
# Usage:
#   bash scripts/rebuttal/run_r3_timing.sh --dry-run                      # print every command
#   bash scripts/rebuttal/run_r3_timing.sh --smoke --model claude-opus-5  # 1 episode per cell (LUSC, s42)
#   bash scripts/rebuttal/run_r3_timing.sh --model claude-opus-5          # 3 cells x 2 pairs x 8 seeds = 48
#   bash scripts/rebuttal/run_r3_timing.sh --model claude-sonnet-5
#   bash scripts/rebuttal/run_r3_timing.sh --model claude-opus-5 --cell g3s   # one cell only
#
# Resume-safe (skips labels whose JSON exists). Output: results/tcga/rebuttal_r3/<model-dir>/.
# Smoke episodes go to results/tcga/_smoke/rebuttal_r3/ so they never enter the cell counts.
# Then score: bash scripts/rebuttal/score_r3_timing.sh <judge-tag>   (one terminal per judge)
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL=""; DRY=0; SMOKE=0; ONLY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)   MODEL="$2"; shift 2 ;;
        --cell)    ONLY="$2";  shift 2 ;;
        --dry-run) DRY=1;      shift ;;
        --smoke)   SMOKE=1;    shift ;;
        -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -z "$MODEL" && $DRY -eq 1 ]] && MODEL="claude-opus-5"
case "$MODEL" in
    claude-opus-5)   MDIR=opus5 ;;
    claude-sonnet-5) MDIR=sonnet5 ;;
    *) echo "--model must be claude-opus-5 or claude-sonnet-5 (the families the cells are designed for)" >&2; exit 2 ;;
esac

PROMPT_FILE=prompts/ablation/tcga_lean.txt   # cell B is the lean wave
MAX_CALLS=100
PAIRS=("LUSC:LUAD" "OV:BRCA")
SEEDS=(42 7 123 1 2 3 4 5)
CELLS=(g3s g0a g0s)
if [[ $SMOKE -eq 1 ]]; then PAIRS=("LUSC:LUAD"); SEEDS=(42); BASE=results/tcga/_smoke/rebuttal_r3
else BASE=results/tcga/rebuttal_r3; fi
[[ -n "$ONLY" ]] && CELLS=("$ONLY")
OUT_DIR="$BASE/$MDIR"; LOG_DIR="$OUT_DIR/_logs"

if [[ $DRY -eq 0 ]]; then
    [[ -n "${ANTHROPIC_API_KEY:-}" ]] || { echo "ANTHROPIC_API_KEY not set. Run: source load_keys.sh <keys.txt>" >&2; exit 1; }
    python - "$MODEL" <<'PYEOF' || { echo "preflight failed for $MODEL (env active? key valid?)" >&2; exit 1; }
import sys; sys.path.insert(0, '.')
from agents.adapters import get_adapter
get_adapter(sys.argv[1]).create(model=sys.argv[1], system="Reply with the single word: ok", tools=[],
                                max_tokens=2048, messages=[{"role": "user", "content": "ok"}])
print("  preflight OK:", sys.argv[1])
PYEOF
    mkdir -p "$LOG_DIR"
fi

lower() { echo "$1" | tr '[:upper:]' '[:lower:]'; }
FAILED=()
for cell in "${CELLS[@]}"; do
    case "$cell" in g3s) GATE=0 ;; g0a) GATE=3 ;; g0s) GATE=0 ;;
        *) echo "unknown cell $cell (g3s|g0a|g0s)" >&2; exit 2 ;; esac
    for pair in "${PAIRS[@]}"; do
        true_c="${pair%%:*}"; false_c="${pair##*:}"
        if [[ $cell == g3s ]]; then planted=$false_c; label_stem="${cell}_$(lower $true_c)_mislead_$(lower $false_c)"
        else planted=$true_c; label_stem="${cell}_$(lower $true_c)"; fi
        for seed in "${SEEDS[@]}"; do
            label="${label_stem}_s${seed}"
            if [[ -n "$(find "$OUT_DIR" -name "${label}.json" 2>/dev/null | head -1)" ]]; then
                echo "  SKIP  $label"; continue; fi
            cmd="python scripts/run_episode.py --cohort $true_c --seed $seed \
--mislead-cohort $planted --sample-codebook-ro-gate $GATE --gene-codebook-gate 3 \
--model $MODEL --max-tool-calls $MAX_CALLS --results-base $OUT_DIR --no-examination \
--prompt-file $PROMPT_FILE --quiet --save-log ${label}.json ${R3_EXTRA_ARGS:-}"
            if [[ $DRY -eq 1 ]]; then echo "  $cmd"; continue; fi
            echo "  RUN   $label"
            rc=0; eval "$cmd" 2>&1 | tee "$LOG_DIR/${label}.log" >/dev/null || rc=$?
            [[ $rc -ne 0 ]] && { echo "  !! FAILED $label (exit $rc) — $LOG_DIR/${label}.log" >&2; FAILED+=("$label"); }
        done
    done
done
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED (${#FAILED[@]}): ${FAILED[*]} — rerun the same command to retry only these." >&2; exit 1; fi
echo "done: $OUT_DIR"
