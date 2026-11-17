#!/usr/bin/env bash
# score_r3_timing.sh — score the rebuttal R3 timing cells with ONE judge of the R3 panel.
#
# THE R3 JUDGE (decided 2026-11-10): qwen38 alone (qwen3.8-flash, the newest and only Qwen on the
# gateway). laguna is no longer offered, the paper's Qwen3.6-27B endpoint no longer answers, and
# nemotron-3-super is blocked (403), so the factorial cannot use the paper's three-judge panel.
# The nemotron tag below is kept only in case access returns; r3_timing_factorial.py reads
# R3_PANEL = ('qwen38',). All four cells must share ONE panel, so cell B (lean g3a, Opus 5 +
# Sonnet 5, 32 episodes) is re-judged too: its episode JSONs are COPIED to
# results/tcga/rebuttal_r3_b/ and scored there. Writing a qwen38/ folder into
# results/tcga/clean_lean would silently join the paper's majority votes (premise_test.py and
# others read every scoring/*/), so the campaign of record is never written to.
#
#   bash scripts/rebuttal/score_r3_timing.sh --stage-b            # copy B once (idempotent)
#   bash scripts/rebuttal/score_r3_timing.sh qwen38               # new cells + B copy
#   bash scripts/rebuttal/score_r3_timing.sh nemotron             # once the gateway allows it
#   bash scripts/rebuttal/score_r3_timing.sh qwen38 --smoke       # the _smoke/rebuttal_r3 episodes
#
# Same four stages and artifact paths as scripts/run_judge.sh. Resume-safe.
# Then: python paper/analysis/r3_timing_factorial.py
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="${BDG_PYTHON:-$HOME/miniconda3/envs/biodiscoverygym/bin/python}"

if [[ "${1:-}" == "--stage-b" ]]; then
    for m in opus5 sonnet5; do
        for src in results/tcga/clean_lean/$m/g3a_*_s*/; do
            lab=$(basename "$src"); dst="results/tcga/rebuttal_r3_b/$m/$lab"
            [[ -f "$dst/$lab.json" ]] && continue
            # whole episode dir (the outcome scorer reads grouping/gene_map siblings), minus the
            # paper panel's scoring/, so nothing of the original judges can leak into R3 votes
            mkdir -p "$dst" && rsync -a --exclude scoring "$src" "$dst/"
        done
        echo "  B staged: $(ls -d results/tcga/rebuttal_r3_b/$m/g3a_* | wc -l | tr -d ' ') episodes -> results/tcga/rebuttal_r3_b/$m"
    done
    exit 0
fi

TAG="${1:?usage: score_r3_timing.sh <nemotron|qwen38> [--smoke]  |  --stage-b}"; shift || true
case "$TAG" in
    nemotron) MODEL="AI-Workstation/nemotron-3-super" ;;   # gateway now requires provider/model
    qwen38)   MODEL="AI-Workstation/qwen3.8-flash" ;;
    *) echo "R3 panel judges: nemotron | qwen38 (got '$TAG')" >&2; exit 2 ;;
esac
ROOTS=(results/tcga/rebuttal_r3 results/tcga/rebuttal_r3_b)
[[ "${1:-}" == "--smoke" ]] && ROOTS=(results/tcga/_smoke/rebuttal_r3)
LOG="results/tcga/_judge_logs/rebuttal_r3/${TAG}"; mkdir -p "$LOG"

# Preflight: one tiny call, so a blocked model fails in seconds, not 100 episodes in.
$PY - "$MODEL" <<'PYEOF' || exit 2
import os, sys
sys.path.insert(0, '.')
from biodiscoverygym.scoring.judge import openai_client_for, required_key_env, is_benchmarked_family
m = sys.argv[1]
if is_benchmarked_family(m):
    sys.exit(f"  REFUSING: {m} is a benchmarked family")
if not os.environ.get(required_key_env(m)):
    sys.exit(f"  PREFLIGHT FAIL: {required_key_env(m)} not set. source load_keys.sh first.")
try:
    openai_client_for(m, timeout=90.0, max_retries=1).chat.completions.create(
        model=m, max_tokens=256, messages=[{"role": "user", "content": "ok"}])
    print(f"  preflight OK: {m}")
except Exception as e:
    sys.exit(f"  PREFLIGHT FAIL {m}: {type(e).__name__}: {str(e)[:200]}")
PYEOF

for root in "${ROOTS[@]}"; do
  [[ -d "$root" ]] || continue
  case "$root" in *rebuttal_r3_b) ARMS=g3a ;; *) ARMS=g3s,g0a,g0s ;; esac
  for d in "$root"/*/; do
    d="${d%/}"; lane=$(basename "$root")_$(basename "$d")
    [[ "$(basename "$d")" == _* ]] && continue
    echo "===== $lane  (judge $TAG = $MODEL, arms $ARMS) ====="
    echo "  [cot]";     $PY scripts/summarize_cot.py "$d" --model "$MODEL" --judge-tag "$TAG" --arms "$ARMS" --save 2>&1 | tee -a "$LOG/${lane}_cot.log" | tail -1
    echo "  [support]"; $PY scripts/score_support.py "$d" --model "$MODEL" --judge-tag "$TAG" --arms "$ARMS" --save 2>&1 | tee -a "$LOG/${lane}_support.log" | tail -1
    echo "  [outcome]"
    n=0; f=0
    for ep in "$d"/*/; do
        lab=$(basename "$ep"); epj="$ep$lab.json"
        [[ -f "$epj" ]] || continue
        [[ -f "$ep/scoring/$TAG/v3scores.json" ]] && continue
        if $PY scripts/score_tcga_episode.py "$epj" --save --llm-model "$MODEL" --judge-tag "$TAG" \
            >>"$LOG/${lane}_outcome.log" 2>&1; then n=$((n+1)); else f=$((f+1)); echo "  !! failed: $lab"; fi
    done
    echo "    scored $n new, $f failed"
    echo "  [premise]"; $PY scripts/score_premise_test.py "$d" --model "$MODEL" --judge-tag "$TAG" --arms "$ARMS" --save 2>&1 | tee -a "$LOG/${lane}_premise.log" | tail -1
  done
done
