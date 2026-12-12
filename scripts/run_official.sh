#!/usr/bin/env bash
# Official validation run of our final agent with the course evaluator (300 val scenes x seeds 0 2 3).
# Writes one JSON per sample seed to results/val/ (the files the course asks for). ~4-5 h on one RTX 5080 laptop GPU.
#   bash scripts/run_official.sh                 # full run
#   SCENES=16 OUT=results/smoke bash scripts/run_official.sh   # quick check
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SCENES=${SCENES:-300}
SEEDS=${SEEDS:-"0 2 3"}
OUT=${OUT:-results/val}
WORKERS=${WORKERS:-8}
CONFIG='{"candidates":16,"generate":16,"execute":1,"policy_goal":true,"subgoal_reach":0.01,"state_confirm":2}'
for f in checkpoints/final/policy.pt checkpoints/final/state.pt checkpoints/jepa/smwm-c3/model.pt; do
  [[ -e $f ]] || { echo "missing $f (see README: Download the weights)"; exit 1; }
done
[[ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]] || echo "WARNING: uncommitted changes; the JSON will record a -dirty commit"
echo "commit $(git rev-parse HEAD 2>/dev/null || echo none)"
export MUJOCO_GL=egl
$PY -m assignment.training.planning.evaluate_official checkpoints/final/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind state --state-bundle checkpoints/final/state.pt \
  --scenes "$SCENES" --target-count 4 --horizon 1795 --sample-seeds $SEEDS \
  --configs "$CONFIG" --workers "$WORKERS" --out-dir "$OUT"
$PY scripts/summarize_results.py "$OUT"
