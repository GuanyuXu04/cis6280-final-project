#!/usr/bin/env bash
# Held-out evaluation of the frozen agent. Pass the scene arguments from the course's posted command, e.g.
#   bash scripts/run_heldout.sh --split SPLIT --start-seed N --scenes 100
# Do not pass --kind, --goals, --configs or --sample-seeds: our agent ignores goal images, and the config and
# seeds (0 2 3) are fixed here. Writes one JSON per seed to results/heldout/ (~1.5 h). Run on AC power.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-results/heldout}
CONFIG='{"candidates":16,"generate":16,"execute":1,"policy_goal":true,"subgoal_reach":0.01,"state_confirm":2}'
[[ $# -gt 0 ]] || { echo "usage: bash scripts/run_heldout.sh <scene arguments from the course's command>"; exit 2; }
for f in checkpoints/final/policy.pt checkpoints/final/state.pt checkpoints/jepa/smwm-c3/model.pt; do
  [[ -e $f ]] || { echo "missing $f (see README: Download the weights)"; exit 1; }
done
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "ERROR: tracked files changed since the frozen commit:"; git status --short --untracked-files=no; exit 1
fi
echo "frozen commit: $(git rev-parse HEAD)  (must equal the SHA submitted on Dec 14)"
for ac in /sys/class/power_supply/A*/online; do
  [[ -r $ac && $(cat "$ac") == 1 ]] || echo "WARNING: not on AC power ($ac); plug in before a 1.5 h run"
done
export MUJOCO_GL=egl
$PY -m assignment.training.planning.evaluate_official checkpoints/final/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind state --state-bundle checkpoints/final/state.pt \
  --target-count 4 --horizon 1795 --sample-seeds 0 2 3 --configs "$CONFIG" --workers "${WORKERS:-8}" \
  --out-dir "$OUT" "$@" &
pid=$!
sleep 120
clock=$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1)
if (( clock < 1000 )); then
  echo "WARNING: GPU core clock is ${clock} MHz under load (stuck-clock boot). Stop (Ctrl-C), reboot, run again."
fi
wait $pid
$PY scripts/summarize_results.py "$OUT"
echo "Upload the JSON files in $OUT to Canvas (Held-Out Results)."
