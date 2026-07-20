#!/usr/bin/env bash
# Reproduce the ablation: baseline (no reuse incentive) vs reuse (novelty cost),
# three seeds each. Runs the two conditions of a seed concurrently, seeds in
# sequence, so at most two simulations share the API at once.
#
#   PYTHONNOUSERSITE=1 PYTHONPATH=src:.deps bash experiments/run_ablation.sh
#
set -u
SEEDS=(701 702 703)
LOGDIR="${LOGDIR:-experiments/logs}"
mkdir -p "$LOGDIR"

run() {  # config, seed
  python3 -m langsim run --config "experiments/$1.json" --seed "$2" \
    > "$LOGDIR/$1-$2.log" 2>&1
}

for seed in "${SEEDS[@]}"; do
  echo "seed $seed: launching baseline and reuse"
  run baseline "$seed" &
  pid_a=$!
  run reuse "$seed" &
  pid_b=$!
  wait "$pid_a" "$pid_b"
  echo "seed $seed: both conditions complete"
done
echo "ablation complete"
