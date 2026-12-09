#!/usr/bin/env bash
# The LeNet-5 key store (~/.hevm/vfhe-crs-plan-lenet5, built 2026-11-08 by
# results/lenet5_rotfix_20261108/run.sh) and the paper's LeNet-5 row belong to the TRAINED
# weights, which that run copied over the tracked untrained file. camera_ready_reruns.sh
# did not do the swap, so its rt_lenet phase compiled the untrained program, which needs
# region key region_56375590aa4e22e5 that the store does not have: a prover server
# aborted on "missing CRS" and all arms were REJECTed.
#
# This script
#   1. swaps the trained weights in NOW, so the comp and gpu phases of the still-running
#      driver (each re-traces and compiles) match the store;
#   2. waits for the driver and for the queued rt_nn retry (tmux reruns2) to finish;
#   3. reruns the LeNet-5 runtime ablation into $MAIN/rt_lenet_trained;
#   4. restores the tracked weights file on exit.
source "$HOME/hecate-env.sh"
set -uo pipefail
HECATE="${HECATE:-$HOME/v-hecate-compiler}"; export HECATE
cd "$HECATE" || exit 1
MAIN="${MAIN:-$HECATE/results/camera_ready_20261204_235511}"
WEIGHTS=examples/data/leNet5sq8_square_avgpool_model
TRAINED=examples/data/leNet5sq8_square_avgpool_trained_seed1_model
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$MAIN/driver.log"; }

[ -s "$TRAINED" ] || { say "lenet_trained: missing $TRAINED"; exit 1; }
BACKUP="$MAIN/tracked_lenet_weights"
[ -e "$BACKUP" ] || cp -p "$WEIGHTS" "$BACKUP"
trap 'cp -p "$BACKUP" "$WEIGHTS"; say "lenet_trained: tracked weights restored"' EXIT
trap 'exit 130' INT TERM HUP
cp "$TRAINED" "$WEIGHTS"
say "lenet_trained: trained LeNet-5 weights swapped in (phases that compile after this line use them)"

until grep -q 'all phases done' "$MAIN/driver.log"; do sleep 300; done
until grep -q 'rt_nn_retry: \(exit\|could not\)' "$MAIN/driver.log"; do sleep 300; done

say "=== rt_lenet_trained: start"
t0=$(date +%s)
env HECATE="$HECATE" WORKLOAD=lenet5 OUT="$MAIN/rt_lenet_trained" \
  bash reproductions/runtime_ablation.sh > "$MAIN/rt_lenet_trained.term" 2>&1; rc=$?
say "=== rt_lenet_trained: exit $rc after $(( ($(date +%s) - t0) / 60 )) min"
{ echo; echo "################ rt_lenet_trained (exit $rc, $(date '+%F %T'))"
  tail -60 "$MAIN/rt_lenet_trained.term"; } >> "$MAIN/SUMMARY.txt"
