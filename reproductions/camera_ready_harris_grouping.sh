#!/usr/bin/env bash
# Harris with and without region grouping (the Harris sentence of the compiler-ablation
# paragraph), on the final code: compiler_ablation.sh on Harris, arms full and nogroup.
# The LeNet-5 ablation (camera_ready_reruns.sh, phase comp) cannot show grouping, because
# its plan is the same with and without it.
#
#   tmux new -s harris_comp 'bash reproductions/camera_ready_harris_grouping.sh'
#
# Starts from an empty Harris key store, so it needs 6 TB free; about 3 h on 8 GPUs.
# Step 7 of the camera-ready pass (the order is in the header of camera_ready_reruns.sh).
source "$HOME/hecate-env.sh"
set -uo pipefail
HECATE="${HECATE:-$HOME/v-hecate-compiler}"; export HECATE
cd "$HECATE" || exit 1
MAIN="${MAIN:-$HECATE/results/camera_ready_20261204_235511}"
SUM="$MAIN/SUMMARY.txt"; DRV="$MAIN/driver.log"; OUT="$MAIN/harris_comp"
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$DRV"; }

say "=== harris_comp: start (arms full nogroup; commit $(git rev-parse --short HEAD))"
t0=$(date +%s)
env WORKLOAD=harris ARMS="full nogroup" OUT="$OUT" \
  bash reproductions/compiler_ablation.sh > "$MAIN/harris_comp.term" 2>&1; rc=$?
# A region key built by two GPU servers at once leaves a .vk and .crs from different setups
# and a REJECT ("Decryption Corruption"); count such keys per arm.
dups=0
for k in "$OUT"/*/keygen.log; do
  [ -e "$k" ] && dups=$((dups + $(grep -o 'region MISS [^ ]*' "$k" | sort | uniq -d | wc -l)))
done
say "=== harris_comp: exit $rc after $(( ($(date +%s) - t0) / 60 )) min; keys built twice: $dups"
{ echo; echo "################ harris_comp  (exit $rc, keys built twice: $dups, commit $(git rev-parse --short HEAD), $(date '+%F %T'))"
  tail -40 "$MAIN/harris_comp.term"; } >> "$SUM"
exit $rc
