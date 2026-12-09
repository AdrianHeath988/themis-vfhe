#!/usr/bin/env bash
# Verification-key size per workload ("Its verification keys total ..." in the evaluation).
# Read-only side watcher for the ioprof phase of camera_ready_final_tables.sh; start it in a
# second terminal once that phase is running:
#
#   bash reproductions/used_vk_watch.sh
#
# As soon as a workload of the profiling pass starts verifying (its proofs are written and
# its key store is complete), record the verifier-key bytes of the keys its proofs loaded,
# and a name/size listing of every .vk in the store. Waiting for the workload's summary.txt
# loses the race: overnight.sh clears the store about 5 s after writing it.
# Output: $IOP/<name>/used_vk.txt, used_keys.list, store_vk.list. Exits when the phase has
# written io_summary.txt.
# In the 2026-12-06 run the watcher started after the 2-layer NN store was cleared (that row
# comes from final_atapoor/resources.txt, where store = used keys), and its first version
# lost the race on LR inference, which therefore has no recorded figure.
HECATE="${HECATE:-$HOME/v-hecate-compiler}"
IOP="${IOP:-$HECATE/results/camera_ready_20261204_235511/final_ioprof}"
while :; do
  for d in "$IOP"/*/; do
    ls "$d"/verify*.log >/dev/null 2>&1 && [ ! -e "$d/used_vk.txt" ] || continue
    tr '\r' '\n' < "$d/prove.log" | grep -oE "$HOME/\.hevm/vfhe-crs-plan-[^/ ]+/[^ ]+\.crs" | sort -u > "$d/used_keys.list"
    store=$(head -1 "$d/used_keys.list" | grep -oE "^$HOME/\.hevm/vfhe-crs-plan-[^/]+")
    [ -n "$store" ] && find "$store" -name '*.vk' -printf '%f %s\n' | sort > "$d/store_vk.list"
    n=0; vk=0; crs=0; miss=0
    while read -r f; do
      if [ -e "${f%.crs}.vk" ]; then
        n=$((n+1)); vk=$((vk + $(stat -c %s "${f%.crs}.vk"))); crs=$((crs + $(stat -c %s "$f")))
      else miss=$((miss+1)); fi
    done < "$d/used_keys.list"
    echo "used keys $n  vk bytes $vk  crs bytes $crs  missing $miss  ($(date '+%F %T'))" > "$d/used_vk.txt"
  done
  [ -e "$IOP/io_summary.txt" ] && break
  sleep 5
done
