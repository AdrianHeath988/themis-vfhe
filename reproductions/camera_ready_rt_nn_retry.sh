#!/usr/bin/env bash
# Retry of the rt_nn phase of camera_ready_reruns.sh.
#
# The first attempt (2026-12-05) proved fine but every arm was REJECTED: three proofs under
# region_0816ae7bd38d7b81__Q18_28 failed with "Decryption Corruption". keygen.log shows two
# GPU servers building that key at the same time and both writing it, so the .vk and .crs on
# disk came from different setups. The same double build happens for other keys (also in the
# k0=100 run, where it happened to leave consistent files).
#
# This retry generates the keys with ONE GPU server, so no key is built twice, then runs the
# same interleaved 3-rep ablation. It waits for the main rerun driver to finish first, because
# both rebuild build/ for a different chain.
#
# OUTCOME (2026-12-05): it never got past the preflight of runtime_ablation.sh (0.8 TB free,
# which asks for 1 TB), so the 2-layer NN runtime ablation has no result on this code. The
# paper's runtime ablation is LeNet-5 only.
source "$HOME/hecate-env.sh"
set -uo pipefail
HECATE="${HECATE:-$HOME/v-hecate-compiler}"; export HECATE
cd "$HECATE" || exit 1
MAIN="${MAIN:-$HECATE/results/camera_ready_20261204_235511}"
OUT="$MAIN/rt_nn_retry"; PLAN="$HOME/.hevm/vfhe-crs-plan-atapoor-rtabl"
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$MAIN/driver.log"; }

until grep -q 'all phases done' "$MAIN/driver.log"; do sleep 300; done
say "=== rt_nn_retry: start (single-server keygen)"
mkdir -p "$OUT"
sed -e 's/HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \\$/HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=1 \\/' \
    reproductions/runtime_ablation.sh > "$OUT/runtime_ablation_serialkeygen.sh"
[ "$(grep -c 'HECATE_PROVE_GPUS=1 ' "$OUT/runtime_ablation_serialkeygen.sh")" -eq 1 ] \
  || { say "rt_nn_retry: could not patch the keygen line"; exit 1; }
rm -rf "$PLAN"
t0=$(date +%s)
env HECATE="$HECATE" WORKLOAD=atapoor REPS=3 OUT="$OUT" PLAN="$PLAN" \
  bash "$OUT/runtime_ablation_serialkeygen.sh" > "$MAIN/rt_nn_retry.term" 2>&1; rc=$?
dups=$(grep -o 'region MISS [^ ]*' "$OUT/keygen.log" 2>/dev/null | sort | uniq -d | wc -l)
say "=== rt_nn_retry: exit $rc after $(( ($(date +%s) - t0) / 60 )) min; keys built twice: $dups"
{ echo; echo "################ rt_nn_retry (exit $rc, keys built twice: $dups, $(date '+%F %T'))"
  tail -60 "$MAIN/rt_nn_retry.term"; } >> "$MAIN/SUMMARY.txt"
