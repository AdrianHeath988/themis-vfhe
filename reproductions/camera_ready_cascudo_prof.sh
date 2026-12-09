#!/usr/bin/env bash
# Profiled Cascudo run: the "comparable part" of the Cascudo table without CPU-to-GPU copies.
# Only the profiling build (HECATE_CUDA_PROF=1) measures the copies, so this repeats
# cascudo.sh on 8 GPUs and then prove+verify on 1 GPU from the same setup, both profiled.
# The other rows of the table stay from the unprofiled final_cascudo{,_1gpu} runs of
# camera_ready_final_tables.sh.
#
#   tmux new -s cascudo_prof2 'bash reproductions/camera_ready_cascudo_prof.sh'
#
# On 2026-12-07 this was typed as an inline tmux command, not run from this file; the file
# is that command. The first attempt had no ~/hecate-env.sh and failed at the link step
# (no LIBRARY_PATH), hence the source line below; the second attempt logged "restart with
# hecate-env.sh" where this file logs "start". camera_ready_bootstrap_retry.sh waits for the
# tmux session named above to end.
# Afterwards: python3 reproductions/cascudo_comparable.py "$MAIN"
source "$HOME/hecate-env.sh"
set -uo pipefail
HECATE="${HECATE:-$HOME/v-hecate-compiler}"; export HECATE
cd "$HECATE" || exit 1
MAIN="${MAIN:-$HECATE/results/camera_ready_20261204_235511}"
DRV="$MAIN/driver.log"
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" >> "$DRV"; }

say "=== final_cascudo_prof: start"
HECATE_CUDA_PROF=1 WIPE=1 OUT="$MAIN/final_cascudo_prof" \
  bash reproductions/cascudo.sh > "$MAIN/final_cascudo_prof.term" 2>&1 \
&& HECATE_CUDA_PROF=1 GPUS=1 SETUP_FROM="$MAIN/final_cascudo_prof" OUT="$MAIN/final_cascudo_prof_1gpu" \
  bash reproductions/cascudo.sh > "$MAIN/final_cascudo_prof_1gpu.term" 2>&1
rc=$?
say "=== final_cascudo_prof: exit $rc"
exit $rc
