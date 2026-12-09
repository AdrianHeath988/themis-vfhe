#!/usr/bin/env bash
# Camera-ready, part 2: every remaining paper number that is not yet from the final commit.
# Runs after camera_ready_reruns.sh (tmux reruns), camera_ready_rt_nn_retry.sh (reruns2) and
# camera_ready_lenet_trained.sh (reruns3) have finished; all of them share $MAIN.
#
#   tmux new -s reruns4 'bash reproductions/camera_ready_final_tables.sh'
#
# Phases, in order (a failed phase is recorded and the next still runs):
#   cascudo      Cascudo et al. comparison: full run on 8 GPUs, then prove+verify on 1 GPU from the same setup.
#   atapoor      2-layer NN, k0=5 (also the Atapoor et al. comparison).
#   rows         LR inference, Sobel, Harris, LR training.
#                DELETES the LeNet-5 key store (7.2 TB) for disk space, so it runs only if
#                    touch $MAIN/ALLOW_WIPE_LENET
#                exists when the phase is reached.
#   lenet5       LeNet-5 row with the trained weights; regenerates the store (~2.6 h).
#                Same gate (it follows the wipe).
#   ioprof       I/O breakdown table: the six workloads again under HECATE_CUDA_PROF
#                (reproductions/overnight.sh, about 10-12 h). Same gate.
#   bootstrap    ~15.5 h keygen + ~6.3 h proving, 13 TB. DELETES EVERY key store
#                under ~/.hevm first, so it runs only if
#                    touch $MAIN/ALLOW_BOOTSTRAP
#                exists when the phase is reached.
source "$HOME/hecate-env.sh"
set -uo pipefail
HECATE="${HECATE:-$HOME/v-hecate-compiler}"; export HECATE
cd "$HECATE" || exit 1
MAIN="${MAIN:-$HECATE/results/camera_ready_20261204_235511}"
SUM="$MAIN/SUMMARY.txt"; DRV="$MAIN/driver.log"
WEIGHTS=examples/data/leNet5sq8_square_avgpool_model
TRAINED=examples/data/leNet5sq8_square_avgpool_trained_seed1_model
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$DRV"; }
others_cores() {
  ps -eo user,pcpu --no-headers | awk -v me="$USER" '$1!=me {s+=$2} END{printf "%.0f", s/100}'
}
run_phase() {  # run_phase <name> <command...>
  local name=$1; shift
  say "=== $name: start (others: $(others_cores) cores)"
  local t0; t0=$(date +%s)
  "$@" > "$MAIN/$name.term" 2>&1; local rc=$?
  say "=== $name: exit $rc after $(( ($(date +%s) - t0) / 60 )) min (others at end: $(others_cores) cores)"
  { echo; echo "################ $name  (exit $rc, commit $(git rev-parse --short HEAD), $(date '+%F %T'))"
    tail -60 "$MAIN/$name.term"; } >> "$SUM"
  return $rc
}

# post_row <name> <out dir> <plan dir> <BENCH> <FUNC>: what the row scripts do not report
# (shepherd 3.3): proof and ciphertext bytes, verifier-key bytes, verifier peak memory.
# Must run before the row's key store is deleted and before the next row recompiles.
post_row() {
  local name=$1 out=$2 plan=$3 S="$HECATE/examples/optimized/dacapo/$4.30._hecate_$5.hevm"
  local mlir="$HECATE/examples/optimized/dacapo/$4.30.mlir" exp; exp=$(ls "$out"/*.expect 2>/dev/null | head -1)
  local f="$out/resources.txt"
  {
    echo "proof bytes        $(du -sb "$out/artifacts" 2>/dev/null | cut -f1)"
    echo "expect bytes       $(stat -c %s "$exp" 2>/dev/null)   ($exp: the ciphertexts the verifier pins)"
    echo "vk bytes (store)   $(find "$plan" -name '*.vk'  -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}')"
    echo "crs bytes (store)  $(find "$plan" -name '*.crs' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}')"
    echo "keys in store      $(find "$plan" -name '*.crs' 2>/dev/null | wc -l)"
  } > "$f"
  LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" OMP_NUM_THREADS=8 \
    /usr/bin/time -v "$HECATE/build/bin/verify" "$out/artifacts" "$S.sidecar.json" "$S.crs_plan.json" \
      "$mlir" "$plan" --expect "$exp" > "$out/verify_mem.log" 2>&1
  echo "verify peak RSS kB $(grep -oP 'Maximum resident set size \(kbytes\): \K[0-9]+' "$out/verify_mem.log")   (8 threads; verdict: $(grep -oE '^verify: (ACCEPT|REJECT)' "$out/verify_mem.log" | tail -1))" >> "$f"
  { echo "---- $name resources"; cat "$f"; } >> "$SUM"
  say "$name: resources recorded in $f"
}

until grep -q 'rt_lenet_trained: \(exit\|missing\)' "$DRV"; do sleep 300; done
# reruns3 restores the tracked weights in its EXIT trap, just after logging the line above.
until grep -q 'lenet_trained: tracked weights restored' "$DRV"; do sleep 30; done
say "final tables: start; commit $(git rev-parse --short HEAD)"
git status --short > "$MAIN/git_status_final_tables.txt"

run_phase final_cascudo env WIPE=1 OUT="$MAIN/final_cascudo" bash reproductions/cascudo.sh \
  && run_phase final_cascudo_1gpu env GPUS=1 SETUP_FROM="$MAIN/final_cascudo" \
       OUT="$MAIN/final_cascudo_1gpu" bash reproductions/cascudo.sh

run_phase final_atapoor env WIPE=1 OUT="$MAIN/final_atapoor" bash reproductions/atapoor.sh
post_row final_atapoor "$MAIN/final_atapoor" "$HOME/.hevm/vfhe-crs-plan-atapoor" Atapoor VFHENeuralNet

if [ -e "$MAIN/ALLOW_WIPE_LENET" ]; then
  say "rows: deleting the LeNet-5, 2-layer NN and Cascudo key stores"
  rm -rf "$HOME/.hevm/vfhe-crs-plan-lenet5" "$HOME/.hevm/vfhe-crs-plan-atapoor" \
         "$HOME/.hevm/vfhe-crs-plan-atapoor-k100" "$HOME/.hevm/vfhe-crs-plan-atapoor-rtabl" \
         "$HOME/.hevm/vfhe-crs-plan-cascudo"
  for w in LRInference:lrinference:zkOpenFHE:StandardLogRegInference SobelFilter:sobel:SobelFilter:SobelFilter \
           HarrisCorner:harris:HarrisCornerDetection:HarrisCornerDetection LRTraining:lrtraining:ZHE:ZHE; do
    IFS=: read -r s d b fn <<< "$w"
    run_phase "final_$d" env WIPE=1 OUT="$MAIN/final_$d" bash "reproductions/$s.sh"
    post_row "final_$d" "$MAIN/final_$d" "$HOME/.hevm/vfhe-crs-plan-$d" "$b" "$fn"
    rm -rf "$HOME/.hevm/vfhe-crs-plan-$d"
  done
  cp -p "$WEIGHTS" "$MAIN/tracked_lenet_weights.final"
  cp "$TRAINED" "$WEIGHTS"
  run_phase final_lenet5 env WIPE=1 OUT="$MAIN/final_lenet5" bash reproductions/LeNet5.sh
  post_row final_lenet5 "$MAIN/final_lenet5" "$HOME/.hevm/vfhe-crs-plan-lenet5" LeNetSq8 LeNetSq8
  cp -p "$MAIN/tracked_lenet_weights.final" "$WEIGHTS"

  # I/O profile (tab:io-breakdown): all six workloads again with CUDA copy timing and
  # nvidia-smi dmon sampling. reproductions/used_vk_watch.sh ran beside this phase (it
  # records each workload's verification-key bytes before the store is cleared). A separate
  # pass because profiling adds overhead the table rows must not carry. overnight.sh
  # clears the six leveled stores before each workload (LeNet-5's stays at the end, until
  # the bootstrap phase) and also records a plain-FHE baseline per workload.
  IOP="$MAIN/final_ioprof"; mkdir -p "$IOP"
  nvidia-smi dmon -s ut -d 2 -o DT > "$IOP/dmon.log" 2>&1 & DMON=$!
  run_phase final_ioprof env HECATE_CUDA_PROF=1 OUT="$IOP" bash reproductions/overnight.sh
  kill "$DMON" 2>/dev/null
  python3 reproductions/io_summary.py "$IOP" > "$IOP/io_summary.txt" 2>&1
  { echo "---- final_ioprof: % of GPU time (wall x 8); load = CRS read + pin"; cat "$IOP/io_summary.txt"; } >> "$SUM"
  say "final_ioprof: summary in $IOP/io_summary.txt"
else
  say "rows, lenet5: SKIPPED (no $MAIN/ALLOW_WIPE_LENET)"
  echo "################ rows, lenet5 SKIPPED (no ALLOW_WIPE_LENET)" >> "$SUM"
fi

if [ -e "$MAIN/ALLOW_BOOTSTRAP" ]; then
  say "bootstrap: deleting every key store under ~/.hevm"
  rm -rf "$HOME"/.hevm/vfhe-crs-plan-*
  run_phase final_bootstrap env WIPE=1 OUT="$MAIN/final_bootstrap" bash reproductions/bootstrap.sh
else
  say "bootstrap: SKIPPED (no $MAIN/ALLOW_BOOTSTRAP)"
  echo "################ bootstrap SKIPPED (no ALLOW_BOOTSTRAP)" >> "$SUM"
fi
say "final tables: done; summary: $SUM"
