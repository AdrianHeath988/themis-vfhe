#!/usr/bin/env bash
# Camera-ready reruns: the measurements the paper still lacks on the current code.
#
#   tmux new -s reruns 'bash reproductions/camera_ready_reruns.sh'
#   PHASES="k100 rt_nn" bash reproductions/camera_ready_reruns.sh     # a subset
#
# Phases, in order (a failed phase is recorded and the next still runs):
#   k100     2-layer NN at k0=100. Own key store; wipes nothing else.
#   rt_nn    runtime ablation, 2-layer NN, 3 interleaved reps. Own key store.
#   rt_lenet runtime ablation, LeNet-5. Reuses ~/.hevm/vfhe-crs-plan-lenet5.
#   comp     compiler ablation, LeNet-5. Same store; bakes only missing keys.
#   gpu      GPU scaling 8/4/2/1, LeNet-5. Same store. ~10 h.
#   table4   LR inference, LR training, Sobel, Harris on the current code (their earlier
#            rows predate the rotate c_in[1] fix). Needs the disk the LeNet-5 store
#            holds, so it runs ONLY if $OUT/ALLOW_WIPE_LENET exists when it is reached:
#                touch <OUT>/ALLOW_WIPE_LENET
#            It then deletes the LeNet-5 store (7.2 TB, ~2.6 h to regenerate).
#
# The whole camera-ready pass, in the order it ran. All scripts share one output directory;
# give the later ones MAIN=<the OUT of this script>.
#   1. camera_ready_reruns.sh           k100, compiler ablation, GPU scaling. Its rt_nn and
#                                       rt_lenet phases were REJECTed (see 2 and 3) and its
#                                       table4 phase was skipped in favour of 4.
#   2. camera_ready_rt_nn_retry.sh      2-layer NN runtime ablation again. Stopped at the disk
#                                       preflight: no result, and not used in the paper.
#   3. camera_ready_lenet_trained.sh    LeNet-5 runtime ablation with the trained weights.
#                                       Started while 1 was still running; it swaps the
#                                       weights in for the comp and gpu phases too.
#   4. camera_ready_final_tables.sh     Cascudo, 2-layer NN, the four N=2^14 rows, LeNet-5,
#                                       I/O profile (used_vk_watch.sh beside it), bootstrap.
#   5. camera_ready_cascudo_prof.sh     profiled Cascudo run.
#   6. camera_ready_bootstrap_retry.sh  the bootstrap, after 4 stopped at its disk preflight.
#   7. camera_ready_harris_grouping.sh  Harris with and without region grouping.
# Numbers derived from the logs afterwards: io_summary.py (I/O table), cascudo_comparable.py
# (Cascudo comparable part), bootstrap_breakdown.py (bootstrap shares, speed-up, statistical
# term), resnet20_projection.py (ResNet-20 projection), lwe_security.sage.py and
# snark_lwe_security.sage.py (security table).
#
# The script first waits until nvidia-smi works: on 2026-12-04 the loaded kernel module
# (580.178) did not match the userspace library (580.196), which needs an admin to
# reload the driver or reboot.
source "$HOME/hecate-env.sh"
set -uo pipefail
HECATE="${HECATE:-$HOME/v-hecate-compiler}"; export HECATE
cd "$HECATE" || exit 1
OUT="${OUT:-$HECATE/results/camera_ready_$(date +%Y%m%d_%H%M%S)}"
PHASES="${PHASES:-k100 rt_nn rt_lenet comp gpu table4}"
mkdir -p "$OUT"
SUM="$OUT/SUMMARY.txt"; DRV="$OUT/driver.log"

say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$DRV"; }
# CPU use by other users, in cores: timings taken under load are not comparable.
others_cores() {
  ps -eo user,pcpu --no-headers | awk -v me="$USER" '$1!=me {s+=$2} END{printf "%.0f", s/100}'
}
gpus_busy() {  # compute processes on the GPUs that are not ours
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    [ -n "$p" ] && [ "$(ps -o user= -p "$p" 2>/dev/null)" != "$USER" ] && echo "$p"; done | wc -l
}

# run_phase <name> <summary-source-dir> <command...>
run_phase() {
  local name=$1 dir=$2; shift 2
  say "=== $name: start (others: $(others_cores) cores, foreign GPU procs: $(gpus_busy))"
  local t0; t0=$(date +%s)
  "$@" > "$OUT/$name.term" 2>&1; local rc=$?
  say "=== $name: exit $rc after $(( ($(date +%s) - t0) / 60 )) min (others at end: $(others_cores) cores)"
  {
    echo; echo "################ $name  (exit $rc, commit $(git rev-parse --short HEAD), $(date '+%F %T'))"
    echo "others' CPU at end: $(others_cores) cores; logs: $dir"
    # every reproduction prints its summary last; keep the tail of the terminal output
    tail -60 "$OUT/$name.term"
  } >> "$SUM"
  return $rc
}

say "camera-ready reruns -> $OUT; phases: $PHASES; commit $(git rev-parse --short HEAD)"
git status --short > "$OUT/git_status.txt"

# ---- wait for usable GPUs ----------------------------------------------------
n=0
until nvidia-smi -L > /dev/null 2>&1; do
  [ $((n % 60)) -eq 0 ] && say "waiting for GPUs: $(nvidia-smi 2>&1 | head -1)"
  n=$((n + 1)); sleep 60
done
say "GPUs ok: $(nvidia-smi -L | grep -c '^GPU') device(s)"

for ph in $PHASES; do
case "$ph" in
k100)
  # atapoor.sh hard-codes k0=5; run a k0=100 copy against its own key store.
  sed -e 's/ATAPOOR_K0=5/ATAPOOR_K0=100/' -e 's#benchmarks/Atapoor.py 5#benchmarks/Atapoor.py 100#' \
      -e 's/k0=5/k0=100/g' reproductions/atapoor.sh > "$OUT/atapoor_k100.sh"
  grep -q 'ATAPOOR_K0=100' "$OUT/atapoor_k100.sh" && grep -q 'Atapoor.py 100' "$OUT/atapoor_k100.sh" \
    || { say "k100: could not derive the k0=100 script"; continue; }
  run_phase k100 "$OUT/k100" env HECATE="$HECATE" WIPE=1 OUT="$OUT/k100" \
    PLAN="$HOME/.hevm/vfhe-crs-plan-atapoor-k100" bash "$OUT/atapoor_k100.sh"
  ;;
rt_nn)
  # ~/.hevm/vfhe-crs-plan-atapoor was last written by the N=2^12 experiments, so use a
  # fresh store for the k0=5 chain.
  rm -rf "$HOME/.hevm/vfhe-crs-plan-atapoor-rtabl"
  run_phase rt_nn "$OUT/rt_nn" env WORKLOAD=atapoor REPS=3 OUT="$OUT/rt_nn" \
    PLAN="$HOME/.hevm/vfhe-crs-plan-atapoor-rtabl" bash reproductions/runtime_ablation.sh
  ;;
rt_lenet)
  run_phase rt_lenet "$OUT/rt_lenet" env WORKLOAD=lenet5 OUT="$OUT/rt_lenet" \
    bash reproductions/runtime_ablation.sh
  ;;
comp)
  run_phase comp "$OUT/comp" env WORKLOAD=lenet5 OUT="$OUT/comp" \
    bash reproductions/compiler_ablation.sh
  ;;
gpu)
  run_phase gpu "$OUT/gpu" env OUT="$OUT/gpu" bash reproductions/gpu_ablation.sh
  ;;
table4)
  if [ ! -e "$OUT/ALLOW_WIPE_LENET" ]; then
    say "table4: SKIPPED. It must delete ~/.hevm/vfhe-crs-plan-lenet5 for disk space;"
    say "        to allow it: touch $OUT/ALLOW_WIPE_LENET and rerun with PHASES=table4 OUT=$OUT"
    echo "################ table4 SKIPPED (no ALLOW_WIPE_LENET)" >> "$SUM"
    continue
  fi
  say "table4: deleting the LeNet-5 key store and the two 2-layer NN stores of this run"
  rm -rf "$HOME/.hevm/vfhe-crs-plan-lenet5" "$HOME/.hevm/vfhe-crs-plan-atapoor-k100" \
         "$HOME/.hevm/vfhe-crs-plan-atapoor-rtabl"
  for w in LRInference:lrinference SobelFilter:sobel HarrisCorner:harris LRTraining:lrtraining; do
    s=${w%%:*}; d=${w##*:}
    run_phase "table4_$d" "$OUT/table4_$d" env WIPE=1 OUT="$OUT/table4_$d" bash "reproductions/$s.sh"
    rm -rf "$HOME/.hevm/vfhe-crs-plan-$d"     # make room for the next row
  done
  ;;
*) say "unknown phase '$ph'";;
esac
done

say "all phases done; summary: $SUM"
