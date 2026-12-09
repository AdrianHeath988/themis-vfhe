#!/usr/bin/env bash
# Overnight pass over the six leveled workloads, with LeNetSq8 on trained
# weights (tools/train_lenet_mnist.py, seed 1), plus a plain-compile FHE baseline per
# workload. The vFHE-compiled "FHE" row in each summary includes witness capture; the
# baseline here is the same program compiled without --enable-vfhe.
#
#   bash reproductions/overnight.sh              # about 10-12 h, needs ~10 TB free
#   DRY_RUN=1 bash reproductions/overnight.sh    # print the plan only
#
# A failed workload is recorded and the next one still runs. Everything lands in
# $OUT/SUMMARY.txt. Key stores are cleared before each workload; LeNet's is left in place.
source "$HOME/hecate-env.sh"
set -uo pipefail
cd "$HOME/v-hecate-compiler" || exit 1
OUT="${OUT:-$PWD/results/overnight_$(date +%Y%m%d_%H%M%S)}"
SUMMARY="$OUT/SUMMARY.txt"
WEIGHTS=examples/data/leNet5sq8_square_avgpool_model
TRAINED=examples/data/leNet5sq8_square_avgpool_trained_seed1_model
RUNS=(  # title|out dir|script|bench|logN|q_count
  "2-layer NN|atapoor|atapoor.sh|Atapoor|13|6"
  "LR Inference|lr_inference|LRInference.sh|zkOpenFHE|14|8"
  "LR Training|lr_training|LRTraining.sh|ZHE|14|8"
  "Sobel Filter|sobel|SobelFilter.sh|SobelFilter|14|8"
  "Harris Corner|harris|HarrisCorner.sh|HarrisCornerDetection|14|8"
  "LeNet-5 (trained)|lenet5|LeNet5.sh|LeNetSq8|14|8"
)

if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "out: $OUT"
  cmp -s "$WEIGHTS" "$TRAINED" && echo "weights: ALREADY TRAINED" || echo "weights: swapped in for LeNet, restored on exit"
  printf '  %s\n' "${RUNS[@]}"
  exit 0
fi

[ -s "$TRAINED" ] || { echo "missing $TRAINED"; exit 1; }
mkdir -p "$OUT"
BACKUP="$OUT/tracked_lenet_weights"
cp -p "$WEIGHTS" "$BACKUP"
trap 'cp -p "$BACKUP" "$WEIGHTS"' EXIT
trap 'exit 130' INT TERM HUP

clear_stores() {
  local d
  for d in atapoor lrinference lrtraining sobel harris lenet5; do
    rm -rf "${HOME:?}/.hevm/vfhe-crs-plan-$d"
  done
}
# CPU use by other users, in cores: timings taken under load are not comparable.
others_cores() {
  ps -eo user,pcpu --no-headers | awk -v me="$USER" '$1!=me {s+=$2} END{printf "%.0f", s/100}'
}
# Plain compile in a sandbox, so the workload's vFHE artifacts stay untouched. Runs on
# the build and ~/.hevm/LATTIGO context the workload's script just set up.
baseline() {  # baseline <bench> <logN> <q_count> <dir>
  local bench=$1 box=$4/baseline/examples i
  mkdir -p "$box/optimized/dacapo"
  cp -r examples/{benchmarks,tests,data,traced} "$box/"
  cp profiled_LATTIGO_CPU.json profiled_SEAL_CPU.json "$4/baseline/"
  (
    export HECATE_LATTIGO_LOGN=$2 HECATE_LATTIGO_QCOUNT=$3 HECATE_LATTIGO_QBITS=28 \
           HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30 ATAPOOR_K0=5
    cd "$box" || exit 1
    "$HECATE/build/bin/hecate-opt" --dacapo --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" \
      --waterline=30 "traced/$bench.mlir" -o "optimized/dacapo/$bench.30.mlir" || exit 1
    for i in 1 2 3; do
      printf '\n' | python3 "tests/$bench.py" dacapo 30 LATTIGO CPU > "../run$i.log" 2>&1
      tr '\r' '\n' < "../run$i.log" | grep -E 'latency \(s\)|^rms' | tail -2 | tr '\n' ' '
      echo "[run $i]"
    done
  )
  rm -rf "$box/data"  # 256 MB, a copy of examples/data
}

{ echo "OVERNIGHT started $(date '+%F %T'), commit $(git rev-parse --short HEAD), logs in $OUT"
  git status --short | grep -vE '^\?\?' | sed 's/^/  dirty: /'; } >> "$SUMMARY"

for entry in "${RUNS[@]}"; do
  IFS='|' read -r title name script bench logn qcount <<< "$entry"
  echo "[$(date '+%F %T')] ===== $title ($script) ====="
  [ "$name" = lenet5 ] && cp "$TRAINED" "$WEIGHTS"
  clear_stores
  t=$(date +%s); before=$(others_cores)
  env WIPE=1 OUT="$OUT/$name" bash "reproductions/$script"
  rc=$?
  secs=$(( $(date +%s) - t )); after=$(others_cores)
  {
    echo
    echo "################ $title: exit $rc, wall $(( secs / 3600 ))h $(( secs % 3600 / 60 ))m"
    echo "other users' CPU, in cores of $(nproc): $before at start, $after at end"
    cat "$OUT/$name/summary.txt" 2>/dev/null || echo "(no summary.txt -- see $OUT/$name/run.log)"
    echo "plain FHE baseline, 3 runs:"
    if [ "$rc" = 0 ]; then
      baseline "$bench" "$logn" "$qcount" "$OUT/$name" 2>&1 | sed 's/^/  /'
    else
      echo "  skipped: the workload failed, so the build may not match its chain"
    fi
  } >> "$SUMMARY"
done
echo "OVERNIGHT finished $(date '+%F %T')" >> "$SUMMARY"
echo "[$(date '+%F %T')] done; results in $SUMMARY"
