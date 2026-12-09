#!/usr/bin/env bash
# Precision table: RMS error of each workload against its plaintext computation, as
# THEMIS runs it, as plain CKKS at the same parameters, and as plain CKKS on an
# unconstrained chain; and the analytic deviation bound B.
#
#   bash reproductions/precision.sh
#   RUNS=1 URUNS=1 bash reproductions/precision.sh                  # quick pass
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/precision.sh
#
# Arms, each compiled in its own directory under $OUT so examples/ is left alone:
#   themis         compiled for proving (--enable-vfhe --vfhe-regions) and run as the row
#                  scripts' unverified FHE step runs it, without generating proofs. RUNS runs.
#   plain          the same program without --enable-vfhe, same chain. RUNS runs.
#   unconstrained  plain CKKS at N=2^14, 8 x 60-bit primes, 61-bit P, scale 2^50
#                  (the lowest waterline at which all six programs compile). URUNS runs.
# Chains: the 2-layer NN runs at N=2^14 with six 30-bit primes, the other workloads with
# eight, so the script switches the chain and rebuilds twice (about 30 minutes each),
# finishing on the eight-prime chain. No proofs are generated and no GPU is used.
# B comes from tools/ckks_error_bound.py on the THEMIS compiles and the tests' own inputs.
#
# The inputs are the tests' random inputs. The table's LeNet-5 row is measured on MNIST
# images instead: reproductions/lenet_accuracy.sh.
# Assumes the build environment of README.md is live.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/precision_$(date +%Y%m%d_%H%M%S)}"
RUNS="${RUNS:-3}"; URUNS="${URUNS:-5}"
LOG="$OUT/run.log"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }
rms()  { tr '\r' '\n' < "$1" 2>/dev/null | grep -oE '^rms: [0-9.e+-]+' | tail -1 | cut -d' ' -f2; }

cd "$HECATE" || die "no $HECATE"
[ -x venv/bin/ninja ] && NINJA=$HECATE/venv/bin/ninja || NINJA=ninja
export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-$HOME/.hevm/tmp}"; mkdir -p "$TMPDIR"
export ATAPOOR_K0=5 CUDA_VISIBLE_DEVICES=

# label | benchmark | q_count of its chain
ROWS=(
  "2-layer NN|Atapoor|6"
  "LR Inference|zkOpenFHE|8"
  "LR Training|ZHE|8"
  "Sobel|SobelFilter|8"
  "Harris|HarrisCornerDetection|8"
  "LeNet-5 (random input)|LeNetSq8|8"
)

chain() {  # chain <q_count>: N=2^14 with that many 30-bit primes; rebuild
  step "chain -> N=2^14, q_count $1; rebuild"
  sed -i -E "s/^(  N_log2:)[[:space:]]*[0-9]+/\\1 14/; s/^(  q_count:)[[:space:]]*[0-9]+/\\1 $1/" tools/prime_catalog.spec.yaml
  grep -qE '^  N_log2: 14' tools/prime_catalog.spec.yaml && grep -qE "^  q_count: $1" tools/prime_catalog.spec.yaml \
    || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
  run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
  run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"
  rm -f build/lib/libLATTIGO_HEVM.so
  (cd build && run $NINJA) || die "build"
  for b in build/bin/hecate-opt build/lib/libLATTIGO_HEVM.so; do [ -e "$b" ] || die "missing $b after build"; done
}
box() {  # box <arm>: its examples directory, created on first use
  local b="$OUT/$1/examples"
  if [ ! -d "$b" ]; then
    mkdir -p "$b/optimized/dacapo" "$b/traced"
    cp -r "$HECATE"/examples/{benchmarks,tests,data} "$b/"
  fi
  echo "$b"
}
runs() {  # runs <arm> <bench> <waterline> <count>
  local i
  for i in $(seq 1 "$4"); do
    printf '\n' | python3 "tests/$2.py" dacapo "$3" LATTIGO CPU > "$OUT/$1/$2.run$i.log" 2>&1
    [ -n "$(rms "$OUT/$1/$2.run$i.log")" ] || return 1
  done
}
# chain_arms <bench> <q_count>: trace, then the themis and plain arms on the built chain.
chain_arms() {
  local bench=$1 q=$2 t p
  t=$(box themis); p=$(box plain)
  export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=$q HECATE_LATTIGO_QBITS=28 HECATE_LATTIGO_Q0BITS=28 \
         HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30 HECATE_HEVM_CTX="$OUT/ctx_q$q"
  cp "$HECATE/profiled_LATTIGO_CPU.json" "$OUT/themis/"; cp "$HECATE/profiled_LATTIGO_CPU.json" "$OUT/plain/"
  step "    [$bench] trace, compile, $RUNS + $RUNS runs"
  ( cd "$t" || exit 1
    if [ "$bench" = Atapoor ]; then python3 benchmarks/Atapoor.py 5; else python3 "benchmarks/$bench.py"; fi \
      > "../$bench.trace.log" 2>&1 || exit 1
    "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe --vfhe-regions \
      --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
      "traced/$bench.mlir" -o "optimized/dacapo/$bench.30.mlir" > "../$bench.compile.log" 2>&1 || exit 1
    runs themis "$bench" 30 "$RUNS"
  ) || die "[$bench] themis arm: see $OUT/themis/$bench.*.log"
  cp -r "$t/traced/." "$p/traced/"
  ( cd "$p" || exit 1
    "$HECATE/build/bin/hecate-opt" --dacapo --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
      "traced/$bench.mlir" -o "optimized/dacapo/$bench.30.mlir" > "../$bench.compile.log" 2>&1 || exit 1
    runs plain "$bench" 30 "$RUNS"
  ) || die "[$bench] plain arm: see $OUT/plain/$bench.*.log"
}
unconstrained_arm() {  # <bench>
  local bench=$1 u
  u=$(box unconstrained)
  cp -r "$OUT/themis/examples/traced/." "$u/traced/"
  ( export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=60 HECATE_LATTIGO_Q0BITS=60 \
           HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=50 HECATE_HEVM_CTX="$OUT/ctx_unconstrained"
    cd "$u" || exit 1
    "$HECATE/build/bin/hecate-opt" --dacapo --ckks-config="$OUT/unconstrained/profiled_LATTIGO_CPU.json" --waterline=50 \
      "traced/$bench.mlir" -o "optimized/dacapo/$bench.50.mlir" > "../$bench.compile.log" 2>&1 || exit 1
    # A plain context cannot bootstrap: a bootstrap in the compile means the chain is too short.
    ! grep -q bootstrapc "optimized/dacapo/$bench.50.mlir" || exit 1
    runs unconstrained "$bench" 50 "$URUNS"
  ) || die "[$bench] unconstrained arm: see $OUT/unconstrained/$bench.*.log"
}

if [ "${SUMMARY_ONLY:-0}" != 1 ]; then
for q in 6 8; do
  chain "$q"
  for row in "${ROWS[@]}"; do
    IFS='|' read -r _ bench rq <<< "$row"
    [ "$rq" = "$q" ] && chain_arms "$bench" "$q"
  done
done
step "unconstrained chain: 8 x 60-bit, scale 2^50, $URUNS runs each"
mkdir -p "$OUT/unconstrained"
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['rescalingFactor']=60; json.dump(d,open(sys.argv[2],'w'))" \
  "$HECATE/profiled_LATTIGO_CPU.json" "$OUT/unconstrained/profiled_LATTIGO_CPU.json"
for row in "${ROWS[@]}"; do
  IFS='|' read -r _ bench _ <<< "$row"
  step "    [$bench]"
  unconstrained_arm "$bench"
done
step "deviation bound B"
mkdir -p "$OUT/inputs"
for row in "${ROWS[@]}"; do
  IFS='|' read -r _ bench _ <<< "$row"
  run python3 tools/capture_inputs.py "$bench" "$OUT/inputs/in_$bench.npz" || die "capture_inputs $bench"
done
python3 tools/ckks_error_bound.py "$OUT/inputs" --examples "$OUT/themis/examples" > "$OUT/bound.txt" 2>&1 \
  || die "ckks_error_bound: see $OUT/bound.txt"
fi

# ---- summary -----------------------------------------------------------------
mean() {  # mean <arm> <bench>: mean rms over that arm's runs, and how many
  local f v n=0 s=""
  for f in "$OUT/$1/$2".run*.log; do v=$(rms "$f"); [ -n "$v" ] && { s="$s $v"; n=$((n+1)); }; done
  [ "$n" -gt 0 ] && echo "$s" | awk -v n="$n" '{t=0; for(i=1;i<=NF;i++) t+=$i; printf "%.1e (%d)", t/NF, n}' || echo "?"
}
{
echo
echo "==================== RMS error against the plaintext computation ===================="
echo "mean over runs (number of runs); chain N=2^14, 30-bit primes, scale 2^30"
echo
printf "%-24s %-14s %-14s %-14s\n" "workload" "THEMIS" "plain, same" "unconstrained"
for row in "${ROWS[@]}"; do
  IFS='|' read -r label bench _ <<< "$row"
  printf "%-24s %-14s %-14s %-14s\n" "$label" "$(mean themis "$bench")" "$(mean plain "$bench")" "$(mean unconstrained "$bench")"
done
echo
echo "deviation bound (tools/ckks_error_bound.py; its last two columns compare B with the"
echo "paper's measured error):"
sed 's/^/  /' "$OUT/bound.txt" 2>/dev/null || echo "  (not computed)"
echo
echo "logs in $OUT"
echo "====================================================================================="
} | tee "$OUT/summary.txt"
