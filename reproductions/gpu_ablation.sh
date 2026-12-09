#!/usr/bin/env bash
# GPU-scaling ablation: LeNet-5 proved
# on 1, 2, 4 and 8 GPUs against ONE key store, each run independently verified --
# reproductions/gpu_ablation.txt.
#
#   bash reproductions/gpu_ablation.sh                  # reuses $PLAN if it holds keys
#   GPUS="8 1" bash reproductions/gpu_ablation.sh       # a subset of GPU counts
#   WIPE=1 bash reproductions/gpu_ablation.sh           # delete $PLAN and re-bake it
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/gpu_ablation.sh
#
# Same program, keys, scheduler settings and verifier as LeNet5.sh; the ONLY thing
# that varies between runs is HECATE_PROVE_GPUS (one prover server per GPU, servers on
# devices 0..n-1). Exit status 0 iff every run's verify ACCEPTs.
#
# Measured 2026-10-18 (results/gpu_ablation_20261018_162551; 8 GPUs, 1 TB host),
# K = 3 rungs, caps (4, 5, 8); all four runs 1671 PASS / 0 FAIL, ACCEPT:
#   GPUs  prove (s)  speedup  efficiency
#   1     19,139     1.00x    100%
#   2      9,743     1.96x     98%
#   4      4,991     3.83x     96%
#   8      2,572     7.44x     93%
# The paper's 5.6x at 8 GPUs was on its K = 2, caps (5, 8) LeNet-5.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-lenet5}"
OUT="${OUT:-$HECATE/results/gpu_ablation_$(date +%Y%m%d_%H%M%S)}"
GPUS="${GPUS:-8 4 2 1}"   # largest first: the fast runs report early
LOG="$OUT/run.log"
BENCH=LeNetSq8; FUNC=LeNetSq8
MLIR="$HECATE/examples/optimized/dacapo/$BENCH.30.mlir"
S="$HECATE/examples/optimized/dacapo/$BENCH.30._hecate_$FUNC.hevm"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"
T0=$(date +%s)

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }
secs() { echo $(( $(date +%s) - $1 )); }
latency() { tr '\r' '\n' < "$1" 2>/dev/null | grep -oE 'latency \(s\): [0-9.]+' | tail -1 | grep -oE '[0-9.]+$'; }

cd "$HECATE" || die "no $HECATE"
[ -x venv/bin/ninja ] && NINJA=$HECATE/venv/bin/ninja || NINJA=ninja

export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-$HOME/.hevm/tmp}"; mkdir -p "$TMPDIR"

if [ "${SUMMARY_ONLY:-0}" = 1 ]; then
  step "summary only: $OUT"
else
# ---- preflight ---------------------------------------------------------------
for t in python3 nvidia-smi; do command -v $t >/dev/null || die "$t not on PATH"; done
ngpu=$(nvidia-smi -L | grep -c '^GPU')
for g in $GPUS; do [ "$g" -le "$ngpu" ] || die "GPUS asks for $g, host has $ngpu"; done
if [ "${WIPE:-0}" = 1 ] && [ -e "$PLAN" ]; then step "wiping $PLAN"; rm -rf "$PLAN"; fi
have_keys=$(find "$PLAN" -name '*.crs' 2>/dev/null | wc -l)
if [ "$have_keys" -eq 0 ]; then
  free_tb=$(df -B1 --output=avail "$(dirname "$PLAN")" | tail -1 | awk '{printf "%.1f", $1/1e12}')
  awk -v f="$free_tb" 'BEGIN{exit !(f >= 10)}' || die "need ~10 TB free for $PLAN, have $free_tb TB"
fi
step "preflight ok: $ngpu GPU(s), GPU counts [$GPUS], $have_keys keys in $PLAN, log $LOG"

# ---- 1. chain ----------------------------------------------------------------
step "1/6 chain -> N=2^14, q_count 8 (8x30, P 31)"
sed -i -E 's/^(  N_log2:)[[:space:]]*[0-9]+/\1 14/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 8/' tools/prime_catalog.spec.yaml
grep -qE '^  N_log2: 14' tools/prime_catalog.spec.yaml && grep -qE '^  q_count: 8' tools/prime_catalog.spec.yaml \
  || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"

# ---- 2. rebuild --------------------------------------------------------------
step "2/6 rebuild"
rm -f build/lib/libLATTIGO_HEVM.so
(cd build && run $NINJA) || die "build"
for b in build/bin/hecate-opt build/bin/verify build/bin/vfhe_prove_tool build/bin/vfhe_crs_plan_gen \
         build/lib/libLATTIGO_HEVM.so; do [ -e "$b" ] || die "missing $b after build"; done
[ -d "$HOME/.hevm/LATTIGO" ] && mv "$HOME/.hevm/LATTIGO" "$HOME/.hevm/LATTIGO.old.$(date +%s)"

# ---- 3. trace + compile ------------------------------------------------------
# Deterministic: the crs_ids it emits are the ones an existing $PLAN was baked for.
step "3/6 trace + compile"
cd examples
mkdir -p optimized/dacapo traced
HECATE_ROT_BINARY=8192 run python3 benchmarks/$BENCH.py || die "trace"
rm -f optimized/dacapo/$BENCH.30*
run "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe --vfhe-regions \
  --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
  traced/$BENCH.mlir -o optimized/dacapo/$BENCH.30.mlir || die "compile"
grep -q bootstrapc "$MLIR" && die "the compiled program contains a bootstrap -- the level budget is wrong"
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/$BENCH.30.maintenance_plan.json'))['caps'])))")
echo "$CAPS" > "$OUT/caps"
step "    caps=[$CAPS]"

# ---- 4. FHE baseline ---------------------------------------------------------
step "4/6 unverified FHE run"
printf '\n' | python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$OUT/fhe.log" 2>&1 || die "FHE run"

# ---- 5. keygen (only when $PLAN is empty) ------------------------------------
if [ "$have_keys" -gt 0 ]; then
  step "5/6 keygen SKIPPED: reusing $have_keys keys in $PLAN"
else
  step "5/6 keygen (plan-driven keys, then the trace-derived ones)"
  mkdir -p "$PLAN"; t=$(date +%s)
  env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 \
    "$HECATE/build/bin/vfhe_crs_plan_gen" lattigo "$S.crs_plan.json" > "$OUT/plangen.log" 2>&1
  printf '\n' | env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_SCHED=0 HECATE_VFHE_SINK=lattice \
    HECATE_CRS_GENONLY=1 HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 \
    HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \
    python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$OUT/keygen.log" 2>&1
  secs $t > "$OUT/keygen_secs"
  [ "$(find "$PLAN" -name '*.crs' | wc -l)" -gt 0 ] || die "keygen produced no keys"
fi

# ---- 6. prove + verify at each GPU count -------------------------------------
# Settings identical to LeNet5.sh step 6 except HECATE_PROVE_GPUS.
for g in $GPUS; do
  R="$OUT/gpus_$g"; rm -rf "$R"; mkdir -p "$R/artifacts"
  step "6/6 prove on $g GPU(s)"
  printf '\n' | env OMP_NUM_THREADS=11 OMP_WAIT_POLICY=passive \
    HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS="$CAPS" \
    HECATE_VFHE_PROOF_DIR="$R/artifacts" HECATE_EXPECT_OUT="$R/lenet5.expect" \
    HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
    HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=1 HECATE_SCHED_EVICT_OPS=32 \
    HECATE_SCHED_HOST_GB=300 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
    HECATE_PROVE_GPUS=$g HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
    python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$R/prove.log" 2>&1
  step "    prove ${g} GPU(s): $(latency "$R/prove.log") s; verifying"
  OMP_NUM_THREADS=8 "$HECATE/build/bin/verify" "$R/artifacts" "$S.sidecar.json" "$S.crs_plan.json" \
    "$MLIR" "$PLAN" --expect "$R/lenet5.expect" > "$R/verify.log" 2>&1
  step "    $(grep -oE '^verify: (ACCEPT|REJECT)' "$R/verify.log" | tail -1 || echo 'verify: no verdict')"
done
cd "$HECATE"
fi

# ---- summary -----------------------------------------------------------------
fhe_s=$(latency "$OUT/fhe.log")
base=$(latency "$OUT/gpus_1/prove.log")
ok=1
{
echo
echo "================== GPU-scaling ablation (LeNet-5) ==================="
echo "chain N=2^14, Q = 8x30, P = 31; caps [$(cat "$OUT/caps" 2>/dev/null)]; FHE ${fhe_s:-?} s"
echo
printf "  %-5s %-11s %-9s %-11s %-18s %s\n" GPUs "prove (s)" speedup efficiency proofs verify
for g in $(echo $GPUS | tr ' ' '\n' | sort -n); do
  R="$OUT/gpus_$g"; p=$(latency "$R/prove.log")
  v=$(grep -oE '^verify: (ACCEPT|REJECT)' "$R/verify.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
  [ "$v" = ACCEPT ] || ok=0
  pass=$(grep -m1 -E '^ *verified PASS' "$R/verify.log" 2>/dev/null | grep -oE '[0-9]+' | head -1)
  fail=$(grep -m1 -E '^ *verified FAIL' "$R/verify.log" 2>/dev/null | grep -oE '[0-9]+' | head -1)
  awk -v g="$g" -v p="${p:-0}" -v b="${base:-0}" -v pr="${pass:-?} PASS / ${fail:-?} FAIL" -v v="${v:-?}" \
    'BEGIN{ if (p>0 && b>0) printf "  %-5s %-11.1f %-9s %-11s %-18s %s\n", g, p, sprintf("%.2fx", b/p), sprintf("%.0f%%", 100*b/p/g), pr, v;
            else printf "  %-5s %-11s %-9s %-11s %-18s %s\n", g, (p>0?sprintf("%.1f",p):"?"), "?", "?", pr, v }'
done
echo
echo "speedup = prove(1 GPU) / prove(n GPUs); efficiency = speedup / n"
echo "total $(( ($(date +%s) - T0) / 60 )) min; logs in $OUT"
echo "======================================================================"
} | tee "$OUT/summary.txt"

[ "$ok" = 1 ]
