#!/usr/bin/env bash
# Runtime ablation: one workload compiled ONCE with all compiler
# optimizations, then proved with all runtime optimizations and with opportunistic A
# caching, prefetching and batching each disabled -- reproductions/runtime_ablation.txt.
#
#   bash reproductions/runtime_ablation.sh                       # LeNet-5
#   WORKLOAD=atapoor bash reproductions/runtime_ablation.sh      # 2-layer NN, N=2^13
#   ARMS="base noprefetch" REPS=5 bash reproductions/runtime_ablation.sh
#   SUMMARY_ONLY=1 OUT=<dir> [WORKLOAD=...] bash reproductions/runtime_ablation.sh
#
# Arms (only one prover environment variable differs between arms):
#   base        all runtime optimizations
#   noacache    HECATE_A_CACHE=0        always regenerate the expanded A (fused path)
#   noprefetch  HECATE_SCHED_PREFETCH=0 no CRS read-ahead
#   nobatch     HECATE_SCHED_BATCH=1    one trace per PROVE, no per-key batching
# The arms run INTERLEAVED, REPS times (base, noacache, ..., base, noacache, ...), so
# a slow stretch of the machine does not land on one arm. Same compile, keys and 8
# GPUs for every run; every run is independently verified (8 threads). Exit status 0
# iff every run ACCEPTs.
#
# Each workload keeps its own reproduction script's scheduler settings (LeNet5.sh,
# atapoor.sh). Read-ahead in this scheduler warms only each server's first key on
# these workloads, so noprefetch is expected to sit within run-to-run noise.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
WORKLOAD="${WORKLOAD:-lenet5}"
ARMS="${ARMS:-base noacache noprefetch nobatch}"
EX="$HECATE/examples"

# ---- per-workload configuration ----------------------------------------------
case "$WORKLOAD" in
  lenet5)
    TITLE="LeNet-5"; LOGN=14; QCOUNT=8; CHAIN="N=2^14, Q = 8x30, P = 31"
    BENCH=LeNetSq8; FUNC=LeNetSq8; TRACE_ARGS=""; TRACE_ENV="HECATE_ROT_BINARY=8192"
    PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-lenet5}"; NEED_TB=10; REPS="${REPS:-1}"
    # LeNet5.sh's settings: one resident key per server, 300 GB key budget.
    SCHED_KEYS="${SCHED_KEYS:-1}"; HOST_GB="${HOST_GB:-300}"
    PROVE_OMP="OMP_NUM_THREADS=11 OMP_WAIT_POLICY=passive" ;;
  atapoor)
    TITLE="2-layer NN (Atapoor k0=5)"; LOGN=13; QCOUNT=6; CHAIN="N=2^13, 6 limbs, P = 1"
    BENCH=Atapoor; FUNC=VFHENeuralNet; TRACE_ARGS="5"; TRACE_ENV=""
    export ATAPOOR_K0=5
    PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-atapoor}"; NEED_TB=1; REPS="${REPS:-3}"
    # atapoor.sh's own settings: every key (~41, ~3 GB each) can stay resident. A
    # 65 s prove is noise-sensitive: 3 reps by default.
    SCHED_KEYS="${SCHED_KEYS:-8}"; HOST_GB="${HOST_GB:-800}"
    PROVE_OMP="" ;;
  *) echo "unknown WORKLOAD '$WORKLOAD' (lenet5 | atapoor)" >&2; exit 2 ;;
esac
OUT="${OUT:-$HECATE/results/runtime_ablation_${WORKLOAD}_$(date +%Y%m%d_%H%M%S)}"
LOG="$OUT/run.log"
MLIR="$EX/optimized/dacapo/$BENCH.30.mlir"
S="$EX/optimized/dacapo/$BENCH.30._hecate_$FUNC.hevm"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"
T0=$(date +%s)

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }
secs() { echo $(( $(date +%s) - $1 )); }
latency() { tr '\r' '\n' < "$1" 2>/dev/null | grep -oE 'latency \(s\): [0-9.]+' | tail -1 | grep -oE '[0-9.]+$'; }
arm_env() {
  case "$1" in
    base)       echo "" ;;
    noacache)   echo "HECATE_A_CACHE=0" ;;
    noprefetch) echo "HECATE_SCHED_PREFETCH=0" ;;
    nobatch)    echo "HECATE_SCHED_BATCH=1" ;;
    *)          return 1 ;;
  esac
}

cd "$HECATE" || die "no $HECATE"
[ -x venv/bin/ninja ] && NINJA=$HECATE/venv/bin/ninja || NINJA=ninja
export HECATE_LATTIGO_LOGN=$LOGN HECATE_LATTIGO_QCOUNT=$QCOUNT HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-$HOME/.hevm/tmp}"; mkdir -p "$TMPDIR"
case " $ARMS " in *" base "*) ;; *) ARMS="base $ARMS" ;; esac

if [ "${SUMMARY_ONLY:-0}" = 1 ]; then
  step "summary only: $OUT"
else
# ---- preflight ---------------------------------------------------------------
for t in python3 nvidia-smi; do command -v $t >/dev/null || die "$t not on PATH"; done
for a in $ARMS; do arm_env "$a" >/dev/null || die "unknown arm '$a'"; done
have_keys=$(find "$PLAN" -name '*.crs' 2>/dev/null | wc -l)
if [ "$have_keys" -eq 0 ]; then
  free_tb=$(df -B1 --output=avail "$(dirname "$PLAN")" | tail -1 | awk '{printf "%.1f", $1/1e12}')
  awk -v f="$free_tb" -v n="$NEED_TB" 'BEGIN{exit !(f >= n)}' || die "need ~$NEED_TB TB free for $PLAN, have $free_tb TB"
fi
step "preflight ok: $TITLE, arms [$ARMS] x $REPS rep(s), $have_keys keys in $PLAN, log $LOG"

# ---- 1. chain + rebuild ------------------------------------------------------
step "1/5 chain -> N=2^$LOGN, q_count $QCOUNT; rebuild"
sed -i -E "s/^(  N_log2:)[[:space:]]*[0-9]+/\1 $LOGN/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 $QCOUNT/" tools/prime_catalog.spec.yaml
grep -qE "^  N_log2: $LOGN" tools/prime_catalog.spec.yaml && grep -qE "^  q_count: $QCOUNT" tools/prime_catalog.spec.yaml \
  || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"
rm -f build/lib/libLATTIGO_HEVM.so
(cd build && run $NINJA) || die "build"
for b in build/bin/hecate-opt build/bin/verify build/bin/vfhe_prove_tool build/bin/vfhe_crs_plan_gen \
         build/lib/libLATTIGO_HEVM.so; do [ -e "$b" ] || die "missing $b after build"; done
[ -d "$HOME/.hevm/LATTIGO" ] && mv "$HOME/.hevm/LATTIGO" "$HOME/.hevm/LATTIGO.old.$(date +%s)"

# ---- 2. trace + compile (all compiler optimizations) -------------------------
step "2/5 trace + compile (all compiler optimizations)"
cd "$EX"
mkdir -p optimized/dacapo traced
env $TRACE_ENV python3 benchmarks/$BENCH.py $TRACE_ARGS >> "$LOG" 2>&1 || die "trace"
rm -f optimized/dacapo/$BENCH.30*
run "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe --vfhe-regions \
  --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
  traced/$BENCH.mlir -o optimized/dacapo/$BENCH.30.mlir || die "compile"
grep -q bootstrapc "$MLIR" && die "the compiled program contains a bootstrap -- the level budget is wrong"
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/$BENCH.30.maintenance_plan.json'))['caps'])))")
echo "$CAPS" > "$OUT/caps"
step "    caps=[$CAPS]"

# ---- 3. FHE baseline ---------------------------------------------------------
step "3/5 unverified FHE run"
printf '\n' | python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$OUT/fhe.log" 2>&1 || die "FHE run"

# ---- 4. keygen (only when $PLAN is empty) ------------------------------------
if [ "$have_keys" -gt 0 ]; then
  step "4/5 keygen SKIPPED: reusing $have_keys keys in $PLAN"
else
  step "4/5 keygen (plan-driven keys, then the trace-derived ones)"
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

# ---- 5. prove + verify, arms interleaved -------------------------------------
for rep in $(seq 1 "$REPS"); do
  for arm in $ARMS; do
    R="$OUT/$arm/rep$rep"; rm -rf "$R"; mkdir -p "$R/artifacts"
    step "5/5 rep $rep/$REPS [$arm] prove on 8 GPUs $(arm_env "$arm")"
    # Defaults first, the arm's override last: env applies them left to right.
    printf '\n' | env $PROVE_OMP \
      HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS="$CAPS" \
      HECATE_VFHE_PROOF_DIR="$R/artifacts" HECATE_EXPECT_OUT="$R/run.expect" \
      HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
      HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=$SCHED_KEYS HECATE_SCHED_EVICT_OPS=32 \
      HECATE_SCHED_HOST_GB=$HOST_GB HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
      HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
      $(arm_env "$arm") \
      python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$R/prove.log" 2>&1
    step "    [$arm] prove $(latency "$R/prove.log") s; verifying"
    v0=$(date +%s.%N)
    OMP_NUM_THREADS=8 "$HECATE/build/bin/verify" "$R/artifacts" "$S.sidecar.json" "$S.crs_plan.json" \
      "$MLIR" "$PLAN" --expect "$R/run.expect" > "$R/verify.log" 2>&1
    awk -v a="$v0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.2f\n", b-a}' > "$R/verify_secs"
    step "    [$arm] $(grep -oE '^verify: (ACCEPT|REJECT)' "$R/verify.log" | tail -1 || echo 'verify: no verdict')"
  done
done
cd "$HECATE"
fi

# ---- summary -----------------------------------------------------------------
# Per arm over its reps: mean / min / max prove, mean verify, mean prefetched keys.
stats() {  # stats <arm>: "n mean min max vmean prefetched_mean evicts_mean verdicts"
  local a=$1 R p v pf ev vr
  for R in "$OUT/$a"/rep*; do
    [ -d "$R" ] || continue
    p=$(latency "$R/prove.log"); v=$(cat "$R/verify_secs" 2>/dev/null)
    pf=$(tr '\r' '\n' < "$R/prove.log" 2>/dev/null | grep -oE 'prefetched=[0-9]+' | tail -1 | cut -d= -f2)
    ev=$(tr '\r' '\n' < "$R/prove.log" 2>/dev/null | grep -oE 'tally: .*evicts=[0-9]+' | tail -1 | grep -oE '[0-9]+$')
    vr=$(grep -oE '^verify: (ACCEPT|REJECT)' "$R/verify.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
    echo "${p:-0} ${v:-0} ${pf:-0} ${ev:-0} ${vr:-?}"
  done | awk '{n++; s+=$1; if(mn==""||$1<mn)mn=$1; if($1>mx)mx=$1; vs+=$2; pf+=$3; ev+=$4;
              ok=ok ($5=="ACCEPT"?"":"!") } END{ if(n==0){print "0 0 0 0 0 0 0 none"; exit}
              printf "%d %.1f %.1f %.1f %.1f %.1f %.0f %s\n", n, s/n, mn, mx, vs/n, pf/n, ev/n, (ok==""?"ACCEPT":"FAIL") }'
}
{
echo
echo "========== Runtime ablation ($TITLE, 8 GPUs) =========="
echo "chain $CHAIN; caps [$(cat "$OUT/caps" 2>/dev/null)]; FHE $(latency "$OUT/fhe.log") s"
echo "scheduler: SCHED_KEYS=$SCHED_KEYS, HOST_GB=$HOST_GB, 1 server per GPU; arms interleaved"
echo
read -r _ bmean _ <<< "$(stats base)"
printf "  %-11s %-24s %-4s %-9s %-7s %-17s %-10s %-11s %-7s %s\n" \
  arm "disabled by" reps "prove(s)" norm "min..max (s)" "verify(s)" prefetched evicts verdict
for a in $ARMS; do
  read -r n mean mn mx vmean pf ev vr <<< "$(stats "$a")"
  awk -v a="$a" -v e="$(arm_env "$a")" -v n="$n" -v m="$mean" -v b="$bmean" -v mn="$mn" -v mx="$mx" \
      -v v="$vmean" -v pf="$pf" -v ev="$ev" -v vr="$vr" 'BEGIN{
    printf "  %-11s %-24s %-4d %-9.1f %-7s %-17s %-10.1f %-11.1f %-7d %s\n", a, (e==""?"-":e), n, m,
      (m>0 && b>0 ? sprintf("%.3f", m/b) : "?"), sprintf("%.1f..%.1f", mn, mx), v, pf, ev, vr }'
done
echo
echo "prove = mean over reps; norm = mean(arm) / mean(base); verify at 8 threads."
echo "total $(( ($(date +%s) - T0) / 60 )) min; logs in $OUT"
echo "================================================================"
} | tee "$OUT/summary.txt"

ok=1
for a in $ARMS; do
  for R in "$OUT/$a"/rep*; do grep -qE '^verify: ACCEPT' "$R/verify.log" 2>/dev/null || ok=0; done
done
[ "$ok" = 1 ]
