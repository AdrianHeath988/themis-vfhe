#!/usr/bin/env bash
# Compiler ablation: LeNet-5 proved and verified with all compiler
# optimizations, then with each one disabled -- reproductions/compiler_ablation.txt.
#
#   bash reproductions/compiler_ablation.sh                      # LeNet-5
#   WORKLOAD=harris bash reproductions/compiler_ablation.sh      # Harris corner (pointwise-heavy)
#   ARMS="full nobucket" bash reproductions/compiler_ablation.sh   # a subset ("full" always runs)
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/compiler_ablation.sh
#
# Arms (only the hecate-opt flags differ; prover, scheduler and verifier settings are
# LeNet5.sh's, on 8 GPUs):
#   full      --vfhe-regions                                (all optimizations)
#   noregion  no --vfhe-regions: every pointwise op proves on its own per-op board
#   nobucket  --vfhe-maint-force-k=1: one key-switch blueprint at the top cap
#   nogroup   --vfhe-region-force-g=<shapes>: one region key per distinct shape
# All arms share one key store ($PLAN); their crs_ids are disjoint where the boards
# differ, and keygen only bakes what is missing. An arm whose compiled plan is
# byte-identical to `full` is not re-proved (it IS the same circuit); its row says so.
# The full compile is restored at the end. Exit status 0 iff every proved arm ACCEPTs.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
WORKLOAD="${WORKLOAD:-lenet5}"
# LeNet-5 is rotation-bound (key switching ~87% of serial proving work), so region
# formation -- which only touches pointwise work -- barely moves its prove time.
# Harris (588 pointwise marks -> 78 region boards) is the pointwise-heavy contrast.
case "$WORKLOAD" in
  lenet5) TITLE="LeNet-5"; BENCH=LeNetSq8; FUNC=LeNetSq8; TRACE_ENV="HECATE_ROT_BINARY=8192"
          PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-lenet5}"; NEED_TB=10
          ARMS="${ARMS:-full noregion nobucket nogroup}" ;;
  harris) TITLE="Harris corner"; BENCH=HarrisCornerDetection; FUNC=HarrisCornerDetection; TRACE_ENV=""
          PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-harris}"; NEED_TB=6
          ARMS="${ARMS:-full noregion nogroup}" ;;
  *) echo "unknown WORKLOAD '$WORKLOAD' (lenet5 | harris)" >&2; exit 2 ;;
esac
OUT="${OUT:-$HECATE/results/compiler_ablation_${WORKLOAD}_$(date +%Y%m%d_%H%M%S)}"
VERIFY_THREADS="${VERIFY_THREADS:-8 128}"   # the paper uses the 8-thread time
LOG="$OUT/run.log"
EX="$HECATE/examples"
MLIR="$EX/optimized/dacapo/$BENCH.30.mlir"
S="$EX/optimized/dacapo/$BENCH.30._hecate_$FUNC.hevm"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"
T0=$(date +%s)

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }
secs() { echo $(( $(date +%s) - $1 )); }
latency() { tr '\r' '\n' < "$1" 2>/dev/null | grep -oE 'latency \(s\): [0-9.]+' | tail -1 | grep -oE '[0-9.]+$'; }
# Keys the proofs LOADED and their bytes (.crs + .vk + .meta): "<count> <bytes>".
used_keys() {
  tr '\r' '\n' < "$1" 2>/dev/null | grep -oE "$PLAN/[^ ]+\.crs" | sort -u | while read -r f; do
    echo "K $(stat -c %s "$f" "${f%.crs}.vk" "$f.meta" 2>/dev/null | awk '{s+=$1} END{print s+0}')"
  done | awk '{n++; s+=$2} END{print n+0, s+0}'
}
flags_for() {
  case "$1" in
    full)     echo "--vfhe-regions" ;;
    noregion) echo "" ;;
    nobucket) echo "--vfhe-regions --vfhe-maint-force-k=1" ;;
    nogroup)  echo "--vfhe-regions --vfhe-region-force-g=$(cat "$OUT/shapes" 2>/dev/null || echo 0)" ;;
    *)        return 1 ;;
  esac
}
# Compile with the arm's flags; copy everything prove/verify read into $OUT/<arm>/.
compile_arm() {
  local arm=$1 A="$OUT/$1"; mkdir -p "$A"
  (cd "$EX" && rm -f optimized/dacapo/$BENCH.30* &&
   run "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe $(flags_for "$arm") \
     --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
     traced/$BENCH.mlir -o optimized/dacapo/$BENCH.30.mlir) || return 1
  grep -q bootstrapc "$MLIR" && return 1
  cp "$EX"/optimized/dacapo/$BENCH.30* "$A/"
  python3 -c "import json;print(','.join(map(str,json.load(open('$A/$BENCH.30.maintenance_plan.json'))['caps'])))" > "$A/caps"
  cat "$A/$BENCH.30._hecate_$FUNC.hevm.sidecar.json" "$A/$BENCH.30._hecate_$FUNC.hevm.crs_plan.json" \
    | sha256sum | cut -c1-16 > "$A/plan_hash"
}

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
for a in $ARMS; do flags_for "$a" >/dev/null || die "unknown arm '$a'"; done
case " $ARMS " in *" full "*) ;; *) ARMS="full $ARMS" ;; esac
have_keys=$(find "$PLAN" -name '*.crs' 2>/dev/null | wc -l)
free_tb=$(df -B1 --output=avail "$(dirname "$PLAN")" | tail -1 | awk '{printf "%.1f", $1/1e12}')
need=$([ "$have_keys" -gt 0 ] && echo 1 || echo "$NEED_TB")
awk -v f="$free_tb" -v n="$need" 'BEGIN{exit !(f >= n)}' || die "need ~$need TB free for $PLAN, have $free_tb TB"
step "preflight ok: $TITLE, arms [$ARMS], $have_keys keys in $PLAN, $free_tb TB free, log $LOG"

# ---- 1. chain + rebuild ------------------------------------------------------
step "1/4 chain -> N=2^14, q_count 8 (8x30, P 31); rebuild"
sed -i -E 's/^(  N_log2:)[[:space:]]*[0-9]+/\1 14/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 8/' tools/prime_catalog.spec.yaml
grep -qE '^  N_log2: 14' tools/prime_catalog.spec.yaml && grep -qE '^  q_count: 8' tools/prime_catalog.spec.yaml \
  || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"
rm -f build/lib/libLATTIGO_HEVM.so
(cd build && run $NINJA) || die "build"
for b in build/bin/hecate-opt build/bin/verify build/bin/vfhe_prove_tool build/bin/vfhe_crs_plan_gen \
         build/lib/libLATTIGO_HEVM.so; do [ -e "$b" ] || die "missing $b after build"; done
[ -d "$HOME/.hevm/LATTIGO" ] && mv "$HOME/.hevm/LATTIGO" "$HOME/.hevm/LATTIGO.old.$(date +%s)"

# ---- 2. trace + FHE baseline -------------------------------------------------
step "2/4 trace + FHE baseline"
(cd "$EX" && mkdir -p optimized/dacapo traced && run env $TRACE_ENV python3 benchmarks/$BENCH.py) || die "trace"
compile_arm full || die "compile (full)"
python3 -c "import json;print(json.load(open('$OUT/full/$BENCH.30.region_plan.json'))['num_distinct_shapes'])" > "$OUT/shapes"
(cd "$EX" && printf '\n' | python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$OUT/fhe.log" 2>&1) || die "FHE run"

# ---- 3. per arm: compile, keygen (missing keys only), prove, verify -----------
for arm in $ARMS; do
  A="$OUT/$arm"
  step "3/4 [$arm] compile: hecate-opt --dacapo --enable-vfhe $(flags_for "$arm")"
  compile_arm "$arm" || die "compile ($arm)"
  CAPS=$(cat "$A/caps")
  step "    [$arm] caps=[$CAPS] plan=$(cat "$A/plan_hash")"
  if [ "$arm" != full ] && [ "$(cat "$A/plan_hash")" = "$(cat "$OUT/full/plan_hash")" ]; then
    echo same > "$A/same_as_full"
    step "    [$arm] compiled plan is identical to full -- same circuit, not re-proved"
    continue
  fi
  t=$(date +%s)
  env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 \
    "$HECATE/build/bin/vfhe_crs_plan_gen" lattigo "$S.crs_plan.json" > "$A/plangen.log" 2>&1 \
    || die "plan-gen ($arm)"
  (cd "$EX" && printf '\n' | env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_SCHED=0 HECATE_VFHE_SINK=lattice \
    HECATE_CRS_GENONLY=1 HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 \
    HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \
    python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$A/keygen.log" 2>&1)
  secs $t > "$A/keygen_secs"
  step "    [$arm] keygen (missing keys only): $(cat "$A/keygen_secs") s; prove on 8 GPUs"
  mkdir -p "$A/artifacts"
  (cd "$EX" && printf '\n' | env OMP_NUM_THREADS=11 OMP_WAIT_POLICY=passive \
    HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS="$CAPS" \
    HECATE_VFHE_PROOF_DIR="$A/artifacts" HECATE_EXPECT_OUT="$A/run.expect" \
    HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
    HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=1 HECATE_SCHED_EVICT_OPS=32 \
    HECATE_SCHED_HOST_GB=300 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
    HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
    python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$A/prove.log" 2>&1)
  step "    [$arm] prove $(latency "$A/prove.log") s; verify at [$VERIFY_THREADS] threads"
  for n in $VERIFY_THREADS; do
    v0=$(date +%s.%N)
    OMP_NUM_THREADS=$n "$HECATE/build/bin/verify" "$A/artifacts" \
      "$A/$BENCH.30._hecate_$FUNC.hevm.sidecar.json" "$A/$BENCH.30._hecate_$FUNC.hevm.crs_plan.json" \
      "$A/$BENCH.30.mlir" "$PLAN" --expect "$A/run.expect" > "$A/verify_t$n.log" 2>&1
    awk -v a="$v0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.2f\n", b-a}' > "$A/verify_secs_t$n"
  done
  step "    [$arm] $(grep -oE '^verify: (ACCEPT|REJECT)' "$A/verify_t${VERIFY_THREADS%% *}.log" | tail -1)"
done

# ---- 4. restore the all-optimizations compile --------------------------------
step "4/4 restore the full compile in examples/optimized"
compile_arm full || die "restore compile (full)"
fi

# ---- summary -----------------------------------------------------------------
vt=${VERIFY_THREADS%% *}
row() {  # row <arm>: key=value fields for the table
  local a=$1 A="$OUT/$1" src=$1
  [ -e "$A/same_as_full" ] && src=full
  local R="$OUT/$src" p v k b vr rp
  p=$(latency "$R/prove.log"); v=$(cat "$R/verify_secs_t$vt" 2>/dev/null)
  read -r k b <<< "$(used_keys "$R/prove.log")"
  vr=$(grep -oE '^verify: (ACCEPT|REJECT)' "$R/verify_t$vt.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
  rp="$A/$BENCH.30.region_plan.json"
  echo "$a ${p:-0} ${v:-0} $k $b ${vr:-?} $(cat "$A/caps" 2>/dev/null | tr -d ' ') \
$( [ -f "$rp" ] && python3 -c "import json;r=json.load(open('$rp'));print(f\"{r['num_distinct_shapes']}->{r['group_count']}\")" || echo -) \
$(grep -m1 -E '^ *verified PASS' "$R/verify_t$vt.log" 2>/dev/null | grep -oE '[0-9]+' | head -1) \
$( [ -e "$A/same_as_full" ] && echo same || echo run)"
}
{
echo
echo "=============== Compiler ablation ($TITLE, 8 GPUs) ================"
echo "chain N=2^14, Q = 8x30, P = 31; FHE $(latency "$OUT/fhe.log") s; verify at $vt threads"
echo
printf "  %-9s %-9s %-7s %-9s %-7s %-6s %-12s %-8s %-7s %s\n" \
  arm "prove(s)" norm "verify(s)" norm keys "size (TB)" caps groups proofs/verdict
F=$(row full); read -r _ fp fv _ _ _ _ _ _ _ <<< "$F"
for a in full $(echo "$ARMS" | tr ' ' '\n' | grep -v '^full$'); do
  [ -d "$OUT/$a" ] || continue
  read -r arm p v k b vr caps grp pass how <<< "$(row "$a")"
  awk -v arm="$arm" -v p="$p" -v v="$v" -v fp="$fp" -v fv="$fv" -v k="$k" -v b="$b" -v c="$caps" \
      -v g="$grp" -v pr="${pass:-?} $vr" -v how="$how" 'BEGIN{
    printf "  %-9s %-9.1f %-7s %-9.1f %-7s %-6d %-12.2f %-8s %-7s %s%s\n", arm, p,
      (fp>0?sprintf("%.3f",p/fp):"?"), v, (fv>0?sprintf("%.3f",v/fv):"?"), k, b/1e12, "(" c ")", g, pr,
      (how=="same" ? "  [plan identical to full; full run reused]" : "") }'
done
echo
echo "norm = arm / full. keys/size = keys the proofs loaded (.crs + .vk + .meta)."
for n in $VERIFY_THREADS; do [ "$n" = "$vt" ] && continue
  printf "verify at %s threads:" "$n"
  for a in full $(echo "$ARMS" | tr ' ' '\n' | grep -v '^full$'); do
    src=$a; [ -e "$OUT/$a/same_as_full" ] && src=full
    printf " %s %s s;" "$a" "$(cat "$OUT/$src/verify_secs_t$n" 2>/dev/null || echo ?)"; done; echo
done
echo "total $(( ($(date +%s) - T0) / 60 )) min; logs in $OUT"
echo "============================================================================"
} | tee "$OUT/summary.txt"

ok=1   # outside the pipeline: every arm that was proved must ACCEPT
for a in $ARMS; do
  [ -e "$OUT/$a/same_as_full" ] && continue
  grep -qE '^verify: ACCEPT' "$OUT/$a/verify_t$vt.log" 2>/dev/null || ok=0
done
[ "$ok" = 1 ]
