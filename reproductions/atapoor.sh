#!/usr/bin/env bash
# One-line reproduction of the Atapoor k0=5 evaluation (reproductions/atapoor.txt, steps 1-7).
#
#   bash reproductions/atapoor.sh            # refuses to reuse an existing key store
#   WIPE=1 bash reproductions/atapoor.sh     # delete $PLAN first
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/atapoor.sh   # re-print an earlier run's summary
#
# Assumes the atapoor.txt Environment is live and steps 2a/2b were built once.
# Full output goes to $OUT/run.log; the terminal gets one line per step and the summary
# at the end. Exit status 0 iff the independent verifier ACCEPTs.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-atapoor}"
OUT="${OUT:-$HECATE/results/repro_atapoor_$(date +%Y%m%d_%H%M%S)}"
LOG="$OUT/run.log"; PROOFS="$OUT/artifacts"; EXPECT="$OUT/atapoor.expect"
S="$HECATE/examples/optimized/dacapo/Atapoor.30._hecate_VFHENeuralNet.hevm"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"
T0=$(date +%s)

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }

# Independent verify, timed at each thread count in $VERIFY_THREADS (OpenMP). The
# verdict comes from the first count; every run must agree.
VERIFY_THREADS="${VERIFY_THREADS:-8 128}"
verify_timed() {  # verify_timed <args...>: writes verify_t<n>.log + verify_secs_t<n> per count
  local n t0
  for n in $VERIFY_THREADS; do
    t0=$(date +%s.%N)
    OMP_NUM_THREADS=$n "$HECATE/build/bin/verify" "$@" > "$OUT/verify_t$n.log" 2>&1
    awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.2f\n", b-a}' > "$OUT/verify_secs_t$n"
  done
  cp "$OUT/verify_t${VERIFY_THREADS%% *}.log" "$OUT/verify.log"
}
verify_times() {  # "x s (8 threads), y s (128 threads)" + verdict agreement
  local n out="" v0="" v
  for n in $VERIFY_THREADS; do
    out="$out${out:+, }$(cat "$OUT/verify_secs_t$n" 2>/dev/null || echo ?) s ($n threads)"
    v=$(grep -oE '^verify: (ACCEPT|REJECT)' "$OUT/verify_t$n.log" 2>/dev/null | tail -1)
    [ -z "$v0" ] && v0=$v; [ "$v" = "$v0" ] || out="$out [VERDICT DIFFERS at $n threads: $v]"
  done
  echo "$out"
}

cd "$HECATE" || die "no $HECATE"
[ -x venv/bin/ninja ] && NINJA=$HECATE/venv/bin/ninja || NINJA=ninja

# The chain (atapoor.txt step 3). Exported for every later step.
export HECATE_LATTIGO_LOGN=13 HECATE_LATTIGO_QCOUNT=6 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export ATAPOOR_K0=5
export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-$HOME/.hevm/tmp}"; mkdir -p "$TMPDIR"

if [ "${SUMMARY_ONLY:-0}" = 1 ]; then
  step "summary only: $OUT"
else
# ---- preflight ---------------------------------------------------------------
for t in python3 nvidia-smi; do command -v $t >/dev/null || die "$t not on PATH"; done
if [ -e "$PLAN" ] && [ -n "$(ls -A "$PLAN" 2>/dev/null)" ]; then
  [ "${WIPE:-0}" = 1 ] || die "$PLAN exists ($(du -sh "$PLAN" | cut -f1)). Keys from an earlier revision are invalid; rerun with WIPE=1 to delete it"
  step "wiping $PLAN"; rm -rf "$PLAN"
fi
free_gb=$(df -B1 --output=avail "$(dirname "$PLAN")" | tail -1 | awk '{printf "%.0f", $1/1e9}')
[ "$free_gb" -ge 200 ] || die "need ~200 GB free for $PLAN, have $free_gb GB"
step "preflight ok: $(nvidia-smi -L | grep -c '^GPU') GPU(s), $free_gb GB free, log $LOG"

# ---- 1. chain ----------------------------------------------------------------
step "1/7 chain -> N=2^13, q_count 6"
sed -i -E 's/^(  N_log2:)[[:space:]]*[0-9]+/\1 13/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 6/' tools/prime_catalog.spec.yaml
grep -qE '^  N_log2: 13' tools/prime_catalog.spec.yaml && grep -qE '^  q_count: 6' tools/prime_catalog.spec.yaml \
  || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"

# ---- 2. rebuild --------------------------------------------------------------
step "2/7 rebuild"
rm -f build/lib/libLATTIGO_HEVM.so
(cd build && run $NINJA) || die "build"
for b in build/bin/hecate-opt build/bin/verify build/bin/vfhe_prove_tool \
         build/lib/libLATTIGO_HEVM.so build/lib/libSEAL_HEVM.so; do
  [ -e "$b" ] || die "missing $b after build"; done
# The Python HEVM reuses ~/.hevm/LATTIGO and only regenerates it when absent.
[ -d "$HOME/.hevm/LATTIGO" ] && mv "$HOME/.hevm/LATTIGO" "$HOME/.hevm/LATTIGO.old.$(date +%s)"

# ---- 4. trace + compile ------------------------------------------------------
step "3-4/7 trace + compile"
cd examples
mkdir -p optimized/dacapo traced
run python3 benchmarks/Atapoor.py 5 || die "trace"
run "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe --vfhe-regions \
  --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
  traced/Atapoor.mlir -o optimized/dacapo/Atapoor.30.mlir || die "compile"
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/Atapoor.30.maintenance_plan.json'))['caps'])))")
echo "$CAPS" > "$OUT/caps"
step "    caps=[$CAPS]"

# ---- 5. keygen ---------------------------------------------------------------
step "5/7 keygen"
mkdir -p "$PLAN"; t=$(date +%s)
printf '\n' | env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_SCHED=0 HECATE_VFHE_SINK=lattice \
  HECATE_CRS_GENONLY=1 HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 \
  HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \
  python3 tests/Atapoor.py dacapo 30 LATTIGO CPU > "$OUT/keygen.log" 2>&1
echo $(( $(date +%s) - t )) > "$OUT/keygen_secs"
keys=$(find "$PLAN" -name '*.crs' | wc -l)
step "    keys: $keys"
[ "$keys" -gt 0 ] || die "keygen produced no keys (see $OUT/keygen.log)"

# ---- 6. prove ----------------------------------------------------------------
step "6/7 prove"
mkdir -p "$PROOFS"
printf '\n' | env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS="$CAPS" \
  HECATE_VFHE_PROOF_DIR="$PROOFS" HECATE_EXPECT_OUT="$EXPECT" \
  HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
  HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=8 HECATE_SCHED_EVICT_OPS=32 \
  HECATE_SCHED_HOST_GB=800 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
  HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
  python3 tests/Atapoor.py dacapo 30 LATTIGO CPU > "$OUT/prove.log" 2>&1

# ---- 7. verify ---------------------------------------------------------------
step "7/7 verify (independent; threads: $VERIFY_THREADS)"
verify_timed "$PROOFS" "$S.sidecar.json" "$S.crs_plan.json" \
  optimized/dacapo/Atapoor.30.mlir "$PLAN" --expect "$EXPECT"
cd "$HECATE"
fi

# ---- summary -----------------------------------------------------------------
V="$OUT/verify.log"; P=$(tr '\r' '\n' < "$OUT/prove.log" 2>/dev/null)
tally() { grep -m1 -E "^ *$1" "$V" | sed -E 's/^ *[^:]+: *//; s/ +\(.*//'; }
# Count the keys the proofs LOADED (the paper's convention), not every .crs in the
# store; the verifier's distinct-key count is printed beside it as a cross-check.
used_keys() {  # used_keys <key dir> <log files...>: prints "<count> <bytes>"
  local dir=$1; shift
  cat "$@" 2>/dev/null | tr '\r' '\n' | grep -oE "$dir/[^ ]+\.crs" | sort -u | while read -r f; do
    echo "K $(stat -c %s "$f" "${f%.crs}.vk" "$f.meta" 2>/dev/null | awk '{s+=$1} END{print s+0}')"
  done | awk '{n++; s+=$2} END{print n+0, s+0}'
}
read -r keys used_bytes <<< "$(used_keys "$PLAN" "$OUT/prove.log")"
store_keys=$(find "$PLAN" -name '*.crs' 2>/dev/null | wc -l)
vkeys=$(grep -oE '[0-9]+ distinct key\(s\)' "$OUT/verify.log" 2>/dev/null | grep -oE '^[0-9]+' | tail -1)
verdict=$(grep -oE '^verify: (ACCEPT|REJECT)' "$V" | tail -1)
payload=$(ls "$PROOFS" 2>/dev/null | wc -l)
mix=$(ls "$PROOFS" 2>/dev/null | sed -E 's/^(op|rg)[0-9]+\.l[0-9]+\.//; s/^drop\.//; s/\.vfp$//; s/__.*//' \
      | sed -E 's/^region_.*/region/' | sort | uniq -c | sort -rn | awk '{printf "%s%s %s", (NR>1?" / ":""), $2, $1}')
{
echo
echo "==================== Atapoor k0=5 reproduction summary ===================="
printf "%-13s %s\n" "caps"     "[$(cat "$OUT/caps" 2>/dev/null)]"
printf "%-13s %s\n" "proofs"   "$(tally 'verified PASS') PASS / $(tally 'verified FAIL') FAIL"
printf "%-13s %s\n" "CRS"      "$keys keys used, $(awk -v u="$used_bytes" 'BEGIN{printf "%.1f GB", u/1e9}'), $(cat "$OUT/keygen_secs" 2>/dev/null) s"
printf "%-13s %s\n" ""         "(verifier: ${vkeys:-?} distinct; store $store_keys keys, $(du -s -B1 --apparent-size "$PLAN" 2>/dev/null | awk '{printf "%.1f GB", $1/1e9}'))"
printf "%-13s %s\n" "prove"    "$(echo "$P" | grep -oE 'latency \(s\): [0-9.]+' | tail -1 | grep -oE '[0-9.]+$') s"
printf "%-13s %s\n" "rms"      "$(echo "$P" | grep -oE '^rms: [0-9.e+-]+' | tail -1 | cut -d' ' -f2)"
printf "%-13s %s\n" "payload"  "$payload files, $(du -s -B1 --apparent-size "$PROOFS" 2>/dev/null | awk '{printf "%.1f MB", $1/1e6}')"
printf "%-13s %s\n" ""         "$mix"
echo
printf "%-13s %s\n" "verify"   "$(verify_times)"
echo
echo "stage 7    ${verdict:-verify: (no verdict -- see $V)}"
printf "             %-12s %s PASS / %s FAIL\n" "per-proof" "$(tally 'verified PASS')" "$(tally 'verified FAIL')"
printf "             %-12s %s pinned / %s unpinned\n" "endpoints" "$(tally 'pinned  ')" "$(tally unpinned)"
printf "             %-12s %s / %s declared edges matched\n" "composition" "$(tally matched)" "$(tally 'declared edges')"
printf "             %-12s %s\n" "nets" "$(tally nets)"
printf "             %-12s %s\n" "cross-prime" "$(tally cross-prime)"
echo
echo "total $(( ($(date +%s) - T0) / 60 )) min; logs in $OUT"
echo "==========================================================================="
} | tee "$OUT/summary.txt"

[ "$verdict" = "verify: ACCEPT" ]
