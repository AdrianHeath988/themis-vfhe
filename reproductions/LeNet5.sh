#!/usr/bin/env bash
# One-line reproduction of the LeNet-5 workload (LeNetSq8: square
# activations, MNIST-trained weights, binary rotations via HECATE_ROT_BINARY=8192,
# which the benchmark sets itself) -- reproductions/LeNet5.txt, steps 1-8.
#
#   bash reproductions/LeNet5.sh            # refuses to reuse an existing key store
#   WIPE=1 bash reproductions/LeNet5.sh     # delete $PLAN first
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/LeNet5.sh   # re-print an earlier run's summary
#
# Assumes the atapoor.txt Environment is live and steps 2a/2b were built once.
# Full output goes to $OUT/run.log; the terminal gets one line per step and the summary
# at the end. Exit status 0 iff the independent verifier ACCEPTs.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-lenet5}"
OUT="${OUT:-$HECATE/results/repro_lenet5_$(date +%Y%m%d_%H%M%S)}"
LOG="$OUT/run.log"; PROOFS="$OUT/artifacts"; EXPECT="$OUT/lenet5.expect"
BENCH=LeNetSq8; FUNC=LeNetSq8
MLIR="$HECATE/examples/optimized/dacapo/$BENCH.30.mlir"
S="$HECATE/examples/optimized/dacapo/$BENCH.30._hecate_$FUNC.hevm"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"
T0=$(date +%s)

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }
secs() { echo $(( $(date +%s) - $1 )); }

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

# Native chain: Q = 8 x ~30-bit, P = 1 x ~31-bit. No big-integer limbs, so every proof
# stays on the native 128-bit prover path (paper §5.4).
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
VFHE_FLAGS=""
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
free_tb=$(df -B1 --output=avail "$(dirname "$PLAN")" | tail -1 | awk '{printf "%.1f", $1/1e12}')
awk -v f="$free_tb" 'BEGIN{exit !(f >= 10)}' || die "need ~10 TB free for $PLAN, have $free_tb TB"
step "preflight ok: $(nvidia-smi -L | grep -c '^GPU') GPU(s), $free_tb TB free, log $LOG"

# ---- 1. chain ----------------------------------------------------------------
step "1/8 chain -> N=2^14, q_count 8 (8x30, P 31)"
sed -i -E 's/^(  N_log2:)[[:space:]]*[0-9]+/\1 14/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 8/' tools/prime_catalog.spec.yaml
grep -qE '^  N_log2: 14' tools/prime_catalog.spec.yaml && grep -qE '^  q_count: 8' tools/prime_catalog.spec.yaml \
  || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"

# ---- 2. rebuild --------------------------------------------------------------
step "2/8 rebuild"
rm -f build/lib/libLATTIGO_HEVM.so
(cd build && run $NINJA) || die "build"
for b in build/bin/hecate-opt build/bin/verify build/bin/vfhe_prove_tool build/bin/vfhe_crs_plan_gen \
         build/lib/libLATTIGO_HEVM.so; do [ -e "$b" ] || die "missing $b after build"; done
# The Python HEVM reuses ~/.hevm/LATTIGO and only regenerates it when absent.
[ -d "$HOME/.hevm/LATTIGO" ] && mv "$HOME/.hevm/LATTIGO" "$HOME/.hevm/LATTIGO.old.$(date +%s)"

# ---- 3. trace + compile ------------------------------------------------------
step "3/8 trace + compile"
cd examples
mkdir -p optimized/dacapo traced
# LeNetSq8.py defaults HECATE_ROT_BINARY=8192 (13 rotation offsets); exported here too
# so the setting is visible in this script.
HECATE_ROT_BINARY=8192 run python3 benchmarks/$BENCH.py || die "trace"
rm -f optimized/dacapo/$BENCH.30*
run "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe --vfhe-regions $VFHE_FLAGS \
  --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
  traced/$BENCH.mlir -o optimized/dacapo/$BENCH.30.mlir || die "compile"
grep -q bootstrapc "$MLIR" && die "the compiled program contains a bootstrap -- the level budget is wrong"
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/$BENCH.30.maintenance_plan.json'))['caps'])))")
echo "$CAPS" > "$OUT/caps"
step "    caps=[$CAPS]"

# ---- 4. FHE baseline ---------------------------------------------------------
step "4/8 unverified FHE run"
printf '\n' | python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$OUT/fhe.log" 2>&1 || die "FHE run"

# ---- 5. keygen ---------------------------------------------------------------
step "5/8 keygen (plan-driven keys, then the trace-derived ones)"
mkdir -p "$PLAN"; t=$(date +%s)
env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 \
  "$HECATE/build/bin/vfhe_crs_plan_gen" lattigo "$S.crs_plan.json" > "$OUT/plangen.log" 2>&1
# PROVE_GPUS=8: plan-gen already baked the relin/rotate keys, so this trace pass only
# bakes region keys, which are small (2.5-4.5 GB per child).
printf '\n' | env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_SCHED=0 HECATE_VFHE_SINK=lattice \
  HECATE_CRS_GENONLY=1 HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 \
  HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \
  python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$OUT/keygen.log" 2>&1
secs $t > "$OUT/keygen_secs"
keys=$(find "$PLAN" -name '*.crs' | wc -l)
step "    keys: $keys in $(cat "$OUT/keygen_secs") s"
[ "$keys" -gt 0 ] || die "keygen produced no keys (see $OUT/plangen.log, $OUT/keygen.log)"

# ---- 6. prove ----------------------------------------------------------------
# SCHED_KEYS=1 / HOST_GB=300: at SCHED_KEYS=2 the 31 GB rotate keys plus per-proof
# working state OOM the 1 TB host (measured: 21 GB free, swap full, a server killed).
step "6/8 prove"
mkdir -p "$PROOFS"
printf '\n' | env OMP_NUM_THREADS=11 OMP_WAIT_POLICY=passive \
  HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS="$CAPS" \
  HECATE_VFHE_PROOF_DIR="$PROOFS" HECATE_EXPECT_OUT="$EXPECT" \
  HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
  HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=1 HECATE_SCHED_EVICT_OPS=32 \
  HECATE_SCHED_HOST_GB=300 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
  HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
  python3 tests/$BENCH.py dacapo 30 LATTIGO CPU > "$OUT/prove.log" 2>&1

# ---- 7. verify ---------------------------------------------------------------
step "7/8 verify (independent; threads: $VERIFY_THREADS)"
verify_timed "$PROOFS" "$S.sidecar.json" "$S.crs_plan.json" "$MLIR" "$PLAN" --expect "$EXPECT"
cd "$HECATE"
step "8/8 summary"
fi

# ---- summary -----------------------------------------------------------------
V="$OUT/verify.log"; P=$(tr '\r' '\n' < "$OUT/prove.log" 2>/dev/null)
tally() { grep -m1 -E "^ *$1" "$V" | sed -E 's/^ *[^:]+: *//; s/ +\(.*//'; }
latency() { tr '\r' '\n' < "$1" 2>/dev/null | grep -oE 'latency \(s\): [0-9.]+' | tail -1 | grep -oE '[0-9.]+$'; }
# CRS keys/size count the keys the proofs LOADED (the paper's convention), not every
# .crs in the store: keygen also bakes per-op keys no proof uses. The verifier's
# distinct-key count is printed beside it as a cross-check.
used=$(tr '\r' '\n' < "$OUT/prove.log" 2>/dev/null | grep -oE "$PLAN/[^ ]+\.crs" | sort -u)
keys=$(printf '%s\n' "$used" | grep -c .)
used_bytes=$(printf '%s\n' "$used" | grep . | while read -r f; do
  stat -c %s "$f" "${f%.crs}.vk" "$f.meta" 2>/dev/null; done | awk '{s+=$1} END{print s+0}')
store_keys=$(find "$PLAN" -name '*.crs' 2>/dev/null | wc -l)
vkeys=$(grep -oE '[0-9]+ distinct key\(s\)' "$V" 2>/dev/null | grep -oE '^[0-9]+' | tail -1)
verdict=$(grep -oE '^verify: (ACCEPT|REJECT)' "$V" | tail -1)
prove_s=$(latency "$OUT/prove.log"); fhe_s=$(latency "$OUT/fhe.log")
gates=$(echo "$P" | grep -E 'verify=PASS|proof=OK' | grep -oE 'constraints=[0-9]+' | cut -d= -f2 | awk '{s+=$1} END{print s+0}')
table3=$(MLIR="$MLIR" S="$S" RP="${MLIR%.mlir}.region_plan.json" MP="${MLIR%.mlir}.maintenance_plan.json" python3 - <<'PY'
import json, os, re, collections
mlir = open(os.environ["MLIR"]).read()
ops = re.findall(r'"ckks\.([a-z_]+)"', mlir)
marks = re.findall(r'vfhe\.mark [^{]*\{([^}]*)\}', mlir)
kind = lambda m: re.search(r'op_kind = "([a-z_]+)"', m).group(1)
k = collections.Counter(kind(m) for m in marks)
pointwise = k["add"] + k["sub"] + k["mul"] + k["mulcp"] + k["negate"]  # the convention of the compiler block
ents = json.load(open(os.environ["S"] + ".sidecar.json"))["entries"]
inreg = [e for e in ents if e.get("rgn_id", -1) >= 0]
boards = len({(e["rgn_id"], e["limb_index"]) for e in inreg})
slot = lambda t: "_".join(t.split("_")[-2:])
region_keys = len({(e["rgn_crs_id"], slot(e["topology_key"])) for e in inreg})
rp = json.load(open(os.environ["RP"]))
plan = json.load(open(os.environ["S"] + ".crs_plan.json"))["crs"]
maint_keys = sum(e["op_kind"] in ("rotate", "rescale", "relin", "modswitch", "rescale_dropped") for e in plan)
mp = json.load(open(os.environ["MP"]))
print(f"FHE ops        {len(ops)}  ({len(ops) - ops.count('encode')} homomorphic + {ops.count('encode')} encode)")
print(f"marks          {len(marks)}")
print(f"regioned       {pointwise} -> {boards}   (pointwise marks -> region boards)")
print(f"shapes->groups {rp['num_distinct_shapes']} -> {rp['group_count']}")
print(f"CRS keys       pointwise {region_keys}, total {region_keys + maint_keys}   (crs_plan lists {len(plan)} incl. unused per-op keys)")
print(f"maintenance    {len(marks) - pointwise} ops")
print(f"K (caps)       {mp['num_blueprint_rungs']} ({', '.join(map(str, mp['caps']))})")
PY
)
limbs=$(grep -oE 'mod_count = [0-9]+' "$MLIR" 2>/dev/null | grep -oE '[0-9]+' | sort -n | tail -1)
{
echo
echo "==================== LeNet-5 reproduction summary ==================="
echo "chain          N=2^14, Q = 8x30, P = 31"
echo
echo "compiler"
echo "$table3" | sed 's/^/  /'
echo
echo "runtime"
printf "  %-13s %s\n" "N"        "2^14"
printf "  %-13s %s\n" "limbs"    "${limbs:-?}"
printf "  %-13s %s\n" "proofs"   "$(tally 'verified PASS') PASS / $(tally 'verified FAIL') FAIL"
printf "  %-13s %s\n" "CRS keys" "$keys used (verifier: ${vkeys:-?} distinct; $store_keys in store)"
printf "  %-13s %s\n" "CRS size" "$(awk -v u="$used_bytes" -v t="$(du -s -B1 --apparent-size "$PLAN" 2>/dev/null | cut -f1)" \
  'BEGIN{printf "%s used (%.2f TB store)", (u>0 ? sprintf("%.2f TB", u/1e12) : "?"), t/1e12}')"
printf "  %-13s %s\n" "gates"    "$(awk -v g="${gates:-0}" 'BEGIN{printf "%.2f B (%d)", g/1e9, g}')"
printf "  %-13s %s\n" "CRS gen"  "$(awk -v s="$(cat "$OUT/keygen_secs" 2>/dev/null)" 'BEGIN{printf "%.1f min", s/60}')"
printf "  %-13s %s\n" "prove"    "${prove_s:-?} s"
printf "  %-13s %s\n" "FHE"      "${fhe_s:-?} s"
printf "  %-13s %s\n" "prove/FHE" "$(awk -v a="${prove_s:-0}" -v b="${fhe_s:-0}" 'BEGIN{if(b>0) printf "%.0fx", a/b; else print "?"}')"
printf "  %-13s %s\n" "verify"   "$(verify_times)"
printf "  %-13s %s\n" "rms"      "$(echo "$P" | grep -oE '^rms: [0-9.e+-]+' | tail -1 | cut -d' ' -f2)"
echo
echo "verify     ${verdict:-verify: (no verdict -- see $V)}"
printf "             %-12s %s PASS / %s FAIL\n" "per-proof" "$(tally 'verified PASS')" "$(tally 'verified FAIL')"
printf "             %-12s %s pinned / %s unpinned\n" "endpoints" "$(tally 'pinned  ')" "$(tally unpinned)"
printf "             %-12s %s / %s declared edges matched\n" "composition" "$(tally matched)" "$(tally 'declared edges')"
printf "             %-12s %s\n" "cross-prime" "$(tally cross-prime)"
echo
echo "total $(( ($(date +%s) - T0) / 60 )) min; logs in $OUT"
echo "======================================================================="
} | tee "$OUT/summary.txt"

[ "$verdict" = "verify: ACCEPT" ]
