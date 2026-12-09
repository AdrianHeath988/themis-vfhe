#!/usr/bin/env bash
# Cascudo et al. (ePrint 2025/286) section 6.3 "Medium" circuit, NoiseFlood(ModSwitch((x-w)^2))
# with LAMBDA flooding ciphertexts, end to end. Derived from reproductions/atapoor.sh.
#
#   WIPE=1 bash reproductions/cascudo.sh                   # full run, 8 GPUs, N=2^13
#   GPUS=1 SETUP_FROM=<earlier OUT> bash reproductions/cascudo.sh
#                                                          # prove + verify only, on 1 GPU, reusing
#                                                          # that run's chain, compile and keys
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/cascudo.sh # re-print an earlier run's summary
#   LAMBDA=128 (default)  flooding width;  LOGN=13 (default)
#
# Assumes the atapoor.txt Environment is live.
# Full output goes to $OUT/run.log; the terminal gets one line per step and the summary
# at the end. Exit status 0 iff the independent verifier ACCEPTs.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-cascudo}"
OUT="${OUT:-$HECATE/results/repro_cascudo_$(date +%Y%m%d_%H%M%S)}"
LOG="$OUT/run.log"; PROOFS="$OUT/artifacts"; EXPECT="$OUT/cascudo.expect"
S="$HECATE/examples/optimized/dacapo/Cascudo.30._hecate_Cascudo.hevm"
MLIR="$HECATE/examples/optimized/dacapo/Cascudo.30.mlir"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"
T0=$(date +%s)

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }

# Independent verify, timed at each thread count in $VERIFY_THREADS (OpenMP). The
# verdict comes from the first count; every run must agree.
VERIFY_THREADS="${VERIFY_THREADS:-1 8 48}"  # 48 = Cascudo et al.'s thread count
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

# The chain (as atapoor.txt step 3). Exported for every later step.
LOGN="${LOGN:-13}"
GPUS="${GPUS:-8}"
SETUP_FROM="${SETUP_FROM:-}"
export HECATE_LATTIGO_LOGN=$LOGN HECATE_LATTIGO_QCOUNT=6 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export CASCUDO_LAMBDA=${LAMBDA:-128}
# 1-GPU runs: hide the other devices as well as setting HECATE_PROVE_GPUS.
[ "$GPUS" -lt 8 ] && export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPUS-1)))
export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-$HOME/.hevm/tmp}"; mkdir -p "$TMPDIR"

if [ "${SUMMARY_ONLY:-0}" = 1 ]; then
  step "summary only: $OUT"
elif [ -n "$SETUP_FROM" ]; then
  step "reusing chain, compile and keys from $SETUP_FROM; $GPUS GPU(s)"
  for x in caps fhe.log keygen_secs; do cp "$SETUP_FROM/$x" "$OUT/" || die "no $SETUP_FROM/$x"; done
  [ -n "$(find "$PLAN" -name '*.crs' 2>/dev/null | head -1)" ] || die "no keys in $PLAN"
  CAPS=$(cat "$OUT/caps"); cd examples
  step "6/7 prove"
  mkdir -p "$PROOFS"
  printf '\n' | env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS="$CAPS" \
    HECATE_VFHE_PROOF_DIR="$PROOFS" HECATE_EXPECT_OUT="$EXPECT" \
    HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
    HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=8 HECATE_SCHED_EVICT_OPS=32 \
    HECATE_SCHED_HOST_GB=800 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
    HECATE_PROVE_GPUS=$GPUS HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
    python3 tests/Cascudo.py dacapo 30 LATTIGO CPU > "$OUT/prove.log" 2>&1
  step "7/7 verify (independent; threads: $VERIFY_THREADS)"
  verify_timed "$PROOFS" "$S.sidecar.json" "$S.crs_plan.json" \
    optimized/dacapo/Cascudo.30.mlir "$PLAN" --expect "$EXPECT"
  cd "$HECATE"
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
step "1/7 chain -> N=2^$LOGN, q_count 6"
sed -i -E "s/^(  N_log2:)[[:space:]]*[0-9]+/\1 $LOGN/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 6/" tools/prime_catalog.spec.yaml
grep -qE "^  N_log2: $LOGN" tools/prime_catalog.spec.yaml && grep -qE '^  q_count: 6' tools/prime_catalog.spec.yaml \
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
run python3 benchmarks/Cascudo.py "$CASCUDO_LAMBDA" || die "trace"
run "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe --vfhe-regions \
  --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
  traced/Cascudo.mlir -o optimized/dacapo/Cascudo.30.mlir || die "compile"
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/Cascudo.30.maintenance_plan.json'))['caps'])))")
echo "$CAPS" > "$OUT/caps"
step "    caps=[$CAPS]"

# FHE run of the vFHE compile with witness capture, as in the workload scripts.
step "    FHE run (vFHE compile, with capture)"
printf '\n' | python3 tests/Cascudo.py dacapo 30 LATTIGO CPU > "$OUT/fhe.log" 2>&1 || die "FHE run"

# ---- 5. keygen ---------------------------------------------------------------
step "5/7 keygen"
mkdir -p "$PLAN"; t=$(date +%s)
printf '\n' | env HECATE_CRS_PLAN_DIR="$PLAN" HECATE_SCHED=0 HECATE_VFHE_SINK=lattice \
  HECATE_CRS_GENONLY=1 HECATE_VFHE_MAINT_CAPS="$CAPS" HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 \
  HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \
  python3 tests/Cascudo.py dacapo 30 LATTIGO CPU > "$OUT/keygen.log" 2>&1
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
  HECATE_PROVE_GPUS=$GPUS HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
  python3 tests/Cascudo.py dacapo 30 LATTIGO CPU > "$OUT/prove.log" 2>&1

# ---- 7. verify ---------------------------------------------------------------
step "7/7 verify (independent; threads: $VERIFY_THREADS)"
verify_timed "$PROOFS" "$S.sidecar.json" "$S.crs_plan.json" \
  optimized/dacapo/Cascudo.30.mlir "$PLAN" --expect "$EXPECT"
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
latency() { tr '\r' '\n' < "$1" 2>/dev/null | grep -oE 'latency \(s\): [0-9.]+' | tail -1 | grep -oE '[0-9.]+$'; }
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
mix=$(ls "$PROOFS" 2>/dev/null | sed -E 's/^(op|rg)[0-9]+\.l[0-9]+\.//; s/^drop\.//; s/\.vfp$//; s/__.*//' \
      | sed -E 's/^region_.*/region/' | sort | uniq -c | sort -rn | awk '{printf "%s%s %s", (NR>1?" / ":""), $2, $1}')
{
echo
echo "==================== Cascudo Medium circuit (lambda=$CASCUDO_LAMBDA, $GPUS GPU) summary ===================="
echo "chain         N=2^$LOGN, 6 limbs"
echo "gpus          $GPUS (prove); verify on CPU"
echo "$table3"
echo
printf "%-13s %s\n" "caps"     "[$(cat "$OUT/caps" 2>/dev/null)]"
printf "%-13s %s\n" "proofs"   "$(tally 'verified PASS') PASS / $(tally 'verified FAIL') FAIL"
printf "%-13s %s\n" "CRS"      "$keys keys used, $(awk -v u="$used_bytes" 'BEGIN{printf "%.1f GB", u/1e9}'), $(cat "$OUT/keygen_secs" 2>/dev/null) s"
printf "%-13s %s\n" ""         "(verifier: ${vkeys:-?} distinct; store $store_keys keys, $(du -s -B1 --apparent-size "$PLAN" 2>/dev/null | awk '{printf "%.1f GB", $1/1e9}'))"
printf "%-13s %s\n" "gates"    "$(awk -v g="${gates:-0}" 'BEGIN{printf "%.3f B (%d)", g/1e9, g}')"
printf "%-13s %s\n" "prove"    "${prove_s:-?} s"
printf "%-13s %s\n" "FHE"      "${fhe_s:-?} s"
printf "%-13s %s\n" "prove/FHE" "$(awk -v a="${prove_s:-0}" -v b="${fhe_s:-0}" 'BEGIN{if(b>0) printf "%.0fx", a/b; else print "?"}')"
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
