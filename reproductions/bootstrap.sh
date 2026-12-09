#!/usr/bin/env bash
# One-line reproduction of the bootstrap experiment (reproductions/bootstrap.txt, steps 1-8).
#
#   bash reproductions/bootstrap.sh            # refuses to touch an existing work dir
#   WIPE=1 bash reproductions/bootstrap.sh     # wipe build/verify_gate_13q3d32 first
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/bootstrap.sh   # re-print an earlier run's summary
#
# Assumes the atapoor.txt Environment is live and steps 2a/2b were built once.
# Optional: LATTICE_ESTIMATOR=<clone of malb/lattice-estimator> with `sage` on PATH
# enables step 8. Full output goes to $OUT/run.log; the terminal gets one line per
# step and the summary at the end. Exit status 0 iff the independent verifier ACCEPTs.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
W="$HECATE/build/verify_gate_13q3d32"
STEM="$HECATE/examples/optimized/dacapo/ToyBoot.30._hecate_ToyBoot.hevm"
OUT="${OUT:-$HECATE/results/repro_bootstrap_$(date +%Y%m%d_%H%M%S)}"
LOG="$OUT/run.log"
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
if [ "${SUMMARY_ONLY:-0}" = 1 ]; then   # re-print the summary of an existing OUT dir
  step "summary only: $OUT"
else
# ---- preflight --------------------------------------------------------------
for t in python3 nvidia-smi; do command -v $t >/dev/null || die "$t not on PATH"; done
[ -x venv/bin/ninja ] && NINJA=$HECATE/venv/bin/ninja || NINJA=ninja
if [ -e "$W" ] && [ -n "$(ls -A "$W" 2>/dev/null)" ]; then
  [ "${WIPE:-0}" = 1 ] || die "$W exists ($(du -sh "$W" | cut -f1)). Keys from an earlier revision are invalid; rerun with WIPE=1 to delete it"
  step "wiping $W"; rm -rf "$W"
fi
free_tb=$(df -B1 --output=avail "$HECATE/build" | tail -1 | awk '{printf "%.1f", $1/1e12}')
MIN_FREE_TB="${MIN_FREE_TB:-13.2}"  # the store peaked at <= 12 TiB (13.19 TB) in results/bootstrap_bench
awk -v f="$free_tb" -v m="$MIN_FREE_TB" 'BEGIN{exit !(f >= m)}' || die "need ~$MIN_FREE_TB TB free under build/, have $free_tb TB"
step "preflight ok: $(nvidia-smi -L | grep -c '^GPU') GPU(s), $free_tb TB free, log $LOG"

# ---- 1. chain -----------------------------------------------------------------
step "1/8 chain -> N=2^13, q_count 3"
sed -i -E 's/^(  N_log2:)[[:space:]]*[0-9]+/\1 13/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 3/' tools/prime_catalog.spec.yaml
grep -qE '^  N_log2: 13' tools/prime_catalog.spec.yaml && grep -qE '^  q_count: 3' tools/prime_catalog.spec.yaml \
  || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"

# ---- 2. rebuild ---------------------------------------------------------------
step "2/8 rebuild"
rm -f build/lib/libLATTIGO_HEVM.so
(cd build && run $NINJA) || die "build"
for b in build/bin/hecate-opt build/bin/verify build/bin/vfhe_prove_tool build/lib/libLATTIGO_HEVM.so; do
  [ -e "$b" ] || die "missing $b after build"; done

# ---- 3. context ---------------------------------------------------------------
step "3/8 fresh HEVM context"
[ -d "$HOME/.hevm/LATTIGO" ] && mv "$HOME/.hevm/LATTIGO" "$HOME/.hevm/LATTIGO.old.$(date +%s)"

# ---- 4. trace -----------------------------------------------------------------
step "4/8 trace ToyBoot"
mkdir -p examples/optimized/dacapo examples/traced
(cd examples && run python3 benchmarks/ToyBoot.py) || die "trace"

# ---- 5. keygen ----------------------------------------------------------------
step "5/8 keygen (expect ~16 h)"
bash tools/bake_toyboot_13q3d32.sh > "$OUT/bake.log" 2>&1
keys=$(find "$W/keys" -name '*.crs' 2>/dev/null | wc -l)
step "    keys: $keys"
[ "$keys" -gt 0 ] || die "keygen produced no keys (see $OUT/bake.log)"

# ---- 6+7. prove + independent verify -----------------------------------------
step "6-7/8 prove + independent verify (expect ~6.5 h)"
bash tools/prove_toyboot_13q3d32.sh > "$OUT/prove.log" 2>&1
tr '\r' '\n' < "$OUT/prove.log" | sed -n '/8\/8/,$p' > "$OUT/verify_gate.log"
step "    timed verify (threads: $VERIFY_THREADS)"
verify_timed "$W/proofs" "$W/keys/Lattigo_sidecar_expanded.json" "$STEM.crs_plan.json" "$W/keys" \
  --pubconst "$W/pubconst" --expect "$W/verify.expect"

# ---- 8. security --------------------------------------------------------------
if command -v sage >/dev/null && [ -n "${LATTICE_ESTIMATOR:-}" ]; then
  step "8/8 security estimate"
  sage -python reproductions/lwe_security.sage.py rough > "$OUT/security_rough.log" 2>&1
  sage -python reproductions/lwe_security.sage.py full  > "$OUT/security_full.log"  2>&1
else
  step "8/8 security estimate SKIPPED (set LATTICE_ESTIMATOR and put sage on PATH)"
fi

fi
# Count the keys the proofs LOADED (the paper's convention), not every .crs in the
# store; the verifier's distinct-key count is printed beside it as a cross-check.
used_keys() {  # used_keys <key dir> <log files...>: prints "<count> <bytes>"
  local dir=$1; shift
  cat "$@" 2>/dev/null | tr '\r' '\n' | grep -oE "$dir/[^ ]+\.crs" | sort -u | while read -r f; do
    echo "K $(stat -c %s "$f" "${f%.crs}.vk" "$f.meta" 2>/dev/null | awk '{s+=$1} END{print s+0}')"
  done | awk '{n++; s+=$2} END{print n+0, s+0}'
}
read -r keys used_bytes <<< "$(used_keys "$W/keys" "$W"/dump/proof_logs/*.log "$OUT/prove.log")"
store_keys=$(find "$W/keys" -name '*.crs' 2>/dev/null | wc -l)
vkeys=$(grep -oE '[0-9]+ distinct key\(s\)' "$OUT/verify.log" 2>/dev/null | grep -oE '^[0-9]+' | tail -1)

# ---- summary ------------------------------------------------------------------
B=$(tr '\r' '\n' < "$OUT/bake.log"); P=$(tr '\r' '\n' < "$OUT/prove.log"); V="$OUT/verify.log"
tally() { grep -m1 -E "^ *$1" "$V" | sed -E 's/^ *[^:]+: *//; s/ +\(.*//'; }
chain=$(python3 - <<'PY'
import json, math, os
v = {s["id"]: int(s["value"]) for s in json.load(open(os.environ["HECATE"] + "/include/vfhe/prime_catalog.json"))["slots"]}
lg = lambda ids: sum(math.log2(v[i]) for i in ids)
rq = ["Q0_60", "Q14_28", "Q15_28", "Q16_28"]
bq = rq + ["Q36_39", "Q37_39"] + [f"Q{i}_60" for i in range(1, 9)] + ["Q39_56", "Q40_56", "Q41_56"]
bp = ["P1_61", "P2_61", "P3_61", "P4_61"]
print(f"{lg(bq):.1f} {lg(bp):.1f} {lg(bq)+lg(bp):.1f} {lg(rq)+lg(['P1_61','Q17_28']):.1f}")
PY
)
read -r bQ bP bQP rQP <<< "$chain"
serial=$(cat "$W"/dump/proof_logs/*.log 2>/dev/null | grep -oE '\[proof-timing\].*' \
  | awk '{for(i=1;i<=NF;i++){split($i,a,"=");v[a[1]]+=a[2]+0}; n++}
         END{printf "%.0f s over %d timed proofs (prove %.0f / board+witness %.0f / crs_load %.0f)", v["total"]/1000, n, v["prove"]/1000, v["board+witness"]/1000, v["crs_load"]/1000}')
wall=$(echo "$P" | grep -oE 'vfhe_prove_all\] DONE.*' | tail -1 | grep -oE 'in [0-9]+s' | tr -dc 0-9)
ser_s=$(echo "$serial" | grep -oE '^[0-9]+')
verdict=$(grep -oE '^verify: (ACCEPT|REJECT)' "$V" | tail -1)
sec() { [ -f "$OUT/security_$1.log" ] && grep -E 'min over' "$OUT/security_$1.log" | grep -oE '[0-9.]+ bits' | tr '\n' ' '; }

{
echo
echo "=================== bootstrap reproduction summary ==================="
printf "%-13s %s\n" "chain"     "bootstrap Q $bQ bits (17 primes) + P $bP bits (4x61)"
printf "%-13s %s\n" "log2(QP)"  "$bQP bits (bootstrap); $rQP bits (program chain)"
printf "%-13s %s\n" "security"  "${LATTICE_ESTIMATOR:+full A/B/C: $(sec full)| core-SVP: $(sec rough)}"
printf "%-13s %s\n" "compile"   "$(echo "$B" | grep -m1 -oE 'planned keys: [0-9]+')"
printf "%-13s %s\n" "keygen"    "$(echo "$B" | grep -oE 'crs-plan-gen\] DONE generated=[0-9]+ failed=[0-9]+.* in [0-9]+s' | sed -E 's/;.*//; s/^crs-plan-gen\] DONE /stage 4: /' | head -1)"
printf "%-13s %s\n" ""          "$(echo "$B" | grep -oE 'vfhe_crs_gen\] DONE.*' | tail -1 | sed -E 's/^vfhe_crs_gen\] DONE /stage 5: /')"
printf "%-13s %s\n" "CRS"       "$keys keys used, $(awk -v u="$used_bytes" 'BEGIN{printf "%.2f TiB (%.2f TB)", u/2^40, u/1e12}')"
printf "%-13s %s\n" ""          "(verifier: ${vkeys:-?} distinct; store $store_keys keys, $(du -s -B1 --apparent-size "$W/keys" | awk '{printf "%.2f TiB", $1/2^40}'))"
printf "%-13s %s\n" "manifest"  "$(wc -l < "$W/dump/ctos_proofs.manifest") lines"
printf "%-13s %s\n" "rms"       "$(echo "$P" | grep -oE 'rms: [0-9.e-]+' | tail -1 | cut -d' ' -f2)"
printf "%-13s %s\n" "proofs"    "$(tally 'verified PASS') PASS / $(tally 'verified FAIL') FAIL"
printf "%-13s %s\n" "prove"     "${wall:-?} s wall ($(awk -v s="${wall:-0}" 'BEGIN{printf "%.2f", s/3600}') h)"
printf "%-13s %s\n" "serial"    "$serial"
printf "%-13s %s\n" "speed-up"  "$(awk -v a="${ser_s:-0}" -v b="${wall:-0}" 'BEGIN{if(b>0) printf "%.2fx", a/b; else print "?"}') on $(nvidia-smi -L | grep -c '^GPU') GPU(s)"
echo
printf "%-13s %s\n" "verify"    "$(verify_times)"
echo
echo "stage 8    ${verdict:-verify: (no verdict -- see $V)}"
printf "             %-12s %s / %s / %s\n" "plan" "undeclared $(tally UNDECLARED)" "relabelled $(tally RELABELLED)" "missing $(tally MISSING)"
printf "             %-12s %s pinned / %s unpinned\n" "endpoints" "$(tally 'pinned  ')" "$(tally unpinned)"
printf "             %-12s %s / %s declared edges matched\n" "composition" "$(tally matched)" "$(tally 'declared edges')"
printf "             %-12s %s\n" "nets" "$(tally nets)"
printf "             %-12s %s\n" "cross-prime" "$(tally cross-prime)"
echo
echo "total $(( ($(date +%s) - T0) / 3600 )) h; logs in $OUT"
echo "======================================================================"
} | tee "$OUT/summary.txt"

[ "$verdict" = "verify: ACCEPT" ]
