#!/usr/bin/env bash
# ONE proving rep with artifacts, then the INDEPENDENT verifier, timed.
#
# The runner's `verify_cum` is the INLINE verify: it happens inside the prover, with
# the vk already resident from proving, and checks only the per-proof equation. No
# composition, no cross-prime binding, no endpoint pinning, no scale commensurability,
# no key loading. It is the prover checking its own work.
#
# build/bin/verify is a separate binary that links NO prover object (see the CMake
# comment: "this binary cannot produce a proof, only judge one"). It reads the
# artifacts and the sidecar, loads keys from disk itself, and runs every cross-proof
# check. Expect roughly 1.5-2x the inline figure -- on PEEV_Improved, 60.20 s against
# 38.76 s inline. That is the number a client actually pays, and the one to report.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export TMPDIR=$HOME/.hevm/tmp; mkdir -p "$TMPDIR"
export HECATE_CRS_PLAN_DIR=$HOME/.hevm/vfhe-crs-plan-zkopenfhe

OUT=$HECATE/results/zkopenfhe; mkdir -p "$OUT"; cd $HECATE/examples
PDIR=$OUT/artifacts; rm -rf "$PDIR"; mkdir -p "$PDIR"
STEM=zkOpenFHE.30._hecate_StandardLogRegInference.hevm
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/zkOpenFHE.30.maintenance_plan.json'))['caps'])))")

echo "=== [1/2] one proving rep, artifacts written  (caps=[$CAPS])"
t0=$(date +%s)
env HECATE_VFHE_PROOF_DIR=$PDIR \
    HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS=$CAPS \
    HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
    HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=2 HECATE_SCHED_EVICT_OPS=32 \
    HECATE_SCHED_HOST_GB=450 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
    HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
  bash -c 'printf "\n" | python3 tests/zkOpenFHE.py dacapo 30 LATTIGO CPU' > "$OUT/rv.log" 2>&1
wall=$(( $(date +%s) - t0 ))
lat=$(grep -oE "latency \(s\): [0-9.]+" "$OUT/rv.log" | grep -oE "[0-9.]+")
pass=$(grep -cE "verify=PASS|proof=OK" "$OUT/rv.log")
fail=$(grep -cE "verify=FAIL|proof=FAIL|not satisfied|missing CRS|PROOFS LOST|INCOMPLETE" "$OUT/rv.log")
# Match the "prove/verify split" lines ONLY. Grepping every verify=NNNms also picks up
# the per-op [proof-timing] lines and sums the same work twice: it reported 3529.941 s
# against a true 12.853 s.
ver=$(grep -oE "prove/verify split: prove=[0-9]+ms verify=[0-9]+ms" "$OUT/rv.log" \
      | grep -oE "verify=[0-9]+" | grep -oE "[0-9]+" | paste -sd+ | bc)
rms=$(grep -oE "rms: [0-9.e+-]+" "$OUT/rv.log" | cut -d' ' -f2)
gates=$(grep -E 'verify=PASS|proof=OK' "$OUT/rv.log" | grep -oE "constraints=[0-9]+" | cut -d= -f2 | paste -sd+ | bc)
echo "RESULT proofs=$pass fail=$fail prove_wall=${lat}s wall=${wall}s verify_INLINE=$(echo "scale=3;${ver:-0}/1000"|bc)s rms=$rms gates=${gates:-0}"
echo "  artifacts: $(find $PDIR -name '*.vfp' | wc -l)"

echo "=== [2/2] INDEPENDENT verifier, timed at 1 and 8 threads"
for T in 1 8; do
  t0=$(date +%s%N)
  OMP_NUM_THREADS=$T $HECATE/build/bin/verify "$PDIR" \
    "optimized/dacapo/${STEM}.sidecar.json" > "$OUT/verify_t$T.log" 2>&1
  rc=$?
  echo "  threads=$T  wall=$(echo "scale=2;($(date +%s%N)-$t0)/1000000000"|bc)s  rc=$rc"
done
echo "--- independent verifier verdict:"
grep -E "verified PASS|verified FAIL|no key on disk|UNREADABLE|cross-prime|distinct key|ct\+ct add|UNSOUND" "$OUT/verify_t8.log" | sed 's/^/  /'
echo "--- payload:"
$HECATE/build/bin/vfhe_payload_summary "$PDIR" 2>/dev/null | tail -5 | sed 's/^/  /'
