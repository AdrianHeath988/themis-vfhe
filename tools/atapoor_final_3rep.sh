#!/usr/bin/env bash
# Release measurement: Atapoor at the winning config, 3 reps, median reported.
# Run against the tree with the board cache reverted.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=13 HECATE_LATTIGO_QCOUNT=6 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
OUT=$HECATE/results/atapoor; mkdir -p "$OUT"; cd $HECATE/examples
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/Atapoor.30.maintenance_plan.json'))['caps'])))")
echo "caps=[$CAPS]"

for rep in 1 2 3; do
  f="$OUT/final_r${rep}.log"
  t0=$(date +%s)
  HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS=$CAPS \
  HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
  HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=8 HECATE_SCHED_EVICT_OPS=32 \
  HECATE_SCHED_HOST_GB=800 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
  HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
    bash -c 'printf "\n" | python3 tests/Atapoor.py dacapo 30 LATTIGO CPU' > "$f" 2>&1
  wall=$(( $(date +%s) - t0 ))
  lat=$(grep -oE "latency \(s\): [0-9.]+" "$f" | grep -oE "[0-9.]+")
  pass=$(grep -cE "verify=PASS|proof=OK" "$f")
  fail=$(grep -cE "verify=FAIL|proof=FAIL|not satisfied|missing CRS|PROOFS LOST|INCOMPLETE")
  ver=$(grep -oE "prove/verify split: prove=[0-9]+ms verify=[0-9]+ms" "$f" \
        | grep -oE "verify=[0-9]+" | grep -oE "[0-9]+" | paste -sd+ | bc)
  rms=$(grep -oE "rms: [0-9.e+-]+" "$f" | cut -d' ' -f2)
  echo "REP$rep prove_wall=${lat}s wall=${wall}s proofs=$pass fail=$fail verify_cum=$(echo "scale=2;${ver:-0}/1000"|bc)s rms=$rms"
done

echo "--- median over 3 reps ---"
grep -hoE "latency \(s\): [0-9.]+" "$OUT"/final_r{1,2,3}.log | grep -oE "[0-9.]+" \
  | sort -n | awk '{a[NR]=$1} END{printf "prove_wall median=%.2fs  (min=%.2f max=%.2f)\n", a[2], a[1], a[NR]}'
