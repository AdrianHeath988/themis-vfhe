#!/usr/bin/env bash
# ONE rep each for PEEV and PEEV_Improved, with proof artifacts written so the
# client-bound payload can be measured.
#
# Note on timing: writing one artifact per proof adds I/O, so these wall times are
# NOT directly comparable to the clean 3-rep medians. PEEV already has a clean
# median (1372.86s over 3 reps); PEEV_Improved's number here is its first, and
# carries the artifact-write overhead -- reported as such.
#
# The two circuits use DIFFERENT key stores:
#   PEEV          -> flat fnv-addressed  ~/.hevm/vfhe-crs        (29 keys, 299 GB)
#   PEEV_Improved -> plan-addressed      ~/.hevm/vfhe-crs-plan   (143 keys, 2.9 TB)
# so HECATE_CRS_PLAN_DIR is set for the second and MUST NOT be set for the first.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
# /tmp is tmpfs (RAM). vm.go spills ~200 MB per relin trace there and only cleans up on a
# clean exit, so killed runs leak straight into RAM. Keep the spills on disk.
export TMPDIR=$HOME/.hevm/tmp
mkdir -p "$TMPDIR"
cd $HECATE/examples

one_rep() {  # $1 bench, $2 K, $3 plan_dir ("" = flat cache), $4 K-env-var name
  local B=$1 K=$2 PLAN=$3 KV=$4
  local OUT=$HECATE/results/peev/$B; mkdir -p "$OUT"
  local PDIR=$HECATE/results/peev/artifacts_$B; rm -rf "$PDIR"; mkdir -p "$PDIR"
  local CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/$B.30.maintenance_plan.json'))['caps'])))")
  echo "=== $B (K=$K) caps=[$CAPS] store=${PLAN:-flat}"
  local t0=$(date +%s)
  env $KV=$K ${PLAN:+HECATE_CRS_PLAN_DIR=$PLAN} HECATE_VFHE_PROOF_DIR=$PDIR \
  HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS=$CAPS \
  HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
  HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=2 HECATE_SCHED_EVICT_OPS=32 \
  HECATE_SCHED_HOST_GB=450 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
  HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
    bash -c "printf '\n' | python3 tests/$B.py dacapo 30 LATTIGO CPU" > "$OUT/single.log" 2>&1
  local wall=$(( $(date +%s) - t0 ))
  local lat=$(grep -oE "latency \(s\): [0-9.]+" "$OUT/single.log" | grep -oE "[0-9.]+")
  local pass=$(grep -cE "verify=PASS|proof=OK" "$OUT/single.log")
  local fail=$(grep -cE "verify=FAIL|proof=FAIL|not satisfied|missing CRS|PROOFS LOST|INCOMPLETE" "$OUT/single.log")
  local ver=$(grep -oE "prove/verify split: prove=[0-9]+ms verify=[0-9]+ms" "$OUT/single.log" \
        | grep -oE "verify=[0-9]+" | grep -oE "[0-9]+" | paste -sd+ | bc)
  local rms=$(grep -oE "rms: [0-9.e+-]+" "$OUT/single.log" | cut -d' ' -f2)
  local gates=$(grep -E 'verify=PASS|proof=OK' "$OUT/single.log" | grep -oE "constraints=[0-9]+" | cut -d= -f2 | paste -sd+ | bc)
  echo "RESULT $B proofs=$pass fail=$fail prove_wall=${lat}s wall=${wall}s verify=$(echo "scale=3;${ver:-0}/1000"|bc)s rms=$rms gates=${gates:-0}"
  echo "PAYLOAD $B total=$(du -sb "$PDIR" 2>/dev/null | cut -f1) bytes across $(find "$PDIR" -type f | wc -l) artifacts"
}

one_rep PEEV 32 "" PEEV_K
one_rep PEEV_Improved 1024 "$HOME/.hevm/vfhe-crs-plan" PEEV_K
