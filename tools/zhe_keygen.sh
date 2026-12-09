#!/usr/bin/env bash
# zhe_keygen.sh -- CRS keygen for the ZHE logistic-regression training step
# ("LR Training") at N=2^14 / 8 limbs, bootstrap-free.
#
# The circuit is the depth-folded ZHE (benchmarks/ZHE.py): A3^(1/3) rides the MASK
# multiply and (1-ETA) is distributed over the gradient update, which takes the
# critical path from 8 multiplies to 6 and lets dacapo compile it at 8 limbs with no
# bootstrap. Verified: 0 ckks.bootstrapc, 375 marks, caps=[8], 172 planned keys,
# rms 2.68e-03 (the unfolded circuit measures 6.1e-03 at 10 limbs).
#
# Two phases, per reproduction.md "Keygen, accelerated":
#   1. plan-gen  -- GPU, 8 children, bakes the keys the compiler PLANNED. No trace.
#   2. region    -- trace-driven pass; the ONLY thing that discovers REGION keys
#                   (program-specific unifications, absent from the plan).
#                   HECATE_SCHED=0 is REQUIRED: vm.go never consults CRS_GENONLY and
#                   would otherwise start a real prover server and stream keys it
#                   already has.
# Keys land in ONE PLAN STORE for this benchmark; a crs_id names a board SHAPE, so
# sharing a store across benchmarks produces proofs whose evk nets disagree.
set -uo pipefail

export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate

export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export TMPDIR=$HOME/.hevm/tmp; mkdir -p "$TMPDIR"

STEM=ZHE; FUNC=ZHE; WATERLINE=30
STORE=$HOME/.hevm/vfhe-crs-plan-zhe
export HECATE_CRS_PLAN_DIR=$STORE
HEVM=optimized/dacapo/$STEM.$WATERLINE._hecate_$FUNC.hevm
OUT=$HECATE/results/zhe; mkdir -p "$OUT"
LOG=$OUT/keygen.log
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

cd $HECATE/examples
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/$STEM.$WATERLINE.maintenance_plan.json'))['caps'])))")
NKEYS=$(python3 -c "import json;print(len(json.load(open('$HEVM.crs_plan.json'))['crs']))")
BOOT=$(grep -c 'ckks.bootstrapc' optimized/dacapo/$STEM.$WATERLINE.mlir)
say "ZHE keygen start  caps=[$CAPS] planned_keys=$NKEYS bootstraps=$BOOT store=$STORE"
[ "$BOOT" = "0" ] || { say "ABORT: compiled IR contains a bootstrap"; exit 1; }

# ---- 1. plan-gen -------------------------------------------------------------
t0=$(date +%s)
env HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 \
  $HECATE/build/bin/vfhe_crs_plan_gen lattigo "$HEVM.crs_plan.json" > "$OUT/plangen.log" 2>&1
rc=$?; t_plan=$(( $(date +%s) - t0 ))
say "plan-gen rc=$rc wall=${t_plan}s keys=$(find $STORE -name '*.crs' 2>/dev/null | wc -l) free=$(df -B1G --output=avail / | tail -1 | tr -d ' ')GB"

# ---- 2. region trace pass ----------------------------------------------------
t1=$(date +%s)
env HECATE_SCHED=0 HECATE_VFHE_SINK=lattice HECATE_CRS_GENONLY=1 \
    HECATE_VFHE_MAINT_CAPS=$CAPS HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 \
    HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \
  bash -c "printf '\n' | python3 tests/$STEM.py dacapo $WATERLINE LATTIGO CPU" > "$OUT/region.log" 2>&1
rc=$?; t_region=$(( $(date +%s) - t1 ))

KEYS=$(find $STORE -name '*.crs' | wc -l)
BYTES=$(find $STORE -name '*.crs' -printf '%s\n' | paste -sd+ | bc)
say "region rc=$rc wall=${t_region}s"
say "SETUP wall=$(( t_plan + t_region ))s (plan ${t_plan}s + region ${t_region}s) keys=$KEYS bytes=$BYTES ($(echo "scale=2;$BYTES/1099511627776"|bc) TB)"
echo "SETUP,ZHE,$(( t_plan + t_region )),$t_plan,$t_region,$KEYS,$BYTES" >> "$OUT/summary.csv"
say "done"
