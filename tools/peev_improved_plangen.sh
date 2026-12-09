#!/usr/bin/env bash
# PEEV_Improved keygen via the PLAN-DRIVEN generator instead of the scheduler path.
# The scheduler route ran one serial core per server (2 of 128, GPUs idle); this
# driver spawns one child per GPU with OMP_NUM_THREADS=cores/gpus and pins each via
# CUDA_VISIBLE_DEVICES. Keys are addressed by compile-time crs_id under
# $HECATE_CRS_PLAN_DIR/<backend>/, NOT the flat fnv cache -- so the proving run must
# export the same HECATE_CRS_PLAN_DIR to find them.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export HECATE_CRS_PLAN_DIR=$HOME/.hevm/vfhe-crs-plan
export HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1
PLAN=$HECATE/examples/optimized/dacapo/PEEV_Improved.30._hecate_THEMIS_SIMD_DotProduct.hevm.crs_plan.json
t0=$(date +%s)
$HECATE/build/bin/vfhe_crs_plan_gen lattigo "$PLAN"
echo "plan-gen rc=$? wall=$(( $(date +%s) - t0 ))s keys=$(find $HECATE_CRS_PLAN_DIR -name '*.crs' 2>/dev/null | wc -l)"
