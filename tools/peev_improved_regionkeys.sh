#!/usr/bin/env bash
# Region CRS are NOT in the compiler-emitted crs_plan.json (0 of 123 entries) --
# they are program-specific unifications discovered at trace time, so plan-gen
# cannot pre-generate them. This fills them in via the trace-driven keygen, with
# HECATE_CRS_PLAN_DIR set so they land in the SAME plan-addressed store as the 123
# keys plan-gen already produced (which this run will skip as present).
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export HECATE_CRS_PLAN_DIR=$HOME/.hevm/vfhe-crs-plan
# /tmp on this host is tmpfs -- a RAM disk. vm.go spills every relin trace there via
# os.CreateTemp(""), ~200 MB each, and only removes them in waitProofs() at the end of a
# CLEAN run. Any run that is killed mid-flight leaks its whole spill set into RAM, where
# it stays until deleted: 1089 files / 127 GB had accumulated from Aug 13-17, which is
# what was quietly eating the headroom these keygen runs kept running out of.
export TMPDIR=$HOME/.hevm/tmp
mkdir -p "$TMPDIR"
export PEEV_K=1024
OUT=$HECATE/results/peev/PEEV_Improved; cd $HECATE/examples
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/PEEV_Improved.30.maintenance_plan.json'))['caps'])))")
before=$(find $HECATE_CRS_PLAN_DIR -name '*.crs' | wc -l)
t0=$(date +%s)
# HECATE_SCHED=0 is REQUIRED here, not a tuning knob. useScheduler() defaults ON and
# vm.go never consults HECATE_CRS_GENONLY, so a keygen-only run otherwise starts a real
# prover server and schedules all 123 crs_ids: it streams the 29.6 GB rotate keys it
# ALREADY HAS into memory and evicts them, which is what drove RSS to 200 GB with no GPU
# load and no key being produced. Measured: 645 s of that run yielded ONE region key.
# Region jobs never used the scheduler anyway (see vm.go dispatchProof -- they stay on
# the pool until the scheduler learns the region protocol), so this costs us nothing.
HECATE_SCHED=0 \
HECATE_VFHE_SINK=lattice HECATE_CRS_GENONLY=1 HECATE_VFHE_MAINT_CAPS=$CAPS \
HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=${REGION_GPUS:-2} \
  bash -c "printf '\n' | python3 tests/PEEV_Improved.py dacapo 30 LATTIGO CPU" > "$OUT/regionkeys.log" 2>&1
echo "region keygen rc=$? wall=$(( $(date +%s) - t0 ))s  keys ${before} -> $(find $HECATE_CRS_PLAN_DIR -name '*.crs' | wc -l)"
