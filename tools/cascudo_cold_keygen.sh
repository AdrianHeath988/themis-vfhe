#!/usr/bin/env bash
# COLD keygen for the published Cascudo circuit, timed per phase, using BOTH
# generators -- which is what "maximally accelerated" means here.
#
# The benchmark runners have only ever used the trace-driven path
# (HECATE_CRS_GENONLY=1). That path re-runs the whole program to discover each key,
# and it is the slow one. vfhe_crs_plan_gen exists precisely to avoid that: the
# compiler already published which keys the program needs in <BENCH>.crs_plan.json
# (47 of them for this circuit), so they can be baked directly, on GPU, 8 children
# at a time, with no trace at all. The trace pass then only has to fill in the
# REGION keys, which are program-specific unifications discovered at trace time and
# so cannot appear in the plan.
#
# Both write PLAN-ADDRESSED keys (<dir>/<backend>/<crs_id>.crs), so the proving run
# must set HECATE_CRS_PLAN_DIR too. That is a second win: plan-addressed keys are
# what the standalone verifier can resolve, so this also makes an independent
# client-side verify measurable for Cascudo -- with the fnv-addressed flat cache it
# is not, because the verifier looks keys up by crs_id.
#
# The setup number this produces is the one that belongs in the paper's Setup
# column next to Groth16's 642 s and Rinocchio's 56.9 s.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=13 HECATE_LATTIGO_QCOUNT=6 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
export CASCUDO_LAMBDA=${CASCUDO_LAMBDA:-128}
# /tmp is tmpfs (RAM); keep the relin spills on disk.
export TMPDIR=$HOME/.hevm/tmp; mkdir -p "$TMPDIR"
export HECATE_CRS_PLAN_DIR=$HOME/.hevm/vfhe-crs-plan

OUT=$HECATE/results/cascudo_cold; mkdir -p "$OUT"; cd $HECATE/examples
PLAN=optimized/dacapo/Cascudo.30._hecate_Cascudo.hevm.crs_plan.json

before_n=$(find $HECATE_CRS_PLAN_DIR -name '*.crs' | wc -l)
before_b=$(du -sb $HECATE_CRS_PLAN_DIR 2>/dev/null | cut -f1)
echo "=== cold start: plan store holds $before_n keys (other chains); 0 for this circuit"
echo "=== planned keys for this circuit: $(python3 -c "import json;print(len(json.load(open('$PLAN'))['crs']))")"

echo "=== [1/2] plan-gen (GPU, 8 children) -- the accelerated path"
t0=$(date +%s)
$HECATE/build/bin/vfhe_crs_plan_gen lattigo "$PLAN" > "$OUT/plangen.log" 2>&1
rc1=$?; t_plan=$(( $(date +%s) - t0 ))
mid_n=$(find $HECATE_CRS_PLAN_DIR -name '*.crs' | wc -l)
echo "plan-gen rc=$rc1 wall=${t_plan}s  keys $before_n -> $mid_n (+$((mid_n-before_n)))"

echo "=== [2/2] trace-driven pass for the REGION keys only"
# HECATE_SCHED=0 is REQUIRED: vm.go never consults HECATE_CRS_GENONLY and
# useScheduler() defaults ON, so without it this starts a real prover server and
# streams every key it already has. Measured elsewhere: 645 s to produce ONE key.
t0=$(date +%s)
env HECATE_SCHED=0 HECATE_VFHE_SINK=lattice HECATE_CRS_GENONLY=1 \
HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=8 \
  bash -c 'printf "\n" | python3 tests/Cascudo.py dacapo 30 LATTIGO CPU' > "$OUT/regiongen.log" 2>&1
rc2=$?; t_rgn=$(( $(date +%s) - t0 ))
after_n=$(find $HECATE_CRS_PLAN_DIR -name '*.crs' | wc -l)
after_b=$(du -sb $HECATE_CRS_PLAN_DIR 2>/dev/null | cut -f1)
echo "region  rc=$rc2 wall=${t_rgn}s  keys $mid_n -> $after_n (+$((after_n-mid_n)))"

echo "--- COLD KEYGEN TOTAL ---"
echo "SETUP plan_gen=${t_plan}s region=${t_rgn}s total=$(( t_plan + t_rgn ))s"
echo "KEYS  produced=$((after_n-before_n)) bytes=$(( after_b - before_b )) ($(echo "scale=1;($after_b-$before_b)/1073741824"|bc) GB)"
