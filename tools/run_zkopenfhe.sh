#!/usr/bin/env bash
# Standard logistic regression inference (vFHE WAHC 24, section 6.1): N=8192,
# Trace -> compile -> CRS keygen -> 3 proof reps, same winning runtime config as the
# Atapoor comparison so the two rows are measured identically.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
LAMBDA=0

# /tmp is tmpfs (RAM); vm.go spills relin traces there and only cleans them up on a
# clean exit, so a killed run leaks into RAM. Keep spills on disk.
export TMPDIR=$HOME/.hevm/tmp
mkdir -p "$TMPDIR"
# DEDICATED store. A crs_id names op kind + prime slot + gadget version -- NOT the
# board's constraint system -- so two benchmarks on one chain collide on names like
# modswitch__Q18_28__g1 while having different boards. Sharing was tried and failed
# twice, caught by two independent mechanisms: the recorded fnv_cs refused the key
# (FATAL fnv mismatch, prover died) and the chain verifier flagged the relin evk
# globals disagreeing across proofs (UNSOUND). Per-proof verification passed both
# times. One store per benchmark, generated against the context in ~/.hevm/LATTIGO.
export HECATE_CRS_PLAN_DIR=$HOME/.hevm/vfhe-crs-plan-zkopenfhe
OUT=$HECATE/results/zkopenfhe; mkdir -p "$OUT"; cd $HECATE/examples

echo "=== [1/4] trace (512 features, degree-8 sigmoid)"
python3 benchmarks/zkOpenFHE.py > "$OUT/trace.log" 2>&1
echo "trace rc=$? args=$(head -3 traced/zkOpenFHE.mlir | grep -oE '%arg[0-9]+' | tail -1)"

echo "=== [2/4] compile (dacapo, waterline 30)"
$HECATE/build/bin/hecate-opt --dacapo --enable-vfhe --vfhe-regions \
  --ckks-config=$HECATE/profiled_LATTIGO_CPU.json --waterline=30 \
  traced/zkOpenFHE.mlir -o optimized/dacapo/zkOpenFHE.30.mlir > "$OUT/compile.log" 2>&1
echo "compile rc=$?"
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/zkOpenFHE.30.maintenance_plan.json'))['caps'])))")
echo "caps=[$CAPS]  (max level used => limb count)"

echo "=== [3/4] CRS keygen"
t0=$(date +%s)
# Accelerated path first: the compiler already published which keys the program
# needs, so bake those on GPU, 8 children at a time, with no trace at all. The
# trace pass then only fills in the REGION keys, which are discovered at trace
# time and so cannot appear in the plan. HECATE_SCHED=0 on the trace pass because
# vm.go never consults HECATE_CRS_GENONLY -- without it, keygen starts a real
# prover server and streams keys it already has.
# HECATE_CRS_GPU / HECATE_QAP_GEN_GPU MUST be set for plan-gen, not just the trace pass.
# Without them it silently falls back to CPU: measured at 2^14, ONE rotate key was still
# unfinished after 63 min at 99.9% CPU with the GPUs idle at 0 MiB. At 2^13 the omission
# is survivable (Cascudo: 18 keys in 81 s) -- it only bites once keys are 29.6 GB.
env HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 \
  $HECATE/build/bin/vfhe_crs_plan_gen lattigo \
  optimized/dacapo/zkOpenFHE.30._hecate_StandardLogRegInference.hevm.crs_plan.json \
  > "$OUT/plangen.log" 2>&1
echo "  plan-gen rc=$? keys=$(find $HECATE_CRS_PLAN_DIR -name '*.crs' | wc -l)"
# PROVE_GPUS=2, not 8. This is the TRACE pass and at 2^14 each child holds ~76 GB;
# eight of them reached 917 GB, exhausted swap, and OOM-killed 6 keys mid-generation.
# The 8 came from the 2^13 template, where the boards are far smaller.
env HECATE_SCHED=0 HECATE_VFHE_SINK=lattice HECATE_CRS_GENONLY=1 HECATE_VFHE_MAINT_CAPS=$CAPS \
HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GEN_GPU=1 HECATE_PROVE_GPUS=2 \
  bash -c 'printf "\n" | python3 tests/zkOpenFHE.py dacapo 30 LATTIGO CPU' > "$OUT/keygen.log" 2>&1
echo "keygen rc=$? wall=$(( $(date +%s) - t0 ))s keys=$(find $HECATE_CRS_PLAN_DIR -name '*.crs' | wc -l)"

echo "=== [4/4] proof runs, 3 reps"
for rep in 1 2 3; do
  f="$OUT/r${rep}.log"
  t0=$(date +%s)
  # Artifacts on the last rep only: writing them adds I/O, so reps 1-2 stay clean
  # for the timing median and rep 3 exists to be measured/verified.
  PDIR=""; [ "$rep" = "3" ] && { PDIR=$HECATE/results/zkopenfhe/artifacts; rm -rf "$PDIR"; mkdir -p "$PDIR"; }
  # env, not a bare assignment prefix: bash decides assignment-ness BEFORE
  # expansion, so a conditional ${PDIR:+NAME=val} would end the prefix and be run
  # as the command. OMP pool bounded because the inline verify parallelises over
  # query_num (9-11) and 8 provers x a per-core pool would just spin.
  env OMP_NUM_THREADS=11 OMP_WAIT_POLICY=passive \
  ${PDIR:+HECATE_VFHE_PROOF_DIR=$PDIR} \
  HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS=$CAPS \
  HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
  HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=2 HECATE_SCHED_EVICT_OPS=32 \
  HECATE_SCHED_HOST_GB=450 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=8 \
  HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
    bash -c 'printf "\n" | python3 tests/zkOpenFHE.py dacapo 30 LATTIGO CPU' > "$f" 2>&1
  wall=$(( $(date +%s) - t0 ))
  lat=$(grep -oE "latency \(s\): [0-9.]+" "$f" | grep -oE "[0-9.]+")
  pass=$(grep -cE "verify=PASS|proof=OK" "$f")
  fail=$(grep -cE "verify=FAIL|proof=FAIL|not satisfied|missing CRS|PROOFS LOST|INCOMPLETE" "$f")
  ver=$(grep -oE "prove/verify split: prove=[0-9]+ms verify=[0-9]+ms" "$f" \
        | grep -oE "verify=[0-9]+" | grep -oE "[0-9]+" | paste -sd+ | bc)
  rms=$(grep -oE "rms: [0-9.e+-]+" "$f" | cut -d' ' -f2)
  gates=$(grep -E 'verify=PASS|proof=OK' "$f" | grep -oE "constraints=[0-9]+" | cut -d= -f2 | paste -sd+ | bc)
  untagged=$(grep -E 'verify=PASS|proof=OK' "$f" | grep -vc 'constraints=')
  echo "REP$rep prove_wall=${lat}s wall=${wall}s proofs=$pass fail=$fail untagged=$untagged gates=${gates:-0} verify_cum=$(echo "scale=3;${ver:-0}/1000"|bc)s rms=$rms"
done

echo "--- median over 3 reps ---"
grep -hoE "latency \(s\): [0-9.]+" "$OUT"/r{1,2,3}.log | grep -oE "[0-9.]+" \
  | sort -n | awk '{a[NR]=$1} END{printf "prove_wall median=%.2fs (min=%.2f max=%.2f)\n", a[2], a[1], a[NR]}'
grep -hoE "prove/verify split: prove=[0-9]+ms verify=[0-9]+ms" "$OUT"/r{1,2,3}.log \
  | grep -oE "verify=[0-9]+" | grep -oE "[0-9]+" | awk '{s+=$1} END{printf "verify total across 3 reps=%.3fs\n", s/1000}'
