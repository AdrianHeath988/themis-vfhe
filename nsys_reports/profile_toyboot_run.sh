#!/bin/bash
# ToyBoot (1 bootstrap) at N=2^15 through the resident-key scheduler, profiled by
# Nsight Systems. --trace-fork-before-exec captures the posix_spawn'd prover servers
# (where the GPU proving happens); --duration bounds the collection and finalizes a
# clean report -> $HECATE/nsys_reports/toyboot_<ts>.nsys-rep.
set -o pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$HECATE"
source .venv/bin/activate 2>/dev/null
source config.sh >/dev/null 2>&1
export HECATE_LATTIGO_LOGN=15
export HECATE_LATTIGO_QCOUNT=6
export HECATE_LATTIGO_QBITS=28
export HECATE_LATTIGO_Q0BITS=60
export HECATE_LATTIGO_SCALE=25
export HECATE_LATTIGO_PCOUNT=1
export HECATE_VFHE_SINK=lattice
export HECATE_SCHED=1
export HECATE_CRS_CACHE=1
export HECATE_PROVE_GPUS=4
export HECATE_CTOS_DUMP=/tmp/toyboot_dump
export HECATE_CTOS_MAX=${HECATE_CTOS_MAX:-1}
export HECATE_MODUP_MAX=${HECATE_MODUP_MAX:-1}
export HECATE_PERMACCUM_MAX=${HECATE_PERMACCUM_MAX:-1}
DUR=${DUR:-450}
mkdir -p /tmp/toyboot_dump "$HECATE/nsys_reports"
cd "$HECATE/examples"
CMD=(python3 tests/ToyBoot.py dacapo 40 LATTIGO CPU)
REP="$HECATE/nsys_reports/toyboot_$(date +%s)"
printf '\n' | nsys profile --trace=cuda,nvtx,osrt \
   --trace-fork-before-exec=true \
   --sample=process-tree --cpuctxsw=process-tree \
   --duration=$DUR --kill=sigterm \
   --force-overwrite=true --output="$REP" "${CMD[@]}"
echo "[NSYS REPORT] $REP.nsys-rep"
echo "[PY EXIT=$?]"
