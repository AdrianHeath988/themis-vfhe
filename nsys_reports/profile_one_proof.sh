#!/bin/bash
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HECATE_CRS_CACHE=1
export HECATE_CRS_GPU=1
export HECATE_VFHE_SINK=lattice
export CUDA_VISIBLE_DEVICES=0
REP="$HECATE/nsys_reports/permacc_proof"
nsys profile --trace=cuda,nvtx,osrt --sample=cpu \
  --duration=220 --kill=sigterm --force-overwrite=true --output="$REP" \
  "$HECATE/build/bin/vfhe_prove_tool" lattigo \
  /tmp/toyboot_dump/ctos_pa_00035.bin 3670016 1 4 0 PERMACC_LIMB_17_Q8_60
echo "[NSYS REPORT] $REP.nsys-rep rc=$?"
