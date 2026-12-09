#!/usr/bin/env bash
# Every run behind the comparison with Cascudo et al., and the "comparable part" derived
# from them: time inside the SNARK prover calls on one GPU, without key pinning and
# without CPU-to-GPU copies.
#
#   bash reproductions/cascudo_table.sh              # about 1.5 h, 200 GB free
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/cascudo_table.sh
#
# Four runs of cascudo.sh under $OUT, in the directories cascudo_comparable.py reads:
#   final_cascudo            8 GPUs: setup, key generation, prove, verify
#   final_cascudo_1gpu       1 GPU, prove and verify on the keys of the run above
#   final_cascudo_prof       8 GPUs again with the engine's CUDA profiling on
#   final_cascudo_prof_1gpu  1 GPU, profiled, on the keys of the profiled run
# The copy time is measured only by the profiled runs; the other figures of the table come
# from the unprofiled ones. The key store ~/.hevm/vfhe-crs-plan-cascudo is deleted and
# rebuilt twice. Assumes the build environment of README.md is live.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/cascudo_table_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"; cd "$HECATE" || exit 1
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$OUT/driver.log"; }
one() {  # one <dir> <env assignments...>
  local d=$1; shift
  say "$d: start"
  env "$@" OUT="$OUT/$d" bash reproductions/cascudo.sh > "$OUT/$d.term" 2>&1
  local rc=$?; say "$d: exit $rc"; return $rc
}

if [ "${SUMMARY_ONLY:-0}" != 1 ]; then
  one final_cascudo WIPE=1 \
    && one final_cascudo_1gpu GPUS=1 SETUP_FROM="$OUT/final_cascudo" \
    && one final_cascudo_prof HECATE_CUDA_PROF=1 WIPE=1 \
    && one final_cascudo_prof_1gpu HECATE_CUDA_PROF=1 GPUS=1 SETUP_FROM="$OUT/final_cascudo_prof" \
    || say "a run failed; the summary below covers the runs that finished"
fi

{
for d in final_cascudo final_cascudo_1gpu; do
  [ -s "$OUT/$d/summary.txt" ] && cat "$OUT/$d/summary.txt"
done
echo
echo "comparable part (prover calls - key pinning - CUDA copies):"
python3 reproductions/cascudo_comparable.py "$OUT"
} 2>&1 | tee "$OUT/summary.txt"
