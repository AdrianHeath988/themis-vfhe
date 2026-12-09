#!/usr/bin/env bash
# I/O breakdown table: the six leveled workloads once more with the engine's CUDA
# profiling on (HECATE_CUDA_PROF=1) and nvidia-smi sampling beside them, then the
# per-workload shares from the logs.
#
#   bash reproductions/io_profile.sh                        # about 10 h, 10 TB free
#   ONLY="atapoor sobel" bash reproductions/io_profile.sh   # a subset
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/io_profile.sh
#
# Each workload is its own one-line script, run with a key store of its own
# (~/.hevm/vfhe-crs-plan-ioprof-<name>) that is deleted when the workload has
# finished, so the stores of earlier runs are left alone and the disk never holds
# more than one. KEEP=1 keeps them. A workload that fails is reported and the next
# one still runs. Profiled timings are not the ones of the end-to-end table.
# Assumes the build environment of README.md is live.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/io_profile_$(date +%Y%m%d_%H%M%S)}"
ONLY="${ONLY:-atapoor lr_inference lr_training sobel harris lenet5}"
mkdir -p "$OUT"; cd "$HECATE" || exit 1
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$OUT/driver.log"; }

# directory under $OUT (the names reproductions/io_summary.py reads) | script
ROWS=(
  "atapoor|atapoor.sh"
  "lr_inference|LRInference.sh"
  "lr_training|LRTraining.sh"
  "sobel|SobelFilter.sh"
  "harris|HarrisCorner.sh"
  "lenet5|LeNet5.sh"
)

if [ "${SUMMARY_ONLY:-0}" != 1 ]; then
  command -v nvidia-smi >/dev/null || { say "nvidia-smi not found"; exit 1; }
  nvidia-smi dmon -s ut -d 2 -o DT >> "$OUT/dmon.log" 2>&1 & DMON=$!
  trap 'kill "$DMON" 2>/dev/null' EXIT
  trap 'exit 130' INT TERM HUP
  for row in "${ROWS[@]}"; do
    IFS='|' read -r name script <<< "$row"
    case " $ONLY " in *" $name "*) ;; *) continue ;; esac
    plan="$HOME/.hevm/vfhe-crs-plan-ioprof-$name"
    say "$name: start ($script, keys in $plan)"
    env HECATE_CUDA_PROF=1 WIPE=1 PLAN="$plan" OUT="$OUT/$name" bash "reproductions/$script" > "$OUT/$name.term" 2>&1
    say "$name: exit $?"
    [ "${KEEP:-0}" = 1 ] || rm -rf "$plan"
  done
  kill "$DMON" 2>/dev/null; trap - EXIT
fi

{
echo "percent of GPU time (prove wall-clock x 8): H = quotient polynomial (H/NTT),"
echo "resp = query answers, board = witness, load = key read + pin (GB/s is its rate),"
echo "memcpy_s (..%) = CUDA copies over PCIe; mem% = mean memory-controller utilisation"
echo "over the prove step (nvidia-smi dmon)"
python3 reproductions/io_summary.py "$OUT"
} 2>&1 | tee "$OUT/summary.txt"
