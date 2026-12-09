#!/usr/bin/env bash
# Run every reproduction in this folder, one after another, clearing the CRS key
# stores before each, and collect their summaries into one file.
#
#   bash reproductions/run-all.sh
#   OUT=<dir> bash reproductions/run-all.sh       # default results/run_all_<ts>
#   DRY_RUN=1 bash reproductions/run-all.sh       # print each command; run and delete nothing
#
# Each run gets its own directory under $OUT; a failing run is recorded and the next
# one still starts. At the end, $OUT/all_reproduction_results.txt holds a status
# table (exit code, wall time per run) followed by every run's own summary.txt, and
# is printed to the terminal. Long: the bootstrap alone is ~22 h, and every LeNet-5
# entry re-bakes its ~7 TB key store because the stores are cleared between runs.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/run_all_$(date +%Y%m%d_%H%M%S)}"
RESULTS="$OUT/all_reproduction_results.txt"
mkdir -p "$OUT"
cd "$HECATE" || exit 1

# name | extra environment | script. Hard-coded on purpose: one line per run.
RUNS=(
  "atapoor|                                   |atapoor.sh"
  "lr_inference|                              |LRInference.sh"
  "lr_training|                               |LRTraining.sh"
  "sobel|                                     |SobelFilter.sh"
  "harris|                                    |HarrisCorner.sh"
  "lenet5|                                    |LeNet5.sh"
  "bootstrap|                                 |bootstrap.sh"
  "gpu_ablation|                              |gpu_ablation.sh"
  "compiler_ablation_lenet5|WORKLOAD=lenet5   |compiler_ablation.sh"
  "compiler_ablation_harris|WORKLOAD=harris   |compiler_ablation.sh"
  "runtime_ablation_lenet5|WORKLOAD=lenet5    |runtime_ablation.sh"
  "runtime_ablation_atapoor|WORKLOAD=atapoor  |runtime_ablation.sh"
)

# Every key store a reproduction writes. Literal paths, so nothing else can match.
clear_crs() {
  local d
  for d in "${HOME:?}/.hevm/vfhe-crs-plan-atapoor" "${HOME:?}/.hevm/vfhe-crs-plan-lrinference" \
           "${HOME:?}/.hevm/vfhe-crs-plan-lrtraining" "${HOME:?}/.hevm/vfhe-crs-plan-sobel" \
           "${HOME:?}/.hevm/vfhe-crs-plan-harris" "${HOME:?}/.hevm/vfhe-crs-plan-lenet5" \
           "${HECATE:?}/build/verify_gate_13q3d32"; do
    [ -e "$d" ] && rm -rf "$d"
  done
}
trim() { echo "$1" | xargs; }

status=()
T0=$(date +%s)
for entry in "${RUNS[@]}"; do
  IFS='|' read -r name extra script <<< "$entry"
  name=$(trim "$name"); extra=$(trim "$extra"); script=$(trim "$script")
  printf '\n[%s] ===== %s (%s%s) =====\n' "$(date '+%F %T')" "$name" "$script" "${extra:+, $extra}"
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "  would clear the CRS key stores, then run: env WIPE=1 $extra OUT=$OUT/$name bash reproductions/$script"
    continue
  fi
  printf '[%s] clearing CRS key stores (%s GB free before)\n' "$(date '+%F %T')" \
    "$(df -B1G --output=avail "$HOME" | tail -1 | tr -d ' ')"
  clear_crs
  t=$(date +%s)
  # WIPE=1 is redundant after clear_crs but keeps a script from refusing to start.
  env WIPE=1 $extra OUT="$OUT/$name" bash "reproductions/$script"
  rc=$?
  status+=("$name|$rc|$(( $(date +%s) - t ))")
  printf '[%s] %s finished: exit %d\n' "$(date '+%F %T')" "$name" "$rc"
done
[ "${DRY_RUN:-0}" = 1 ] && exit 0
clear_crs

{
  echo "All reproductions -- $(date '+%F %T')"
  echo "commit $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' (+ uncommitted changes)'); total $(( ($(date +%s) - T0) / 3600 )) h $(( ($(date +%s) - T0) % 3600 / 60 )) min"
  echo
  printf "  %-28s %-10s %s\n" run result "wall time"
  for s in "${status[@]}"; do
    IFS='|' read -r name rc secs <<< "$s"
    printf "  %-28s %-10s %dh %02dm\n" "$name" "$([ "$rc" = 0 ] && echo ok || echo "FAIL ($rc)")" \
      $(( secs / 3600 )) $(( secs % 3600 / 60 ))
  done
  for s in "${status[@]}"; do
    name=${s%%|*}
    echo
    echo "################ $name ################"
    cat "$OUT/$name/summary.txt" 2>/dev/null || echo "(no summary.txt -- see $OUT/$name/run.log)"
  done
} > "$RESULTS"

echo; cat "$RESULTS"; echo; echo "written to $RESULTS"
for s in "${status[@]}"; do IFS='|' read -r _ rc _ <<< "$s"; [ "$rc" = 0 ] || exit 1; done
exit 0
