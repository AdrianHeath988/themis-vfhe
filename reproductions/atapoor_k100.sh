#!/usr/bin/env bash
# The 2-layer NN at k0 = 100 (the second row of the comparison with Atapoor et al.).
#
#   bash reproductions/atapoor_k100.sh
#   WIPE=1 bash reproductions/atapoor_k100.sh      # delete its key store first
#
# This is atapoor.sh with k0 changed from 5 to 100 in the three places that carry it
# (the trace argument, ATAPOOR_K0 and the summary heading). The derived script is
# written to $OUT/atapoor_k100.sh and run from there, with its own key store, so the
# k0 = 5 keys are left alone. Options and exit status are those of atapoor.sh.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/repro_atapoor_k100_$(date +%Y%m%d_%H%M%S)}"; export OUT
export PLAN="${PLAN:-$HOME/.hevm/vfhe-crs-plan-atapoor-k100}"
mkdir -p "$OUT"

sed -e 's/ATAPOOR_K0=5/ATAPOOR_K0=100/' -e 's#benchmarks/Atapoor.py 5#benchmarks/Atapoor.py 100#' \
    -e 's/k0=5/k0=100/g' "$HECATE/reproductions/atapoor.sh" > "$OUT/atapoor_k100.sh"
grep -q 'ATAPOOR_K0=100' "$OUT/atapoor_k100.sh" && grep -q 'Atapoor.py 100' "$OUT/atapoor_k100.sh" \
  || { echo "could not derive the k0=100 script from reproductions/atapoor.sh"; exit 1; }
exec bash "$OUT/atapoor_k100.sh"
