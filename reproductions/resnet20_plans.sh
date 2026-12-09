#!/usr/bin/env bash
# ResNet-20 projection: compile the four ResNet-20 proof plans at N=2^16 and print the
# projection table from them (reproductions/resnet20_projection.py). Nothing is proved
# and no GPU is used; the table scales measured LeNet-5 and bootstrap costs by the
# counts in these plans.
#
#   bash reproductions/resnet20_plans.sh              # under an hour; CPU only
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/resnet20_plans.sh   # re-print the table
#
# Configurations (one sub-directory of $OUT each):
#   silu_60bit    SiLU activation, 60-bit limbs, 12 levels
#   silu_33bit    SiLU activation, 33-bit limbs, 22 levels
#   sq_33bit      x^2 activation,  33-bit limbs, 22 levels, K chosen by the cost model
#   sq_33bit_k4   the same with K pinned to 4 (--vfhe-maint-force-k=4)
# The program is examples/benchmarks/ResNet.py traced at 2^15 slots with binary
# rotations; the x^2 variant replaces its activation. The two compiler profiles in
# reproductions/resnet20/ are the Lattigo profile at N=2^16: cfg_n16.json with 60-bit
# rescaling and 12 levels, cfg_r33x.json with 33-bit rescaling, 22 levels and
# bootstrapping priced out so that the level budget alone decides where it goes.
#
# Assumes the build environment of README.md is live. The compiler binary is used as
# built; this script changes no chain and rebuilds nothing.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HECATE="${HECATE:-$(cd "$HERE/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/resnet20_plans_$(date +%Y%m%d_%H%M%S)}"
LOG="$OUT/run.log"; W="$OUT/work"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ "${SUMMARY_ONLY:-0}" != 1 ]; then
[ -x "$HECATE/build/bin/hecate-opt" ] || die "no $HECATE/build/bin/hecate-opt"

# ---- 1. trace both variants at 2^15 slots (in parallel) -----------------------
trace() {  # trace <variant>
  local v=$1
  mkdir -p "$W/$v/traced" "$W/$v/optimized"
  cp -r "$HECATE/examples/benchmarks" "$HECATE/examples/data" "$W/$v/"
  sed -i 's/"nt" : 2\*\*14/"nt" : 2**15/' "$W/$v/benchmarks/ResNet.py"
  grep -q '"nt" : 2\*\*15' "$W/$v/benchmarks/ResNet.py" || return 1
  if [ "$v" = sq ]; then
    sed -i 's/return HE_SiLU(x)/return x * x/' "$W/$v/benchmarks/ResNet.py"
    grep -q 'return x \* x' "$W/$v/benchmarks/ResNet.py" || return 1
  fi
  ( cd "$W/$v" && HECATE_ROT_BINARY=32768 python3 benchmarks/ResNet.py > trace.log 2>&1 )
}
step "1/3 trace ResNet-20 at 2^15 slots with binary rotations (SiLU and x^2 variants)"
trace silu & trace sq & wait
for v in silu sq; do
  [ -s "$W/$v/traced/ResNet.mlir" ] || die "trace ($v) wrote no traced/ResNet.mlir: see $W/$v/trace.log"
done

# ---- 2. compile the four plans (in parallel) ----------------------------------
PLANS="_hecate_ResNet.hevm.crs_plan.json _hecate_ResNet.hevm.sidecar.json maintenance_plan.json region_plan.json"
compile() {  # compile <config> <variant> <profile> <levels> <waterline> [extra flags]
  local cfg=$1 v=$2 prof=$3 lv=$4 wl=$5 x; shift 5
  mkdir -p "$W/$v/optimized/$cfg" "$OUT/$cfg"
  ( cd "$W/$v" && "$HECATE/build/bin/hecate-opt" --dacapo --enable-vfhe --vfhe-regions "$@" \
      --vfhe-q0-bit-width=60 --vfhe-max-level="$lv" --vfhe-p-bit-width=61 --vfhe-p-slot-index=1 \
      --vfhe-p-count=4 --ckks-config="$HERE/resnet20/$prof" --waterline="$wl" \
      traced/ResNet.mlir -o "optimized/$cfg/ResNet.$wl.mlir" > "compile_$cfg.log" 2>&1 ) || return 1
  for x in $PLANS; do cp "$W/$v/optimized/$cfg/ResNet.$wl.$x" "$OUT/$cfg/" || return 1; done
}
step "2/3 compile silu_60bit, silu_33bit, sq_33bit, sq_33bit_k4"
compile silu_60bit  silu cfg_n16.json  12 60 &
compile silu_33bit  silu cfg_r33x.json 22 33 &
compile sq_33bit    sq   cfg_r33x.json 22 33 &
compile sq_33bit_k4 sq   cfg_r33x.json 22 33 --vfhe-maint-force-k=4 &
wait
for c in silu_60bit:60 silu_33bit:33 sq_33bit:33 sq_33bit_k4:33; do
  for x in $PLANS; do
    [ -s "$OUT/${c%%:*}/ResNet.${c##*:}.$x" ] || die "compile ${c%%:*} wrote no ResNet.${c##*:}.$x: see $W/*/compile_${c%%:*}.log"
  done
done
step "3/3 projection table"
fi

python3 "$HERE/resnet20_projection.py" "$OUT" | tee "$OUT/summary.txt"
