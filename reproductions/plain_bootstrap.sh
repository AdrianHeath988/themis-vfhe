#!/usr/bin/env bash
# Time of the plain CKKS bootstrap that the bootstrap experiment proves: the same ToyBoot
# program compiled without --enable-vfhe and run with the same Lattigo parameters
# (N=2^13, 60-bit q0 + 3 x 28-bit, two 61-bit P, CtS/StC depths 3/2). No proofs, no GPU,
# no rebuild: the parameters come from the environment and a profile written to $OUT.
#
#   bash reproductions/plain_bootstrap.sh          # under a minute
#   RUNS=10 bash reproductions/plain_bootstrap.sh
#
# The reported latency is the whole program, one bootstrap and two multiplications; the
# bootstrap dominates. Assumes the build environment of README.md is live.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/plain_bootstrap_$(date +%Y%m%d_%H%M%S)}"
RUNS="${RUNS:-5}"
BOX="$OUT/examples"
mkdir -p "$BOX/optimized/dacapo" "$BOX/traced"
die() { echo "FAILED: $*  (logs in $OUT)"; exit 1; }

export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-$HOME/.hevm/tmp}"; mkdir -p "$TMPDIR"
# The regime of tools/bake_toyboot_13q3d32.sh.
export HECATE_LATTIGO_LOGN=13 HECATE_LATTIGO_QCOUNT=3 HECATE_LATTIGO_QBITS=28 HECATE_LATTIGO_Q0BITS=60 \
       HECATE_LATTIGO_SCALE=26 HECATE_LATTIGO_PCOUNT=2 \
       HECATE_LATTIGO_BTP_C2S_DEPTH=3 HECATE_LATTIGO_BTP_S2C_DEPTH=2 \
       HECATE_LATTIGO_BTP_C2S_LOGSCALE=55 HECATE_LATTIGO_BTP_S2C_LOGSCALE=38
export HECATE_HEVM_CTX="$OUT/ctx" CUDA_VISIBLE_DEVICES=

cp -r "$HECATE"/examples/{benchmarks,tests} "$BOX/"
# The compiler profile of the three-level chain, whatever chain the tree is built for.
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d.update(polynomialDegree=8192, levelUpperBound=2, bootstrapLevelUpperBound=2); json.dump(d,open(sys.argv[2],'w'),indent=1)" \
  "$HECATE/profiled_LATTIGO_CPU.json" "$OUT/profiled_LATTIGO_CPU.json" || die "profile"

cd "$BOX" || exit 1
python3 benchmarks/ToyBoot.py > "$OUT/trace.log" 2>&1 || die "trace"
"$HECATE/build/bin/hecate-opt" --dacapo --ckks-config="$OUT/profiled_LATTIGO_CPU.json" --waterline=30 \
  traced/ToyBoot.mlir -o optimized/dacapo/ToyBoot.30.mlir > "$OUT/compile.log" 2>&1 || die "compile"
n=$(grep -c 'ckks.bootstrapc' optimized/dacapo/ToyBoot.30.mlir)
[ "$n" = 1 ] || die "expected one bootstrap in the compiled program, found $n"

val() { tr '\r' '\n' < "$1" | grep -oE "^$2: [0-9.e+-]+" | tail -1 | awk '{print $NF}'; }
# The first run creates the keys (the runtime asks before it creates a context, hence
# the newline on stdin) and is not timed.
printf '\n' | python3 tests/ToyBoot.py dacapo 30 LATTIGO CPU > "$OUT/run0.log" 2>&1 || die "warm-up run"
for i in $(seq 1 "$RUNS"); do
  python3 tests/ToyBoot.py dacapo 30 LATTIGO CPU > "$OUT/run$i.log" 2>&1 || die "run $i"
done

{
echo "==================== plain CKKS bootstrap (ToyBoot, N=2^13) ===================="
for i in $(seq 1 "$RUNS"); do
  printf "run %-2s latency %s s   rms %s\n" "$i" "$(val "$OUT/run$i.log" 'latency \(s\)')" "$(val "$OUT/run$i.log" rms)"
done
for i in $(seq 1 "$RUNS"); do val "$OUT/run$i.log" 'latency \(s\)'; done \
  | awk '{s+=$1; n++} END{if(n) printf "mean latency over %d runs: %.2f s\n", n, s/n}'
echo "logs in $OUT"
echo "==============================================================================="
} | tee "$OUT/summary.txt"
