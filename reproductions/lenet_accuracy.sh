#!/usr/bin/env bash
# MNIST accuracy of the LeNet-5 variants (the accuracy table) and the error of the
# evaluated variant on real images (the LeNet-5 row of the precision table).
#
#   bash reproductions/lenet_accuracy.sh
#   TRAIN=0 IMAGES=64 THEMIS_IMAGES=16 SHARDS=8 bash reproductions/lenet_accuracy.sh   # quick pass
#   SUMMARY_ONLY=1 OUT=<dir> bash reproductions/lenet_accuracy.sh
#
# 1. Plaintext accuracy: tools/train_lenet_mnist.py trains the three architectures
#    (LeNet-5 with SiLU, its x^2 variant, and the one-block variant the paper evaluates)
#    on three seeds each and reports test accuracy. TRAIN=0 skips this.
# 2. Encrypted accuracy of the evaluated variant with the weights in examples/data
#    (the seed-1 checkpoint), one arm per column:
#      plain          plain CKKS on the proof-friendly chain, the first IMAGES test images
#      themis         the THEMIS compile on the same chain, which adds witness capture,
#                     the first THEMIS_IMAGES images
#      unconstrained  plain CKKS at 8 x 60-bit primes and scale 2^50, the first IMAGES images
#    Each arm compiles in its own directory under $OUT, runs in SHARDS parallel
#    single-threaded processes, and is scored by reproductions/lenet_score.py.
#
# No proofs are generated and no GPU is needed for step 2. The script switches the
# chain to N=2^14, q_count 8 and rebuilds, as the workload scripts do. MNIST is
# downloaded into $MNIST if it is not there. Defaults (10,000 / 800 images, 32 shards)
# take about 1.5 h on 32 cores, 30 minutes of it the rebuild.
# Assumes the build environment of README.md is live.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE
OUT="${OUT:-$HECATE/results/lenet_accuracy_$(date +%Y%m%d_%H%M%S)}"
IMAGES="${IMAGES:-10000}"; THEMIS_IMAGES="${THEMIS_IMAGES:-800}"; SHARDS="${SHARDS:-32}"
MNIST="${MNIST:-$OUT/train/data}"
LOG="$OUT/run.log"
mkdir -p "$OUT"; [ "${SUMMARY_ONLY:-0}" = 1 ] || : > "$LOG"

step() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
die()  { step "FAILED: $*  (full log: $LOG)"; exit 1; }
run()  { "$@" >> "$LOG" 2>&1; }

cd "$HECATE" || die "no $HECATE"
[ -x venv/bin/ninja ] && NINJA=$HECATE/venv/bin/ninja || NINJA=ninja
export LD_LIBRARY_PATH="$HECATE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-$HOME/.hevm/tmp}"; mkdir -p "$TMPDIR"

# chain_env <arm>: the Lattigo chain and a private FHE context for it.
chain_env() {
  export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_PCOUNT=1 CUDA_VISIBLE_DEVICES=
  if [ "$1" = unconstrained ]; then
    export HECATE_LATTIGO_QBITS=60 HECATE_LATTIGO_Q0BITS=60 HECATE_LATTIGO_SCALE=50 HECATE_HEVM_CTX="$OUT/ctx_unconstrained"
  else
    export HECATE_LATTIGO_QBITS=28 HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_SCALE=30 HECATE_HEVM_CTX="$OUT/ctx_chain"
  fi
}
# arm <name> <waterline> <images> [hecate-opt flags]: compile in $OUT/<name>, run, score.
arm() {
  local name=$1 wl=$2 n=$3; shift 3
  local box="$OUT/$name/examples" sh="$OUT/$name/shards" s lo hi
  step "    [$name] trace + compile (waterline $wl${*:+, $*})"
  mkdir -p "$box/optimized/dacapo" "$box/traced" "$sh"
  cp -r "$HECATE"/examples/{benchmarks,tests,data} "$box/"
  if [ "$name" = unconstrained ]; then
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['rescalingFactor']=60; json.dump(d,open(sys.argv[2],'w'))" \
      "$HECATE/profiled_LATTIGO_CPU.json" "$OUT/$name/profiled_LATTIGO_CPU.json"
  else
    cp "$HECATE/profiled_LATTIGO_CPU.json" "$OUT/$name/"
  fi
  ( chain_env "$name"; cd "$box" || exit 1
    python3 benchmarks/LeNetSq8.py > ../trace.log 2>&1 || exit 1
    "$HECATE/build/bin/hecate-opt" --dacapo "$@" --ckks-config="$OUT/$name/profiled_LATTIGO_CPU.json" \
      --waterline="$wl" traced/LeNetSq8.mlir -o "optimized/dacapo/LeNetSq8.$wl.mlir" > ../compile.log 2>&1 || exit 1
    # A plain context cannot bootstrap: a bootstrap in the compile means the chain is too short.
    ! grep -q bootstrapc "optimized/dacapo/LeNetSq8.$wl.mlir" || exit 1
    # One image first: it creates the FHE context (and fetches MNIST) before the shards start.
    printf '\n' | python3 tests/LeNetSq8_mnist.py dacapo "$wl" LATTIGO CPU 0 1 "$OUT/$name/smoke.json" "$MNIST" \
      > ../smoke.log 2>&1 || exit 1
  ) || die "[$name] trace, compile or first image failed: see $OUT/$name/{trace,compile,smoke}.log"
  step "    [$name] $n images in $SHARDS shards"
  ( chain_env "$name"; cd "$box" || exit 1
    for s in $(seq 0 $(( SHARDS - 1 ))); do
      lo=$(( s * n / SHARDS )); hi=$(( (s + 1) * n / SHARDS ))
      [ "$hi" -gt "$lo" ] || continue
      GOMAXPROCS=1 OMP_NUM_THREADS=1 python3 tests/LeNetSq8_mnist.py dacapo "$wl" LATTIGO CPU "$lo" "$hi" \
        "$sh/s$s.json" "$MNIST" > "$sh/s$s.log" 2>&1 < /dev/null &
    done
    wait )
  python3 reproductions/lenet_score.py "$sh/s*.json" > "$OUT/$name/score.txt" 2>&1 \
    || die "[$name] no records: see $sh/s0.log"
}

if [ "${SUMMARY_ONLY:-0}" != 1 ]; then
for t in python3; do command -v $t >/dev/null || die "$t not on PATH"; done

if [ "${TRAIN:-1}" = 1 ]; then
  step "1/4 plaintext training, three architectures x three seeds"
  python3 tools/train_lenet_mnist.py --out "$OUT/train" > "$OUT/train.log" 2>&1 || die "training: see $OUT/train.log"
else
  step "1/4 plaintext training SKIPPED (TRAIN=0)"
fi

step "2/4 chain -> N=2^14, q_count 8 (8x30, P 31); rebuild"
sed -i -E 's/^(  N_log2:)[[:space:]]*[0-9]+/\1 14/; s/^(  q_count:)[[:space:]]*[0-9]+/\1 8/' tools/prime_catalog.spec.yaml
grep -qE '^  N_log2: 14' tools/prime_catalog.spec.yaml && grep -qE '^  q_count: 8' tools/prime_catalog.spec.yaml \
  || die "could not set N_log2/q_count in tools/prime_catalog.spec.yaml"
run python3 tools/gen_prime_catalog.py --out-profile profiled_LATTIGO_CPU.json || die "gen_prime_catalog (LATTIGO)"
run python3 tools/gen_prime_catalog.py --out-profile profiled_SEAL_CPU.json    || die "gen_prime_catalog (SEAL)"
rm -f build/lib/libLATTIGO_HEVM.so
(cd build && run $NINJA) || die "build"
for b in build/bin/hecate-opt build/lib/libLATTIGO_HEVM.so; do [ -e "$b" ] || die "missing $b after build"; done

step "3/4 encrypted inference on the proof-friendly chain"
arm plain  30 "$IMAGES"
arm themis 30 "$THEMIS_IMAGES" --enable-vfhe --vfhe-regions
step "4/4 encrypted inference on the unconstrained chain"
arm unconstrained 50 "$IMAGES"
fi

# ---- summary -----------------------------------------------------------------
{
echo
echo "==================== LeNet-5 on MNIST ===================="
if [ -s "$OUT/train/summary.json" ]; then
  echo "plaintext test accuracy, mean over seeds (tools/train_lenet_mnist.py):"
  python3 - "$OUT/train/summary.json" <<'PY'
import json, sys, collections
g = collections.defaultdict(list)
for r in json.load(open(sys.argv[1])): g[r["arch"]].append(r)
name = {"lenet5_silu": "LeNet-5, SiLU (2 conv + 3 FC)", "lenet5sq": "LeNet-5, x^2 (2 conv + 1 FC)",
        "lenet5sq8": "evaluated variant, x^2 (1 conv + 1 FC)"}
for a, rs in g.items():
    print("  %-40s %.2f%%   seeds: %s" % (name.get(a, a), 100 * sum(r["test"] for r in rs) / len(rs),
          ", ".join("%d: %.2f%%" % (r["seed"], 100 * r["test"]) for r in rs)))
PY
else
  echo "plaintext test accuracy: not trained in this run (TRAIN=0)"
fi
for a in plain themis unconstrained; do
  echo
  case $a in
    plain)         echo "plain CKKS, proof-friendly chain (8x30, scale 2^30):" ;;
    themis)        echo "THEMIS compile with witness capture, same chain:" ;;
    unconstrained) echo "plain CKKS, unconstrained chain (8x60, scale 2^50):" ;;
  esac
  sed 's/^/  /' "$OUT/$a/score.txt" 2>/dev/null || echo "  (no score: see $OUT/$a)"
done
echo
echo "logs in $OUT"
echo "==========================================================="
} | tee "$OUT/summary.txt"
