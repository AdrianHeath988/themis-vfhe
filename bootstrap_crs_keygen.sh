#!/usr/bin/env bash
# bootstrap_crs_keygen.sh — one command to pre-generate ALL bootstrap CRS keys,
# with the CRS generation load-balanced (round-robin / work-stealing) across every
# available GPU.
#
# Two phases:
#   1. CAPTURE  — run the real LogN=15 bootstrap once with HECATE_CTOS_DUMP set, so
#      every bootstrap-internal proof shape (mod-up / CoeffsToSlots / perm-accum /
#      multi-P key-switch / mod-down / rescale / EvalMod) dumps a self-describing
#      trace buffer and appends a line to <dir>/ctos_proofs.manifest. This is ONE
#      Lattigo CPU bootstrap execution — it is inherently sequential (a single
#      bootstrap run), so it does not use the GPUs.
#   2. KEYGEN   — hand the manifest to vfhe_crs_gen, which already spreads the CRS
#      generations across all GPUs: one worker thread per GPU, work-stealing from a
#      shared queue (a finished GPU immediately grabs the next shape), each child
#      pinned via CUDA_VISIBLE_DEVICES. No prove/verify (gen-only) — it only bakes
#      + persists each (CRS, vk) to the disk cache.
#
# usage:  ./bootstrap_crs_keygen.sh [<dump_dir>]
# env:    HECATE_PROVE_GPUS   GPU count override (else auto: nvidia-smi -L)
#         HECATE_CRS_GPU      1 = GPU-accelerated keygen (default 1)
#         BOOTSTRAP_TEST      capture test (default TestRealBootstrap28bitResidual)
#         SKIP_CAPTURE=1      reuse an existing manifest in <dump_dir> (keygen only)
set -euo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
DUMP="${1:-$HECATE/build/ctos_dump}"
TEST="${BOOTSTRAP_TEST:-TestRealBootstrap28bitResidual}"
CRS_GEN="$HECATE/build/bin/vfhe_crs_gen"

[ -x "$CRS_GEN" ] || { echo "error: $CRS_GEN not built (ninja vfhe_crs_gen)"; exit 2; }
mkdir -p "$DUMP"

if [ "${SKIP_CAPTURE:-0}" != "1" ]; then
  echo "[1/2] capturing bootstrap trace -> $DUMP  (single CPU bootstrap run)"
  ( cd "$HECATE/lib/Runtime/lattigo" \
    && HECATE="$HECATE" HECATE_CTOS_DUMP="$DUMP" \
       go test -run "^${TEST}\$" -timeout 0 -count=1 -v )
else
  echo "[1/2] SKIP_CAPTURE=1 — reusing manifest in $DUMP"
fi

[ -f "$DUMP/ctos_proofs.manifest" ] || {
  echo "error: no $DUMP/ctos_proofs.manifest (capture produced no proof shapes)"; exit 2; }
echo "  manifest: $(wc -l < "$DUMP/ctos_proofs.manifest") proof shapes"

echo "[2/2] generating CRS keys across all GPUs (vfhe_crs_gen, work-stealing)"
HECATE="$HECATE" \
HECATE_CRS_GPU="${HECATE_CRS_GPU:-1}" \
HECATE_CRS_CACHE=1 \
  "$CRS_GEN" "$DUMP"

echo "done: bootstrap CRS keys baked to the disk cache (~/.hevm/vfhe-crs)."
