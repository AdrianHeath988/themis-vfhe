#!/usr/bin/env bash
# bake_toyboot_13q3d1.sh — bake the bootstrap CRS keys for the 2^13 / 3-limb /
# C2S-S2C-depth-1 regime, the configuration measured to need ~10.5 TiB against
# 6.27 TiB free (bootstrap plan 1507 crs_ids / 10.4 TiB + ToyBoot own keys /
# 0.09 TiB). q_count 2 was measured smaller but segfaults DaCapoPlanner at levelUpperBound=1.
#
# Runs the acceptance gate's setup and keygen stages only:
#   1 context   the client's keys at the new chain + the CLIENT SETUP (publishes
#               evalkeys.bin / btpevk.bin once, writes client.expect, records the
#               bootstrap's input shape for the plan probe)
#   2 pubconst  public constants, derived from the parameters
#   4 crsplan   setup probe + plan merge + every crs_only-capable key [may fail: see below]
#   5 keygen    capture the real bootstrap (the gate's capture, under the setup's
#               context), bake its keys                        [THE LONG ONE]
#
# Stage 4 is EXPECTED TO FAIL here and is run non-fatally on purpose: ToyBoot
# compiles to zero `ckks.bootstrapc` at this chain depth (the traced circuit is
# depth 1 -- `t*2.0` strength-reduces to an add -- against a 2-level budget), so
# the gate has no bootstrap op to rewrite the family's boundary edges onto. That
# blocks end-to-end VERIFICATION, not key baking: stage 5 files every key under
# its compile-time crs_id with its port map because HECATE_CRS_PLAN_DIR is set.
#
# Stages 6-8 (capture / prove / verify) are deliberately NOT run.
set -uo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export HECATE
[ -f "$HOME/toolchain/env.sh" ] && source "$HOME/toolchain/env.sh"   # this host only; elsewhere the README environment is assumed live
export LD_LIBRARY_PATH="$HECATE/build/lib${SYSROOT:+:$SYSROOT/usr/lib/x86_64-linux-gnu}:${LD_LIBRARY_PATH:-}"

# TMPDIR OFF tmpfs: vm.go spills every relin trace at ~200 MB via os.CreateTemp
# and only removes them on a CLEAN exit, so a killed run leaks its whole spill
# set. /tmp here is a RAM disk.
export TMPDIR="$HOME/.hevm/tmp"; mkdir -p "$TMPDIR"

# The chain. Must match tools/prime_catalog.spec.yaml (N_log2 13, q_count 2) --
# the compiler and the runtime disagreeing is the failure that reads as a huge rms.
export HECATE_LATTIGO_LOGN=13
export HECATE_LATTIGO_QCOUNT=3
export HECATE_LATTIGO_QBITS=28
export HECATE_LATTIGO_Q0BITS=60
export HECATE_LATTIGO_SCALE=26
export HECATE_LATTIGO_PCOUNT=2
# DEPTH 3/2, not 1/1. 1/1 fits in 6 TiB but the bootstrap returns NOISE (rms 1.02,
# ~0 bits). 3/2 measures rms 0.0239 (~5 bits) at 10.4 TiB, which the extended LV holds.
export HECATE_LATTIGO_BTP_C2S_DEPTH=3
export HECATE_LATTIGO_BTP_S2C_DEPTH=2
# LOGSCALES ARE OFF BY ONE ON PURPOSE. Lattigo sizes a stage prime one bit ABOVE
# the requested logscale, so the defaults (56/39) ask for 57- and 40-bit primes --
# widths the catalog has no bucket for. It then AUTO-GENERATES them, at 2-adicity
# 18 and 14 against the >=26 the bit-decomposition gadgets' QAP domains need, and
# the plan probe rejects the chain as "not catalog-bound". Worse, the plan-
# inventory walk SKIPS those primes silently, so a size estimate taken without
# this fix is missing two primes' worth of boards.
#   55 -> Q39_56 (2adic 26),  38 -> Q36_39 (2adic 26),  UNBOUND=0
# Verify with: RUN_CHAIN_DUMP=1 go test -run TestChainDump  (zz_chaindump_test.go)
export HECATE_LATTIGO_BTP_C2S_LOGSCALE=55
export HECATE_LATTIGO_BTP_S2C_LOGSCALE=38

# cgo flags for the gate's `go test` capture (stage 5). Mirrors
# lib/Runtime/CMakeLists.txt: CGO_CFLAGS locates ProverPoolC.h / ProofSchedulerC.h,
# CGO_LDFLAGS pulls the static libs. Without these the capture fails to BUILD, which
# reads as a keygen failure seconds into the stage.
export CGO_ENABLED=1
export CGO_CFLAGS="-I$HECATE/include"
export CGO_LDFLAGS="$HECATE/build/lib/libvfhe_prover_pool.a $HECATE/build/lib/libvfhe_proof_scheduler.a -lstdc++ -lpthread"

# Scheduler OFF for keygen: useScheduler() defaults ON and never consults
# HECATE_CRS_GENONLY, so a keygen-only run otherwise starts a real prover server
# and streams keys it already has into RAM.
export HECATE_SCHED=0
export HECATE_PROVE_GPUS="${HECATE_PROVE_GPUS:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"
export HECATE_PER_GPU_SERVERS=1

# ---- acceleration ----------------------------------------------------------
# All of these default ON and fall back to CPU when no device is usable, so they
# are explicit rather than new. SET EXPECTATIONS HONESTLY: CRS encryption on GPU is
# NATIVE-PARAMS ONLY (the !cpT::is_big branch in r1cs_lattice_snark_common.hpp) and
# 13 of this chain's 16 primes are 39/56/60/61-bit big-int slots. The GPUs cover the
# three 28-bit slots; the CPU big-int path is the dominant cost, which is why the
# CPU-width knobs below matter more here than the device count.
export HECATE_CRS_GPU=1
export HECATE_QAP_GEN_GPU=1
export HECATE_QAP_GPU=1
export HECATE_A_CACHE=1
# OpenMP threads PER CHILD. vfhe_crs_plan_gen defaults to cores/gpus (16 on 128
# cores / 8 GPUs), which keeps N children x omp near one-thread-per-core so every
# child's CPU phase runs in parallel and they reach the GPU phase together. Raising
# it per child without lowering concurrency thrashes (load >> cores).
export HECATE_CRS_OMP="${HECATE_CRS_OMP:-16}"
# Concurrent HEAVY (big-field) keygens. Each is tens of GB of HOST ram while
# generating; reproduction.md records an OOM kill at 891 GB anonymous against a
# 710 GB prediction, so 8 on 1003 GB is the conservative side of that.
export HECATE_CRS_MAX_BIG="${HECATE_CRS_MAX_BIG:-8}"
export HECATE_PROVE_RETRY="${HECATE_PROVE_RETRY:-2}"
# HEAVY-JOB CONCURRENCY in stage 5 (vfhe_prove_tool's own cap, NOT max_big above).
# Any trace buffer >= HECATE_CRS_HEAVY_BYTES (default 64MB) is "heavy"; ours is
# 158MB, so nearly every bootstrap keygen is heavy and the DEFAULT CAP OF 2 is what
# sets the makespan -- measured: 3 children on 8 GPUs / 128 cores, 56% CPU idle,
# 0.75 keys/min, ETA 32 h.
#
# The default of 2 is calibrated for N=2^15, where the source comment cites ~35 GB
# per keygen and eight at once OOM'd. At 2^13 the keys are 4x smaller: measured RSS
# 34.8 / 19.1 / 6.7 GB for the three live children, 540 GB free of 1003 GB plus
# 363 GB reclaimable cache. Six concurrent is ~210 GB worst case, which keeps the
# margin the OOM note is asking for. Raise further only against fresh RSS numbers.
export HECATE_CRS_MAX_HEAVY="${HECATE_CRS_MAX_HEAVY:-6}"

WORK="$HECATE/build/verify_gate_13q3d32"
STEM="$HECATE/examples/optimized/dacapo/ToyBoot.30._hecate_ToyBoot.hevm"
LOG="$WORK/bake.log"
mkdir -p "$WORK"

say() { printf '\n\033[1m[bake %s] %s\033[0m\n' "$(date +%H:%M:%S)" "$*"; }

say "config: N=2^$HECATE_LATTIGO_LOGN  Q=q0_60+${HECATE_LATTIGO_QCOUNT}x28  P=${HECATE_LATTIGO_PCOUNT}x61  C2S/S2C=$HECATE_LATTIGO_BTP_C2S_DEPTH/$HECATE_LATTIGO_BTP_S2C_DEPTH  gpus=$HECATE_PROVE_GPUS"
df -h / | tail -1

# ---- compile ToyBoot against the 2-limb mixed chain -------------------------
say "compiling ToyBoot (--vfhe-max-level=3, mixed 60-bit q0 chain)"
( cd "$HECATE/examples" && "$HECATE/build/bin/hecate-opt" \
    --dacapo --enable-vfhe --vfhe-regions \
    --vfhe-q0-bit-width=60 --vfhe-max-level=3 \
    --vfhe-p-bit-width=61 --vfhe-p-slot-index=1 \
    --vfhe-p-count="${HECATE_LATTIGO_PCOUNT:-1}" \
    --ckks-config="$HECATE/profiled_LATTIGO_CPU.json" --waterline=30 \
    traced/ToyBoot.mlir -o optimized/dacapo/ToyBoot.30.mlir ) || exit 1
[ -f "$STEM.crs_plan.json" ] || { echo "bake: no $STEM.crs_plan.json"; exit 1; }
echo "  planned keys: $(grep -c '"crs_id"' "$STEM.crs_plan.json")"

# ---- gate stages ------------------------------------------------------------
say "stages 1-2: context + client setup + public constants"
"$HECATE/bootstrap_verify_gate.sh" -w "$WORK" -p "$STEM" -f 1 -t 2 || exit 1

# WATCHDOG. The first attempt DEADLOCKED here: vfhe_crs_plan_gen hung immediately
# after "sidecar has no `bootstrap` mark to expand", all 71 threads in futex_do_wait,
# 8 idle prover servers, 0 CPU jiffies and 0 GPU utilisation for 38 minutes, with no
# key written. ToyBoot now compiles to a real ckks.bootstrapc so that path should
# differ -- but a silent hang must not be able to eat an evening again. Stage 4 only
# bakes the program's own ~21 keys (the 1495 bootstrap keys are DEFERRED to stage 5),
# so timing it out costs little and those keys can be generated afterwards.
say "stage 4: plan merge + crs_only keys (watchdog ${STAGE4_TIMEOUT:-21600}s, non-fatal)"
timeout --signal=TERM --kill-after=60 "${STAGE4_TIMEOUT:-21600}" \
  "$HECATE/bootstrap_verify_gate.sh" -w "$WORK" -p "$STEM" -f 4 -t 4
s4=$?
case $s4 in
  0)   echo "  stage 4 OK" ;;
  124) echo "  stage 4 TIMED OUT after ${STAGE4_TIMEOUT:-21600}s (deadlock again?) -- continuing to stage 5"
       pkill -f '[v]fhe_crs_plan_gen' 2>/dev/null
       pkill -f '[v]fhe_prove_tool lattigo --server' 2>/dev/null ;;
  *)   echo "  stage 4 FAILED rc=$s4 -- continuing to stage 5" ;;
esac

# ---- capture ---------------------------------------------------------------
# The gate's stage 5 captures (genonly) when $WORK/dump has no manifest, through the
# gate's own capture_bootstrap: the compiled circuit through the HEVM with the sink
# on, under the SETUP's context ($WORK/ctx, via HECATE_HEVM_CTX) so it switches under
# the keys stage 1 published, with no HECATE_PUBCONST_WRITE (stage 3's probe writes
# every public constant, including the multi-P shape headers) and no per-family caps.
# (This script used to carry its own inline capture because the gate's could not
# dump; the gate's is now the fixed one, and a second copy is how they drift.)
# A dump from an EARLIER setup is stale -- its buffers are shaped by the old plan --
# so a fresh stage 1 invalidates it.
if [ -s "$WORK/dump/ctos_proofs.manifest" ] && [ "$WORK/dump/ctos_proofs.manifest" -ot "$WORK/ctx/btpevk.bin" ]; then
  echo "  existing capture predates this setup's context -- discarding it"
  rm -f "$WORK/dump/ctos_proofs.manifest"
fi

say "stage 5: BAKING BOOTSTRAP KEYS -- this is the long one"
"$HECATE/bootstrap_verify_gate.sh" -w "$WORK" -p "$STEM" -f 5 -t 5
rc=$?

say "stage 5 exit rc=$rc"
echo "keys in plan store : $(find "$WORK/keys" -name '*.crs' 2>/dev/null | wc -l)"
echo "plan store size    : $(du -sh "$WORK/keys" 2>/dev/null | cut -f1)"
echo "flat cache size    : $(du -sh "$HOME/.hevm/vfhe-crs" 2>/dev/null | cut -f1)"
df -h / | tail -1
exit $rc
