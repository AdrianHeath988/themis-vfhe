#!/usr/bin/env bash
# prove_toyboot_13q3d32.sh — gate stages 6 (capture), 7 (prove) and 8 (INDEPENDENT
# verify) for the 2^13 / 3-limb / C2S-S2C-3-2 ToyBoot bootstrap, against the keys
# bake_toyboot_13q3d32.sh baked (stages 1-5, same work dir, same setup context).
#
# Stage 6 re-captures under the setup's context and has the client half pin the
# program's own inputs/outputs into $W/io.expect; stage 8 merges that with the
# bootstrap plan's .expect into the one file `verify --expect` takes.
#
# THE VERDICT COMES FROM STAGE 8, NOT FROM PROVING. vfhe_prove_all runs an INLINE
# chain check inside the prover and can exit non-zero on it; the gate deliberately
# does not test that exit code. The inline path is also the one reproduction.md
# records as reporting chain conflicts the independent verifier does not reproduce,
# and the sizing pass reproduced exactly that (21/21 proofs PASS, "chaining: UNSOUND"
# alongside). So: ignore the inline verdict, read `verify`'s.
#
# Stage 8 runs build/bin/verify -- a separate process that re-reads the artifacts, the
# expanded sidecar, the compiler's crs_plan and the KEY STORE, re-derives every port
# map from each key's .meta rather than believing the artifact, and requires --expect
# to pin the endpoints. That is the independent check.
set -uo pipefail
H="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export HECATE="$H"
[ -f "$HOME/toolchain/env.sh" ] && source "$HOME/toolchain/env.sh"   # this host only; elsewhere the README environment is assumed live
export LD_LIBRARY_PATH="$H/build/lib${SYSROOT:+:$SYSROOT/usr/lib/x86_64-linux-gnu}:${LD_LIBRARY_PATH:-}"
export TMPDIR="$HOME/.hevm/tmp"; mkdir -p "$TMPDIR"

# ---- chain (must match the keys) -------------------------------------------
export HECATE_LATTIGO_LOGN=13 HECATE_LATTIGO_QCOUNT=3 HECATE_LATTIGO_QBITS=28
export HECATE_LATTIGO_Q0BITS=60 HECATE_LATTIGO_SCALE=26 HECATE_LATTIGO_PCOUNT=2
export HECATE_LATTIGO_BTP_C2S_DEPTH=3 HECATE_LATTIGO_BTP_S2C_DEPTH=2
export HECATE_LATTIGO_BTP_C2S_LOGSCALE=55 HECATE_LATTIGO_BTP_S2C_LOGSCALE=38
# (The gate also re-reads $W/regime.env, written by stage 1, and refuses a mismatch.)

# ---- acceleration: every path the README lists as default-on, set explicitly --
# README "Acceleration" table: CRS_GPU, QAP_GEN_GPU, QAP_GPU, CRS_CACHE, SCHED.
# QAP_GPU is the one that matters here -- it is the PROVE-side witness map.
export HECATE_CRS_GPU=1        # GPU CRS keygen (nothing left to bake, but keep it on)
export HECATE_QAP_GPU=1        # GPU QAP witness map -- the prove-side accelerator
export HECATE_QAP_GEN_GPU=1    # GPU QAP instance map
export HECATE_CRS_CACHE=1      # disk cache; without it every key is re-baked
export HECATE_A_CACHE=1        # expanded-A cache
export HECATE_PROOF_TIMING=1  # per-proof [proof-timing] lines: the serial-work figure is summed from them
# RESIDENT-KEY SCHEDULER. Measured in the sizing pass: crs_load is 138s of MPKSD's
# 346s and 197s of MPKSC's 462s -- 40-43% of the heavy proofs is loading keys off
# disk. The scheduler keeps hot keys resident and prefetches the soonest-needed onto
# idle GPUs, which is exactly that cost. (It is off during KEYGEN for a different
# reason: the probe path deadlocks. Proving is what it was built for.)
# HECATE_SCHED IS INERT ON THIS PATH -- do not re-enable it expecting a speedup.
# vfhe_prove_all dispatches with std::system(), one process per job; it never starts
# the resident-key servers. Measured: 0 "[scheduler]" lines and 0 "--server" children
# in a full prove log. The 40%-of-time crs_load the scheduler would amortise is
# therefore simply paid per job here.
export HECATE_SCHED=0

# ---- concurrency is bounded by RAM, not by GPUs -----------------------------
# MEASURED peak RSS per proof in the sizing pass: MPKSC 213.1 GB, MPKSD 165.7 GB.
# On 1003 GB that is FOUR concurrent heavy proofs (4 x 213 = 852 GB), not eight --
# 8-way would be 1.7 TB and a certain OOM. reproduction.md records a real OOM kill at
# 891 GB anonymous, so 852 is already the top of the safe band.
# MEASURED which buffers are actually heavy (>= HECATE_CRS_HEAVY_BYTES, 64 MB):
#   ctos_ks   47 buffers  avg 87 MB   HEAVY  <- MPKSD/MPKSC/BABYC/MPRANGE* live here
#   ctos_lt  632           avg  1 MB   light
#   evalmod  169           avg 15 MB   light
#   ctos_pa  118 / ctos_md 40 / ctos_mu 38   light
# So the two caps govern DIFFERENT halves of the run and both were wrong on the first
# attempt: PROVE_GPUS=4 limited the 1131 light lines to 4-way, and MAX_HEAVY was left
# UNSET so it took its default of 2 and pinned the expensive ctos_ks work to two
# processes. Observed: 2 children, 19 artifacts in 28 minutes.
#
# Worker count drives the light majority; MAX_HEAVY drives ctos_ks.
# LIVE device count, never a remembered one. A GPU wedged mid-run on 2026-08-20
# (RmInitAdapter failed) and an 8-GPU host became a 7-GPU host; the previous attempt
# still used 8, so ~1/8 of jobs were dispatched to an index that no longer existed.
export HECATE_PROVE_GPUS="${HECATE_PROVE_GPUS:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"
export HECATE_PER_GPU_SERVERS=1
# NO SILENT CPU FALLBACK. A job that cannot get a GPU aborts with a diagnostic
# instead of quietly taking the ~15x slower CPU path and misreporting the benchmark.
export HECATE_GPU_STRICT=1
# 4 concurrent heavy. Sizing peaked at 213 GB (MPKSC) / 166 GB (MPKSD) WITHOUT the
# scheduler; the live run showed ~83 GB per heavy child with it. 4 x 213 = 852 GB is
# the worst case against reproduction.md's recorded 891 GB OOM, so 4 is the ceiling
# until the live peak says otherwise. Do not raise this without fresh RSS numbers.
# 3 concurrent heavy (ctos_ks) jobs. Measured peak RSS 179-213 GB each, so 3 is
# ~640 GB worst case against 1003 GB -- under the 891 GB anonymous figure
# reproduction.md records as a real OOM kill. At 4 the previous run pinned swap at
# 8191/8191 MB with 3 GB free.
export HECATE_CRS_MAX_HEAVY="${HECATE_CRS_MAX_HEAVY:-3}"
# SCHED_KEYS/HOST_GB per reproduction.md: 2 keys per server at a 450 GB counted-key
# budget fits ~548 GB real. HOST_GB caps counted KEY BYTES, not process RSS.
export HECATE_SCHED_KEYS="${HECATE_SCHED_KEYS:-2}"
export HECATE_SCHED_HOST_GB="${HECATE_SCHED_HOST_GB:-450}"

export CGO_ENABLED=1
export CGO_CFLAGS="-I$H/include"
export CGO_LDFLAGS="$H/build/lib/libvfhe_prover_pool.a $H/build/lib/libvfhe_proof_scheduler.a -lstdc++ -lpthread"

W="$H/build/verify_gate_13q3d32"
STEM="$H/examples/optimized/dacapo/ToyBoot.30._hecate_ToyBoot.hevm"
say() { printf '\n\033[1m[prove %s] %s\033[0m\n' "$(date +%H:%M:%S)" "$*"; }

say "config: N=2^13 q0_60+3x28 P=2x61 C2S/S2C=3/2 | gpus=$HECATE_PROVE_GPUS sched=on qap_gpu=on"
echo "  keys: $(find "$W/keys/Lattigo" -name '*.crs' | wc -l)   manifest: $(wc -l < "$W/dump/ctos_proofs.manifest") lines"
echo "  heavy=$HECATE_CRS_MAX_HEAVY concurrent, workers=$HECATE_PROVE_GPUS, gpu_strict=$HECATE_GPU_STRICT"
df -h / | tail -1; free -g | sed -n 2p

say "stage 6/8: capture under the setup's context (+ client boundary pins)"
"$H/bootstrap_verify_gate.sh" -w "$W" -p "$STEM" -f 6 -t 6 || exit 1
echo "  manifest: $(wc -l < "$W/dump/ctos_proofs.manifest") lines"

say "stage 7/8: prove every manifest line   [EXPENSIVE]"
"$H/bootstrap_verify_gate.sh" -w "$W" -p "$STEM" -f 7 -t 7
echo "  vfhe_prove_all rc=$?  (non-zero here is the INLINE chain check; stage 8 decides)"
echo "  artifacts: $(ls "$W/proofs" 2>/dev/null | wc -l)"

say "stage 8/8: INDEPENDENT verifier"
"$H/bootstrap_verify_gate.sh" -w "$W" -p "$STEM" -f 8 -t 8
echo "  verify rc=$?"
