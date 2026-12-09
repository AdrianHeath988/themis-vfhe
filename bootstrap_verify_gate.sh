#!/usr/bin/env bash
# bootstrap_verify_gate.sh — the end-to-end acceptance gate for a PROVED bootstrap.
#
# Runs the whole chain and asserts the independent verifier ACCEPTs:
#
#   1 context    the client's keys + CLIENT SETUP           -> $WORK/ctx, $WORK/client.expect
#                 (publishes evalkeys.bin + btpevk.bin ONCE, writes the setup-time
#                  expectations -- evk digests, plaintext constants -- the program's
#                  boundary shapes and the bootstrap's input shape)
#   2 pubconst   public constants, from the PARAMETERS -> $WORK/pubconst
#   3 plan       setup probe: which proofs must exist  -> $WORK/keys/*_bootstrap_plan.manifest
#                 + the endpoint expectations (.expect) and the inter-proof
#                   edges incl. the family's entry/exit (.edges); merge into the
#                   compiler's plan and expand the sidecar (no key generated)
#   4 crsplan    stage 3 + generate every crs_only-capable key
#   5 keygen     bake the remaining (bootstrap) keys from a capture   [EXPENSIVE]
#   6 capture    the real bootstrap, dumping one trace buffer per proof; the client
#                half pins the program's own inputs/outputs     -> $WORK/io.expect
#   7 prove      prove every manifest line                            [EXPENSIVE]
#   8 verify     verify --pubconst --expect <client + bootstrap plan, merged>  =>  ACCEPT
#
# WHY THE ORDER IS WHAT IT IS. Stages 2 and 3 are SETUP: they run from the
# parameters and the public keys, before any server input exists, and their output
# is what the verifier later trusts. Deriving them after a proving run instead
# would make the manifest a recording of whatever the prover presented -- which is
# precisely the value a dishonest prover would like to choose.
#
# WHAT "ACCEPT" REQUIRES, so a failure can be read: every proof verifies against
# the key its statement names; the artifact set matches the plan in both directions
# (nothing undeclared, nothing missing); every port map is confirmed against the
# key's .meta; the interior composes (every net agrees, every declared edge
# observed, every cross-prime shared value restated by >= 2 proofs); and every
# unconstrained port is pinned by --expect.
#
# usage:  ./bootstrap_verify_gate.sh [-w <workdir>] [-p <program_stem>] [-f <stage>] [-t <stage>]
#   -w  work dir            (default $HECATE/build/verify_gate)
#   -f  first stage to run  (default 1)
#   -t  last stage to run   (default 8)
#   -p  compiled program stem: the path prefix for which <stem>.sidecar.json and
#       <stem>.crs_plan.json exist. REQUIRED from stage 4 on -- the bootstrap's
#       boundary edges are rewritten onto the COMPILER's edges into and out of the
#       `ckks.bootstrapc`, so there has to be a program around it. Produce one with:
#           python3 examples/benchmarks/<Bench>.py && \
#           build/bin/hecate-opt --<opt> --ckks-config=config.json \
#               examples/traced/<Bench>.mlir -o examples/optimized/<opt>/<Bench>.mlir
#       (the pass pipeline must include mark-bootstrap, which is on by default)
#
# Stages are independent and resumable: state lives in the work dir, so
# `-f 6 -t 8` re-proves and re-verifies against keys already baked.
set -euo pipefail

HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export HECATE
WORK="$HECATE/build/verify_gate"
PROGRAM=""
FROM=1
TO=8

while getopts "w:p:f:t:h" o; do
  case "$o" in
    w) WORK="$OPTARG" ;;
    p) PROGRAM="$OPTARG" ;;
    f) FROM="$OPTARG" ;;
    t) TO="$OPTARG" ;;
    h) sed -n '2,48p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) exit 2 ;;
  esac
done

BACKEND=Lattigo
mkdir -p "$WORK"
# THE REGIME IS PART OF THE WORK DIR. Every stage must run the SAME chain: the probe's
# plan, the keys, the capture and the verify all describe one parameter set, and a
# stage run from a shell that exported something else (or nothing -- the defaults
# below are NOT the ToyBoot regime) plans, bakes or captures a different circuit.
# Stage 1 records the regime; every later invocation re-reads it, and refuses a
# caller that exports a conflicting value.
REGIME="$WORK/regime.env"
REGIME_VARS="HECATE_LATTIGO_LOGN HECATE_LATTIGO_QCOUNT HECATE_LATTIGO_QBITS
  HECATE_LATTIGO_Q0BITS HECATE_LATTIGO_SCALE HECATE_LATTIGO_PCOUNT
  HECATE_LATTIGO_BTP_C2S_DEPTH HECATE_LATTIGO_BTP_S2C_DEPTH
  HECATE_LATTIGO_BTP_C2S_LOGSCALE HECATE_LATTIGO_BTP_S2C_LOGSCALE"
if [ -f "$REGIME" ] && ! { [ "$FROM" -le 1 ] && [ "$TO" -ge 1 ]; }; then
  while IFS='=' read -r k v; do
    [ -n "$k" ] || continue
    k="${k#export }"
    cur="${!k-}"
    if [ -n "$cur" ] && [ "$cur" != "$v" ]; then
      printf '\033[31mgate: %s=%s in the environment, but this work dir was set up with %s=%s\033[0m\n' \
        "$k" "$cur" "$k" "$v" >&2
      exit 1
    fi
    export "$k=$v"
  done < "$REGIME"
fi
CTX="$WORK/ctx"
PUBCONST="$WORK/pubconst"
KEYS="$WORK/keys"
DUMP="$WORK/dump"
PROOFS="$WORK/proofs"
MANIFEST="$KEYS/${BACKEND}_bootstrap_plan.manifest"
SIDECAR_EXP="$KEYS/${BACKEND}_sidecar_expanded.json"
# The CLIENT's expectation files. client.expect is written at SETUP (stage 1) from the
# client's own keys and the program's declared constants; io.expect is that file plus
# the program's own boundary, pinned by the client half after the capture from the
# ciphertexts it encrypted and got back (never from a trace or a statement). The
# verifier takes ONE file: io.expect merged with the bootstrap plan's .expect.
CLIENT_EXPECT="$WORK/client.expect"
IO_EXPECT="$WORK/io.expect"
VERIFY_EXPECT="$WORK/verify.expect"

# The bootstrappable regime: a 28-bit prover-bound residual chain (the proven part)
# under a 60-bit q0 (the EvalMod base, which needs message-ratio headroom) and 2
# special primes. Mirrors TestRealBootstrap28bitResidual — the capture in stage 6
# MUST agree with the probe in stage 3 or the plan describes a different run.
#
# OVERRIDABLE, because the store these keys need is a function of them. The plan's
# key COUNT is set by the chain length and the distinct (L, digit, field) shapes, not
# by the ring degree -- measured, it barely moves from 2^15 down to 2^12 -- so ring
# degree only scales each key's bytes while the FACTORIZATION DEPTH moves the count.
# Cutting C2S/S2C depth from 4/3 to 1/1 more than halves the distinct keys and trades
# that for more BSGS steps, i.e. more proofs over fewer keys. Use
# tools/vfhe_plan_size_estimate.cpp with TestPlanKeyInventory to size a regime before
# committing a keygen to it.
export HECATE_LATTIGO_LOGN="${HECATE_LATTIGO_LOGN:-13}"
export HECATE_LATTIGO_QCOUNT="${HECATE_LATTIGO_QCOUNT:-4}"
export HECATE_LATTIGO_QBITS="${HECATE_LATTIGO_QBITS:-28}"
export HECATE_LATTIGO_Q0BITS="${HECATE_LATTIGO_Q0BITS:-60}"
export HECATE_LATTIGO_SCALE="${HECATE_LATTIGO_SCALE:-26}"
export HECATE_LATTIGO_PCOUNT="${HECATE_LATTIGO_PCOUNT:-2}"
# Bootstrap circuit depth (0 = Lattigo's default chain).
export HECATE_LATTIGO_BTP_C2S_DEPTH="${HECATE_LATTIGO_BTP_C2S_DEPTH:-0}"
export HECATE_LATTIGO_BTP_S2C_DEPTH="${HECATE_LATTIGO_BTP_S2C_DEPTH:-0}"

# GPU. Every accelerated path is already on by default (HECATE_QAP_GEN_GPU,
# HECATE_QAP_GPU, HECATE_CRS_GPU, HECATE_A_CACHE all default true and fall back to
# CPU when no device is usable), so the only thing worth setting here is the device
# count -- otherwise it is probed via nvidia-smi per process, once per invocation.
# NOTE: CRS encryption on GPU is NATIVE-PARAMS ONLY (the !cpT::is_big branch in
# r1cs_lattice_snark_common.hpp), so every 60/61-bit key still bakes on the CPU
# big-int path. That is the dominant keygen cost here and no flag changes it.
if command -v nvidia-smi >/dev/null 2>&1; then
  export HECATE_PROVE_GPUS="${HECATE_PROVE_GPUS:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"
fi
export HECATE_PER_GPU_SERVERS="${HECATE_PER_GPU_SERVERS:-1}"

BIN="$HECATE/build/bin"
say() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
die() { printf '\033[31mgate: %s\033[0m\n' "$*" >&2; exit 1; }
run_stage() { [ "$1" -ge "$FROM" ] && [ "$1" -le "$TO" ]; }

# ---- the capture -----------------------------------------------------------
# Stages 5 and 6 need a real bootstrap that DUMPS one self-describing buffer per
# proof plus a manifest line. This used to run the Go test
# TestRealBootstrap28bitResidual, and that CANNOT dump, for two independent
# reasons:
#
#   1. It calls vm.btpEval.Bootstrap(ct) DIRECTLY, so it never reaches
#      vm.realBootstrap -- and realBootstrap is what routes a bootstrap through
#      captureModUp + proveBootstrap, which is what installs the modupSink that
#      writes the dump.
#   2. realBootstrap only takes that route when HECATE_VFHE_SINK is "selfcheck"
#      or "lattice", and the gate never set it.
#
# So the test passed in ~5s, wrote nothing, and stage 5 died with "no manifest at
# <dump>/ctos_proofs.manifest". Stages 5-8 could never have run as written.
#
# The path that DOES capture is the one README documents ("vFHE quick run", step 2)
# and nsys_reports/profile_toyboot_run.sh uses: run the COMPILED CIRCUIT through the
# HEVM with the sink on. It is also the RIGHT capture for this gate, because it is
# the real program's bootstrap -- the one whose boundary edges stage 4 rewrote onto
# the compiler's edges into and out of the ckks.bootstrapc.
#
# Do NOT add HECATE_CTOS_MAX / MODUP_MAX / PERMACCUM_MAX here. In dump mode those
# caps go UNLIMITED unless CTOS_MAX is set (modup_trace.go, bootstrap_prove.go);
# README's step 2 pins them to 1 because it is a BOUNDED profiling run. Capping here
# would capture one shape per family and silently bake a fraction of the plan.
#
#   capture_bootstrap genonly   generate the keys the shapes need, do not prove
#   capture_bootstrap prove     just dump the buffers; stage 7 proves them
capture_bootstrap() {
  local mode="$1"
  [ -n "$PROGRAM" ] || die "capture needs -p <program_stem> (see -h)"
  # The driver is derived from the compiled stem, which the gate already requires:
  #   <...>/optimized/<opt>/<Name>.<waterline>._hecate_<Name>.hevm
  local base opt name water drv
  base="$(basename "$PROGRAM")"
  opt="$(basename "$(dirname "$PROGRAM")")"
  name="${base%%.*}"
  water="$(printf '%s' "$base" | cut -d. -f2)"
  drv="$HECATE/examples/tests/$name.py"
  [ -f "$drv" ] || die "no capture driver $drv for program stem $PROGRAM
  (the gate captures by RUNNING the compiled circuit; examples/tests/<Name>.py is
  the driver that loads <Name>.<waterline>._hecate_<Name>.hevm)"
  echo "  capture: $name via $opt waterline=$water  (sink=lattice, dump=$DUMP, ctx=$CTX)"
  local genv=""
  [ "$mode" = "genonly" ] && genv="HECATE_CRS_GENONLY=1"
  [ -f "$CTX/btpevk.bin" ] || die "no published bootstrapping keys in $CTX -- run stage 1
  (the client setup publishes them ONCE; a capture under any other key set switches
  under keys the setup's evk digests never saw)"
  # THE SETUP'S CONTEXT. HECATE_HEVM_CTX points the Python HEVM at $CTX instead of
  # ~/.hevm/LATTIGO, so the capture switches under exactly the keys stage 1 published
  # and the plan probe pinned. The HEVM runs no clientSetup here (no HECATE_EXPECT_OUT):
  # that would publish FRESH keys. Instead HECATE_PIN_IO_OUT has the client half pin
  # the program's own boundary into a copy of the setup's records after the run.
  #
  # NO HECATE_PUBCONST_WRITE: the public-constants loaders are write-once, and every
  # entry the capture used to write (the multi-P shape headers included) is written by
  # the SETUP probe (stage 3) into the same store. A capture that writes constants is
  # a prover choosing them.
  #
  # No per-family caps either (HECATE_CTOS_MAX / MODUP_MAX / LINTRANS_MAX /
  # PERMACCUM_MAX / VFHE_ONLY / VFHE_BOOTSTRAP_ONLY): a capped capture proves a
  # fraction of the plan, which the verifier then reports as MISSING.
  #
  # HECATE_SCHED=0: a keygen/capture run must not stand up the resident-key
  # scheduler's server pool. HECATE_VFHE_PROOF_DIR: the capture proves the BASE
  # CIRCUIT's ops inline (only the bootstrap family is routed to the dump and
  # re-proved by stage 7).
  local pinv=""
  if [ "$mode" = "prove" ]; then
    [ -s "$CLIENT_EXPECT" ] && [ -s "$CLIENT_EXPECT.boundary" ] || die "no client setup
  records at $CLIENT_EXPECT -- run stage 1"
    cp "$CLIENT_EXPECT" "$IO_EXPECT"
    cp "$CLIENT_EXPECT.boundary" "$IO_EXPECT.boundary"
    pinv="HECATE_PIN_IO_OUT=$IO_EXPECT"
  fi
  ( cd "$HECATE/examples" \
    && printf '\n' \
       | env -u HECATE_PUBCONST_WRITE -u HECATE_EXPECT_OUT -u HECATE_CTOS_MAX \
             -u HECATE_MODUP_MAX -u HECATE_LINTRANS_MAX -u HECATE_PERMACCUM_MAX \
             -u HECATE_VFHE_ONLY -u HECATE_VFHE_BOOTSTRAP_ONLY \
             HECATE_VFHE_SINK=lattice HECATE_CTOS_DUMP="$DUMP" HECATE_SCHED=0 \
             HECATE_HEVM_CTX="$CTX" HECATE_VFHE_PROOF_DIR="$PROOFS" $genv $pinv \
             python3 "tests/$name.py" "$opt" "$water" LATTIGO CPU )
}

# The compiled program's constant file, beside its traced source (the driver loads
# traced/_hecate_<Name>.cst next to optimized/<opt>/<Name>.<wl>._hecate_<Name>.hevm).
program_cst() {
  local base name
  base="$(basename "$PROGRAM")"
  name="${base%%.*}"
  printf '%s' "$(dirname "$(dirname "$(dirname "$PROGRAM")")")/traced/_hecate_${name}.cst"
}

# ---- 0. preflight ----------------------------------------------------------
for b in vfhe_crs_plan_gen vfhe_crs_gen vfhe_prove_all vfhe_prove_tool verify; do
  [ -x "$BIN/$b" ] || die "$BIN/$b not built (ninja $b)"
done
SO="$HECATE/build/lib/libLATTIGO_HEVM.so"
[ -f "$SO" ] || die "no $SO (ninja LATTIGO_HEVM)"
mkdir -p "$CTX" "$PUBCONST" "$KEYS" "$DUMP" "$PROOFS"

if run_stage 1 || [ "$FROM" -ge 3 ] || [ "$TO" -ge 3 ]; then
  [ -n "$PROGRAM" ] || die "stages 1 and >=3 need -p <program_stem> (see -h): the
  client setup is program-aware (which keys, which constants, the bootstrap's input
  shape), and the bootstrap's boundary edges are rewritten onto the compiler's edges
  into and out of the ckks.bootstrapc, so a compiled program has to exist around it."
  [ -f "$PROGRAM.sidecar.json" ]  || die "no $PROGRAM.sidecar.json"
  [ -f "$PROGRAM.crs_plan.json" ] || die "no $PROGRAM.crs_plan.json"
fi

# ---- 1. context ------------------------------------------------------------
if run_stage 1; then
  say "1/8 context — the client's keys"
  # create_context is exported by the runtime .so; drive it with a tiny Go shim so
  # the gate needs no Python.
  rm -rf "$CTX"; mkdir -p "$CTX"
  : > "$REGIME"
  for k in $REGIME_VARS; do
    [ -n "${!k-}" ] && echo "$k=${!k}" >> "$REGIME"
  done
  echo "  regime: $(tr '\n' ' ' < "$REGIME")"
  CST="$(program_cst)"
  [ -f "$CST" ] || die "no constant file $CST for $PROGRAM"
  # create_context, then the CLIENT SETUP -- both client-side, both before any server
  # input exists. clientSetup publishes evalkeys.bin and (the program bootstraps)
  # btpevk.bin ONCE into the context, writes the setup-time expectation records to
  # client.expect (+ .boundary), and its probe records the level and exact scale the
  # program hands its bootstrap (ctx/btp_input.shape), which the stage-3 plan probe
  # encrypts at. Run with a CLEAN environment: no sink, no dump, no caps.
  env -u HECATE_VFHE_SINK -u HECATE_CTOS_DUMP -u HECATE_EXPECT_OUT \
      -u HECATE_PIN_IO_OUT -u HECATE_PUBCONST_WRITE \
  python3 - "$SO" "$CTX" "$CST" "$PROGRAM" "$CLIENT_EXPECT" <<'PY'
import ctypes, sys
lib = ctypes.cdll.LoadLibrary(sys.argv[1])
lib.create_context.argtypes = [ctypes.c_char_p]
lib.create_context(sys.argv[2].encode())
lib.clientSetup.argtypes = [ctypes.c_char_p] * 4
lib.clientSetup.restype = ctypes.c_int64
rc = lib.clientSetup(*(a.encode() for a in sys.argv[2:6]))
raise SystemExit(0 if rc == 0 else 1)
PY
  [ -f "$CTX/params.bin" ] || die "create_context produced no params.bin"
  [ -f "$CTX/evalkeys.bin" ] || die "client setup published no evalkeys.bin"
  [ -f "$CTX/btpevk.bin" ] || die "client setup published no btpevk.bin (does the program bootstrap?)"
  [ -f "$CTX/btp_input.shape" ] || die "client setup recorded no bootstrap input shape"
  [ -s "$CLIENT_EXPECT" ] || die "client setup wrote no expectations"
  echo "  ctx: $(ls "$CTX" | tr '\n' ' ')"
  echo "  bootstrap input: $(cat "$CTX/btp_input.shape")"
fi

# ---- 2. public constants ---------------------------------------------------
# The DFT diagonals, the giant-step index maps, the EvalMod plaintexts and the evk
# digests, all derived from the parameters and the PUBLIC keys. From stage 4 on
# this dir is HECATE_CRS_PUBCONST, which the prover now REQUIRES whenever keys come
# from the plan: the lintrans diagonals are a public input no CRS binds, so without
# the manifest nothing pins the bootstrap's decoding matrix.
if run_stage 2; then
  say "2/8 public constants — from the parameters, not from a trace"
  [ -f "$CTX/btpevk.bin" ] || die "no published bootstrapping keys in $CTX (stage 1): the
  evk digest must be taken over the keys the client published"
  python3 - "$SO" "$CTX" "$PUBCONST" <<'PY'
import ctypes, sys
lib = ctypes.cdll.LoadLibrary(sys.argv[1])
lib.emitPublicConstants.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
lib.emitPublicConstants.restype = ctypes.c_int64
n = lib.emitPublicConstants(sys.argv[2].encode(), sys.argv[3].encode())
print(f"  {n} manifest entries")
raise SystemExit(0 if n >= 0 else 1)
PY
fi

export HECATE_CRS_PUBCONST="$PUBCONST"
export HECATE_CRS_PLAN_DIR="$KEYS"
export HECATE_CRS_BACKEND="$BACKEND"

# ---- 3+4. the plan ---------------------------------------------------------
# vfhe_crs_plan_gen does both: with HECATE_PUBCONST_CTX set it runs the setup probe
# (stage 3 — the plan manifest, the .expect endpoint records and the .edges file
# carrying the interior hand-offs plus the family's entry/exit), then merges those
# rows into the compiler's plan, expands the sidecar, and generates every key whose
# shape is derivable with no trace.
if run_stage 3 || run_stage 4; then
  if run_stage 4; then
    say "3+4/8 setup probe + plan merge + crs_only keygen"
    planonly=""
  else
    say "3/8 setup probe + plan merge (no keygen)"
    planonly="HECATE_CRS_PLAN_ONLY=1"
  fi
  env -u HECATE_PUBCONST_WRITE $planonly \
  HECATE_PUBCONST_CTX="$CTX" \
  HECATE_SIDECAR="$PROGRAM.sidecar.json" \
    "$BIN/vfhe_crs_plan_gen" "$BACKEND" "$PROGRAM.crs_plan.json"

  [ -f "$MANIFEST" ] || die "probe wrote no $MANIFEST"
  [ -f "$MANIFEST.expect" ] || die "probe wrote no endpoint expectations"
  [ -f "$MANIFEST.edges" ] || die "probe wrote no inter-proof edges"
  [ -f "$SIDECAR_EXP" ] || die "no expanded sidecar at $SIDECAR_EXP"

  # The two properties the plan must have for the bootstrap to be verifiable at
  # all. Both were silently absent before, and both fail CLOSED much later (as
  # `missing` keys and unpinnable endpoints), so they are asserted here where the
  # diagnosis is cheap.
  grep -q '^entry ' "$MANIFEST.edges" && grep -q '^exit ' "$MANIFEST.edges" || die \
    "the probe did not identify the bootstrap's entry/exit sub-proofs; its input
  and output will be endpoints no --expect record can pin (both are server-side
  intermediates), and verify WILL reject"
  grep -qE '(^| )MPRANGEX' "$MANIFEST" || die \
    "no X<P range closer in the plan: nothing would bound the shared CRT integer
  the mod-down's per-factor proofs bind residues of, and every base extension
  would be vacuous"
  grep -qE '(^| )KS1_' "$MANIFEST" || die \
    "no KS1 line in the plan: ModUp's dense->sparse encapsulation key-switch is
  not being proved. This one hides especially well -- the capture declares the
  edges it produces either way, so the coverage report calls the hand-off BOUND
  while no board stands behind it. It has failed that way twice: once because the
  prime->slot map was still nil at ModUp's head (so no topology key could be
  derived and the manifest line was dropped), and once because the line named the
  RELIN family, whose prover is compiled at the catalog's ring degree rather than
  the bootstrap's."
  # Dataflow coverage. Every operand with no producing proof is a dangling endpoint,
  # and an INTERIOR one can never be pinned -- the client never saw that value -- so
  # each is a verify REJECT. Reported here, where it is diagnosable, rather than left
  # to surface as an unpinned count at stage 8. Read the distinct column (field 5):
  # a consumer is registered once per limb with the same fingerprint, so the raw
  # tallies overstate the gap by the limb count.
  if [ -f "$MANIFEST.edges.coverage" ]; then
    ub=$(awk '{s+=$5} END{print s+0}' "$MANIFEST.edges.coverage")
    self=$(awk '{s+=$6} END{print s+0}' "$MANIFEST.edges.coverage")
    zero=$(awk '{s+=$7} END{print s+0}' "$MANIFEST.edges.coverage")
    echo "  dataflow: $ub distinct hand-off(s) with no producing proof" \
         "(+$zero structural zero operand(s), a constant to pin rather than bind)"
    awk '$5>0 {printf "              %-22s %d unbound of %d distinct\n", $1, $5, $4+$5}' \
        "$MANIFEST.edges.coverage"
    [ "$self" = "0" ] || die "$self operand(s) unbound only because their sole
  producer is the consumer -- a missing producer registration, not a missing board"
  fi
  echo "  boundary: $(grep -E '^(entry|exit) ' "$MANIFEST.edges" | tr '\n' ';')"
  echo "  range closers: $(grep -coE '(^| )MPRANGEX' "$MANIFEST") X<P line(s), \
$(grep -coE '(^| )MPRANGED' "$MANIFEST") digit line(s)"
fi

# ---- 5. the remaining keys -------------------------------------------------
# The bootstrap families are not crs_only-capable yet (vfhe_crs_plan_gen DEFERs
# them), so their keys are baked from a capture instead. HECATE_CRS_PLAN_DIR is set,
# so ensure_crs still files each one under its compile-time crs_id WITH its port
# map -- which is what lets the verifier find the key and confirm the port layout.
if run_stage 5; then
  say "5/8 keygen for the deferred (bootstrap) keys — SLOW"
  echo "  the 60-bit big-field keys dominate; expect hours and a large disk footprint"
  if [ ! -s "$DUMP/ctos_proofs.manifest" ]; then
    echo "  capturing a trace for the shapes first"
    capture_bootstrap genonly
    [ -s "$DUMP/ctos_proofs.manifest" ] || die "capture produced no manifest at
  $DUMP/ctos_proofs.manifest -- nothing for vfhe_crs_gen to bake. Check that the
  program actually contains a ckks.bootstrapc (compile with --enable-vfhe and a
  level budget it exceeds) and that HECATE_VFHE_SINK reached the runtime."
    echo "  captured $(wc -l < "$DUMP/ctos_proofs.manifest") proof line(s), $(du -sh "$DUMP" | cut -f1)"
  else
    echo "  reusing existing capture: $(wc -l < "$DUMP/ctos_proofs.manifest") proof line(s)"
  fi
  HECATE_CRS_CACHE=1 "$BIN/vfhe_crs_gen" "$DUMP"
fi

# ---- 6. capture ------------------------------------------------------------
# The real bootstrap, dumping one self-describing buffer per proof. Same regime as
# the probe, so the manifest it writes must line up with the plan's.
if run_stage 6; then
  say "6/8 capture — the real bootstrap"
  rm -f "$DUMP/ctos_proofs.manifest"
  # A new capture is a new run: artifacts left from an earlier one (other data,
  # possibly another plan) would verify as UNDECLARED or re-satisfy boards this run
  # never proved. The program's inline proofs of THIS capture land here next.
  find "$PROOFS" -maxdepth 1 -name '*.vfp' -delete 2>/dev/null || true
  capture_bootstrap prove
  [ -s "$DUMP/ctos_proofs.manifest" ] || die "capture produced no manifest"
  echo "  $(wc -l < "$DUMP/ctos_proofs.manifest") proof lines"
fi

# ---- 7. prove --------------------------------------------------------------
if run_stage 7; then
  say "7/8 prove — every manifest line"
  HECATE_CRS_CACHE=1 \
  HECATE_VFHE_PROOF_DIR="$PROOFS" \
    "$BIN/vfhe_prove_all" "$DUMP"
  echo "  $(ls "$PROOFS" | wc -l) artifact(s)"
fi

# ---- 8. verify -------------------------------------------------------------
if run_stage 8; then
  say "8/8 verify — the independent verifier"
  # The expanded sidecar (not the compiler's) — it is the one whose bootstrap mark
  # has been expanded into the family's sub-proofs and whose boundary edges have
  # been rewritten across the sub-op band.
  # ONE expectation file: the client's (setup records + its own inputs/outputs) and
  # the bootstrap plan's (the family's constants, evk digests, structural zeros), both
  # authored at setup / by the client, never by the proving run. A net recorded in
  # both must carry one value; a disagreement is refused, not resolved.
  [ -s "$IO_EXPECT" ] || die "no $IO_EXPECT -- run stage 6 (the client pins its boundary there)"
  [ -s "$MANIFEST.expect" ] || die "no $MANIFEST.expect -- run stage 3"
  python3 - "$VERIFY_EXPECT" "$IO_EXPECT" "$MANIFEST.expect" <<'PY'
import struct, sys
MAGIC = b"VFHEXPC\x01"
out, ins = sys.argv[1], sys.argv[2:]
recs, order = {}, []
for path in ins:
    b = open(path, "rb").read()
    if b[:8] != MAGIC:
        sys.exit(f"{path}: not an expectation manifest")
    n, = struct.unpack_from("<I", b, 8); off = 12
    for _ in range(n):
        nl, = struct.unpack_from("<I", b, off); off += 4
        net = b[off:off + nl]; off += nl
        nv, = struct.unpack_from("<Q", b, off); off += 8
        vals = b[off:off + 16 * nv]; off += 16 * nv
        if net in recs:
            if recs[net] != (nv, vals):
                sys.exit(f"net {net.decode()} has DIFFERENT records in two files")
            continue
        recs[net] = (nv, vals); order.append(net)
with open(out, "wb") as f:
    f.write(MAGIC); f.write(struct.pack("<I", len(order)))
    for net in order:
        nv, vals = recs[net]
        f.write(struct.pack("<I", len(net))); f.write(net)
        f.write(struct.pack("<Q", nv)); f.write(vals)
print(f"  merged {len(order)} expectation record(s) -> {out}")
PY
  "$BIN/verify" "$PROOFS" "$SIDECAR_EXP" "$PROGRAM.crs_plan.json" "$KEYS" \
      --pubconst "$PUBCONST" --expect "$VERIFY_EXPECT"
fi
