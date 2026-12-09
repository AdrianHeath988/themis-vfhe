#include "vfhe/ChainVerifier.h"
#include "vfhe/LatticeZKSink.h"

#include "vfhe/PrimeCatalogGenerated.h"
#include "vfhe/TraceLayout.h"
#include "vfhe/gadgets/CT_NTT_gadget.h"
#include "vfhe/gadgets/GS_INTT_gadget.h"
#include "vfhe/gadgets/LinearTransform_gadget.h"
#include "vfhe/gadgets/PermuteAccumulate_gadget.h"
#include "vfhe/gadgets/ModDownP_gadget.h"
#include "vfhe/gadgets/KeyswitchMAC_gadget.h"
#include "vfhe/gadgets/RnsDigitBinding_gadget.h"
#include "vfhe/gadgets/WideRangeP_gadget.h"

// Backend-specific R1CS board generators (compile-time-derived constraint
// systems, one per FHE op). prove_* builds its board via these, then fills the
// witness. The Lattigo header includes the SEAL header (shared *Board structs +
// backend-parameterized cores).
#include "vfhe/protoboard_generator_SEAL.h"
#include "vfhe/protoboard_generator_Lattigo.h"

// lattice-zksnark / libsnark
#include "libsnark/gadgetlib1/pb_variable.hpp"
#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"
#include "vfhe/ProverField.h"  // AFTER common.hpp: uses Fp_b28/Fp_b60/Ring_common*
#include "vfhe/CrsDiskCache.h"  // AFTER r1cs_lattice_snark.hpp (uses its generator)
#include "vfhe/CrsPlan.h"       // crs_id / field-slot helpers for the planned CRS path
#include "vfhe/ProofArtifact.h"  // per-proof on-disk artifact for the independent verifier
#include "vfhe/PsiDerive.h"     // compile-time psi (replaces recover-from-trace)
#include "vfhe/PublicConstants.h"  // Part B: DFT diagonals / automorphism-idx manifest

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <unistd.h>

namespace vfhe {

namespace {


constexpr std::size_t kN = vfhe::ActiveConfig::kPolyDegree;
constexpr std::size_t kCtSize = 2;

// J-th prime of the active 28-bit Q-chain, from the catalog (the J-th Q-role
// 28-bit slot in catalog order, mirroring SEAL_HEVM::pick_provable_chain). Lets
// the prover derive centered-mod-up digit primes from params (compile-time-known
// constraint COUNT) instead of the trace tail on the crs_only path. NOTE: this
// only knows the 28-bit chain — a Lattigo BOOTSTRAP chain prepends a 60-bit q0 at
// position 0, shifting these up by one; use chain_digit_prime for chain position.
inline std::uint64_t active_q_chain_prime(std::size_t J) {
  std::size_t seen = 0;
  for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i) {
    const vfhe::PrimeSlot &s = vfhe::kPrimeCatalog[i];
    if (s.role == vfhe::PrimeRole::Q && s.bit_width == 28) {
      if (seen == J) return s.value;
      ++seen;
    }
  }
  return 0;
}

// Max bit-decomposition width over ALL droppable Q-chain (28-bit-role) primes.
// chain_max_u_bits() USED TO LIVE HERE. It returned the widest NOMINALLY-28-bit
// Q slot in the catalog (32, the label being nominal -- 2113929217 is really 31
// bits) and every rescale binding was sized at it, so one key covered all levels.
// That holds only while every dropped prime is a nominal-28-bit prime. A
// BOOTSTRAP chain drops 39/56/60-bit primes, and at 32 bits the honest dropped
// residue does not fit the bit array at all: every ctos_rs_* board was
// unsatisfiable no matter how exact its trace. Widening to one chain-wide max
// would fit, but the binding's wrap is a free Boolean, so the width alone bounds
// the integer recomposed there -- 60 bits against a 39-bit drop loosens that
// bound by 2^21. The width is therefore per dropped prime, bitlen(q_last), and
// it rides in the topology key as _U<bits> so the crs id separates the shapes.
// See rns_binding_u_bits / crs_bootstrap_variant in CrsPlan.h.

// The active 60-bit bottom prime q0 (first 60-bit Q-role slot). Lattigo BOOTSTRAP
// chains prepend this as chain digit 0 (the EvalMod base prime, levelP=0 hybrid
// key-switch base); pure-provable 28-bit chains have none. See chain_digit_prime.
inline std::uint64_t active_q0_60_prime() {
  for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i) {
    const vfhe::PrimeSlot &s = vfhe::kPrimeCatalog[i];
    if (s.role == vfhe::PrimeRole::Q && s.bit_width == 60) return s.value;
  }
  return 0;
}

// Whether the active runtime chain prepends a 60-bit q0 (bootstrap chains do:
// HECATE_LATTIGO_Q0BITS=60). Used ONLY on the crs_only path (no trace to read the
// real primes from); the prove path takes the per-digit primes from the trace
// tail directly, so it needs no config guess.
inline bool chain_has_q0_60() {
  const char *e = std::getenv("HECATE_LATTIGO_Q0BITS");
  return e && std::atoi(e) >= 60 && active_q0_60_prime() != 0;
}

// Digit prime at CHAIN position J, chain-aware: a 60-bit q0 occupies position 0
// and shifts the 28-bit chain up by one. Both the producing (diagonal) and
// consuming centered-mod-up bindings must size digit J by THIS prime's width, or
// a 60-bit q0 digit gets bit-decomposed into 28 bits (truncated) and EVERY
// factor's recompose constraint fails. Used on the crs_only (no-trace) path.
inline std::uint64_t chain_digit_prime(std::size_t J, bool has_q0_60) {
  if (has_q0_60) return J == 0 ? active_q0_60_prime() : active_q_chain_prime(J - 1);
  return active_q_chain_prime(J);
}

// Catalog slot id (e.g. "Q19_28") for a prime value, or "" if not in the catalog.
// Used to key the rescale DROPPED-side CRS by the dropped prime's field: the prove
// path knows the dropped prime (aux_prime = q_last) and needs the same crs_id the
// plan generated it under.
inline std::string slot_id_of_prime(std::uint64_t v) {
  for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i)
    if (vfhe::kPrimeCatalog[i].value == v)
      return std::string(vfhe::kPrimeCatalog[i].id);
  return std::string();
}

// The key-switch special prime the COMPILER picked (MarkVFHETraces pSlot, mirroring
// the runtime's provableChain): the NARROWEST role-P slot at least as wide as the
// widest Q prime -- 60 on a chain with a 60-bit q0, which forces a 61-bit P; the
// 28-bit P otherwise. active_p_prime() below always returned the 28-bit P, so on the
// q0=60 chain crs_only baked relin__*/rotate__* with a 31-bit mod-down binding
// while the trace path (aux_prime = the real P1_61) builds a 61-bit one.
inline std::uint64_t active_ks_p_prime() {
  unsigned need = 28;
  if (const char *e = std::getenv("HECATE_LATTIGO_QBITS")) {
    const int v = std::atoi(e);
    if (v > 0) need = static_cast<unsigned>(v);
  }
  if (chain_has_q0_60() && need < 60) need = 60;
  const vfhe::PrimeSlot *best = nullptr;
  for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i) {
    const vfhe::PrimeSlot &s = vfhe::kPrimeCatalog[i];
    if (s.role != vfhe::PrimeRole::P || s.bit_width < need) continue;
    if (!best || s.bit_width < best->bit_width) best = &s;
  }
  return best ? best->value : 0;
}

// The active special prime P (first 28-bit P-role slot in catalog order). The
// runtime passes P as aux_prime from the trace header; crs_only derives it here
// so relin/rotate key-switch CRS can be generated with no trace (P sets the
// mod-down RnsDigitBinding wrap width u_bits_P, part of the constraint shape).
inline std::uint64_t active_p_prime() {
  for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i) {
    const vfhe::PrimeSlot &s = vfhe::kPrimeCatalog[i];
    if (s.role == vfhe::PrimeRole::P && s.bit_width == 28) return s.value;
  }
  return 0;
}

// ===========================================================================
// Multi-P bootstrap shape — the trace-free source for MPKS / MPKSD / MPKSC /
// MPRANGE / MDP / MDRANGE.
//
// Each of those ops is sized by the self-describing header its trace buffer opens
// with: [N, L, nP, k, Q[L], P[nP]], where k = d (the key-switch's grouped-digit
// count) or nComp (the mod-down's component count). Those primes are not just
// bookkeeping — the boards BAKE them into constraint coefficients (pow2, PHalf_q,
// invP_q, the per-digit bit-widths Bd), so a trace-free path must reproduce the
// header EXACTLY or it generates a CRS for a different R1CS than the one the prove
// path later builds, and crs_hash_cs diverges.
//
// The header is DATA-INDEPENDENT (a function of the bootstrap parameters and the
// level, never of the ciphertext), so it is promoted to the public-constants
// manifest exactly as Part B promoted the lineartransform diagonals and the
// permaccum index maps: the prove path reads the trace, CAPTURES it
// (HECATE_PUBCONST_WRITE) and asserts manifest == trace (HECATE_CRS_PUBCONST);
// crs_only LOADS it. Identical bytes from either source ⇒ identical fnv.
//
// We do NOT re-derive these primes from the catalog. The single-P chain can be
// (chain_digit_prime does), because Go's provableChain is a short deterministic
// catalog rule; a BOOTSTRAP chain is allocated by Lattigo's StagePrimePool search,
// and a C++ re-derivation of that would be a guess that drifts silently.
// ===========================================================================
struct MpShape {
  std::size_t N = kN, L = 0, nP = 0, k = 0;
  std::vector<std::uint64_t> Q, P;
  bool valid() const {
    return L != 0 && nP != 0 && Q.size() == L && P.size() == nP;
  }
  // Factor fi is Q-limb Q[fi] while fi < L, else special prime P[fi-L].
  std::uint64_t prime(std::size_t fi) const {
    return fi < L ? Q[fi] : (fi - L < nP ? P[fi - L] : 0);
  }
  // ModUp's true digit bound, from the topology key's _W token; 0 for every
  // real (decomposing) key-switch. NOT part of flat(): the trace header is
  // unchanged, this only sizes the digit board's range proof.
  std::uint64_t digit_bound = 0;
  // The header as the trace packs it — the manifest payload is a byte-copy of this.
  std::vector<std::uint64_t> flat() const {
    std::vector<std::uint64_t> v{N, L, nP, k};
    v.insert(v.end(), Q.begin(), Q.end());
    v.insert(v.end(), P.begin(), P.end());
    return v;
  }
};

// MpShapeTokens / mp_tokens_from_topology_key moved to vfhe/CrsPlan.h: the
// VERIFIER needs the same parse, to recover a rotation's Galois element from the
// PLAN's topology key and rebuild the output automorphism the combine board no
// longer bakes.

// Capture-path write into the public-constants store: write-once, compare-always
// (PublicConstants.h pubconst_write_once). Returns false -- and the caller fails the
// proof -- when the store already holds a DIFFERENT value for this key, so a trace
// can no longer become its own authority by being written first.
inline bool pubconst_capture(const char *wd, const std::string &key,
                             ::vfhe::PubConstKind kind, std::uint32_t count,
                             std::uint32_t N, const std::uint64_t *data,
                             const char *what) {
  switch (::vfhe::pubconst_write_once(wd, g_crs_backend_name, key, kind, count, N,
                                      data)) {
    case ::vfhe::PubConstOnce::Written:
    case ::vfhe::PubConstOnce::Matched:
      return true;
    case ::vfhe::PubConstOnce::WriteFailed:
      std::cerr << "[LatticeZKSink] could not write public-constants entry " << key
                << " under " << wd << "\n";
      return true;  // absence is caught by the readers, never a silent pass
    case ::vfhe::PubConstOnce::Mismatch:
      break;
  }
  std::cerr << "[LatticeZKSink] FATAL pubconst mismatch for " << key << " ("
            << what << "): the store at " << wd
            << " already holds a different value, and entries are never overwritten"
               " from a trace\n";
  return false;
}

// mp_shape_load — the ONE place a multi-P header enters the prover. `raw` is the
// trace buffer (null on crs_only); `tok` the topology_key's shape tokens. Handles
// all three transition duties in one place: load (crs_only), capture (prove +
// HECATE_PUBCONST_WRITE), and assert manifest == trace (prove + HECATE_CRS_PUBCONST).
inline bool mp_shape_load(const char *op, const std::uint8_t *raw,
                          const MpShapeTokens &tok, MpShape &out) {
  out.digit_bound = tok.digit_bound;  // _W: ModUp's digit bound, else 0
  const std::string pkey =
      ::vfhe::pubconst_shape_key(op, tok.L, tok.nP, tok.k);

  if (g_crs_only || raw == nullptr) {
    if (!tok.complete()) {
      std::cerr << "[LatticeZKSink] " << op
                << " crs_only needs L/nP/k shape tokens in the topology_key"
                   " (e.g. MPKS_L8_P4_D2_LIMB_3_Q14_28)\n";
      return false;
    }
    ::vfhe::PubConstEntry e;
    const char *rd = ::vfhe::pubconst_read_dir();
    if (!rd || !::vfhe::pubconst_read(rd, g_crs_backend_name, pkey, e) ||
        e.kind != ::vfhe::PubConstKind::MpHeader ||
        e.N != 4u + tok.L + tok.nP || e.data.size() != e.N) {
      std::cerr << "[LatticeZKSink] " << op
                << " crs_only needs a public-constants manifest entry for " << pkey
                << " (set HECATE_CRS_PUBCONST)\n";
      return false;
    }
    out.N = e.data[0]; out.L = e.data[1]; out.nP = e.data[2]; out.k = e.data[3];
    out.Q.assign(e.data.begin() + 4, e.data.begin() + 4 + out.L);
    out.P.assign(e.data.begin() + 4 + out.L, e.data.begin() + 4 + out.L + out.nP);
    if (!out.valid() || out.L != tok.L || out.nP != tok.nP || out.k != tok.k) {
      std::cerr << "[LatticeZKSink] " << op << " manifest shape for " << pkey
                << " disagrees with the topology_key tokens\n";
      return false;
    }
    return true;
  }

  auto h = [&](std::size_t i) {
    std::uint64_t v;
    std::memcpy(&v, raw + i * 8, 8);
    return v;
  };
  out.N = h(0); out.L = h(1); out.nP = h(2); out.k = h(3);
  if (out.L == 0 || out.nP == 0 || out.L > 4096 || out.nP > 64) {
    std::cerr << "[LatticeZKSink] " << op << " implausible trace header [N=" << out.N
              << " L=" << out.L << " nP=" << out.nP << " k=" << out.k << "]\n";
    return false;
  }
  out.Q.resize(out.L);
  for (std::size_t i = 0; i < out.L; ++i) out.Q[i] = h(4 + i);
  out.P.resize(out.nP);
  for (std::size_t v = 0; v < out.nP; ++v) out.P[v] = h(4 + out.L + v);

  const std::vector<std::uint64_t> flat = out.flat();
  if (const char *wd = ::vfhe::pubconst_write_dir())  // data-independent capture
    if (!pubconst_capture(wd, ::vfhe::pubconst_shape_key(op, out.L, out.nP, out.k),
                          ::vfhe::PubConstKind::MpHeader, 1,
                          static_cast<std::uint32_t>(flat.size()), flat.data(),
                          "manifest header != trace"))
      return false;
  if (const char *rd = ::vfhe::pubconst_read_dir()) {  // transition guard
    ::vfhe::PubConstEntry e;
    const std::string wkey =
        ::vfhe::pubconst_shape_key(op, out.L, out.nP, out.k);
    if (::vfhe::pubconst_read(rd, g_crs_backend_name, wkey, e) &&
        (e.data.size() != flat.size() ||
         !std::equal(flat.begin(), flat.end(), e.data.begin()))) {
      std::cerr << "[LatticeZKSink] FATAL pubconst mismatch for " << wkey
                << " (manifest header != trace) — the crs_only CRS would be for a"
                   " DIFFERENT R1CS than this proof\n";
      return false;
    }
  }
  return true;
}

// mp_rot_idx_load — the multi-P key-switch's Lattigo OUTPUT automorphism idx[N]
// (result[s] = (c_in+ks)[idx[s]]), baked into the board's variable selection. Same
// three-duty contract as mp_shape_load; keyed by the shape plus the Galois element
// (the public determinant of the permutation), so distinct rotations of one shape
// get distinct entries. `trace_idx` is null on crs_only.
inline bool mp_rot_idx_load(const std::uint8_t *raw, const std::uint64_t *trace_idx,
                            const MpShapeTokens &tok, const MpShape &shape,
                            std::vector<std::uint64_t> &out) {
  (void)raw;
  const std::string pkey = ::vfhe::pubconst_shape_key(
      "mpksidx", static_cast<std::uint32_t>(shape.L),
      static_cast<std::uint32_t>(shape.nP), static_cast<std::uint32_t>(shape.k),
      tok.variant());

  if (g_crs_only || trace_idx == nullptr) {
    ::vfhe::PubConstEntry e;
    const char *rd = ::vfhe::pubconst_read_dir();
    if (!rd || !::vfhe::pubconst_read(rd, g_crs_backend_name, pkey, e) ||
        e.kind != ::vfhe::PubConstKind::MpRotIdx || e.N != shape.N ||
        e.data.size() != shape.N) {
      std::cerr << "[LatticeZKSink] relin_multip crs_only needs a public-constants"
                   " manifest entry for " << pkey << " (set HECATE_CRS_PUBCONST)\n";
      return false;
    }
    out.assign(e.data.begin(), e.data.end());
    for (auto &v : out) v %= shape.N;
    return true;
  }

  out.assign(trace_idx, trace_idx + shape.N);
  for (auto &v : out) v %= shape.N;
  if (const char *wd = ::vfhe::pubconst_write_dir())
    if (!pubconst_capture(wd, pkey, ::vfhe::PubConstKind::MpRotIdx, 1,
                          static_cast<std::uint32_t>(shape.N), out.data(),
                          "manifest idx != trace"))
      return false;
  if (const char *rd = ::vfhe::pubconst_read_dir()) {
    ::vfhe::PubConstEntry e;
    if (::vfhe::pubconst_read(rd, g_crs_backend_name, pkey, e) &&
        (e.data.size() != out.size() ||
         !std::equal(out.begin(), out.end(), e.data.begin()))) {
      std::cerr << "[LatticeZKSink] FATAL pubconst mismatch for " << pkey
                << " (manifest idx != trace)\n";
      return false;
    }
  }
  return true;
}

// Active backend for psi derivation (set by the LatticeZKSink ctor from backend_).
// psi is backend-dependent for the same prime (SEAL minimal root vs Lattigo's
// g^((q-1)/2N)), so the derived value must match the running backend's NTT root.
PsiBackend g_psi_backend = PsiBackend::SEAL;

// Compile-time psi for FieldT, replacing recover-from-trace. `fhe_prime` is the
// op's own RNS prime (slot->value); psi is derived from (kN, fhe_prime, backend)
// and embedded in FieldT. During the transition we still recover psi from the
// trace and ASSERT the two agree (a mismatch means the derivation convention is
// wrong for this backend, or recover_psi's formula drifted) — a loud, hard error
// rather than a silent CRS/prove divergence. Returns the DERIVED psi as the
// source of truth so phase-1 CRS gen (which has no trace) and phase-2 prove bake
// the identical twiddle coefficients.
template <typename FieldT>
FieldT resolve_psi(std::uint64_t fhe_prime, FieldT recovered, const char *op,
                   std::uint32_t limb, std::size_t ring_N) {
  // psi is the 2N-th root, so N is part of its DEFINITION -- a different ring
  // degree gives a different root for the same prime. This used to derive at the
  // compile-time kN (ActiveConfig::kPolyDegree) while the boards were built from
  // the trace header's N, so any run whose ring degree was not the configured one
  // got a root for the wrong ring and every NTT-bearing R1CS came out unsatisfied.
  // A bootstrap is exactly that case: it runs at the FHE parameters' N.
  const std::uint64_t d = derive_psi(ring_N, fhe_prime, g_psi_backend);
  const FieldT psi_d(d);
  const bool recoverable = recovered != FieldT::zero();
  if (recoverable && recovered != psi_d) {
    std::cerr << "[psi] MISMATCH op=" << op << " limb=" << limb
              << " prime=" << fhe_prime << " N=" << ring_N << " derived=" << d
              << " != recovered-from-trace (convention error)\n";
  } else if (std::getenv("HECATE_PSI_DEBUG")) {
    std::cerr << "[psi] OK op=" << op << " limb=" << limb << " prime=" << fhe_prime
              << " derived=" << d
              << (recoverable ? " == recovered-from-trace"
                              : " (trace degenerate; derived used)")
              << "\n";
  }
  return psi_d;
}

// As resolve_psi, but for the INVERSE 2N-th root psi^-1 used by iNTT gadgets
// (rescale-dropped, mod-up/relin producing side). Derives psi from params,
// inverts, and asserts the inverse matches the trace-recovered psi^-1.
template <typename FieldT>
FieldT resolve_psi_inv(std::uint64_t fhe_prime, FieldT recovered_inv,
                       const char *op, std::uint32_t limb, std::size_t ring_N) {
  const std::uint64_t d = derive_psi(ring_N, fhe_prime, g_psi_backend);
  const FieldT psi_inv_d = FieldT(d).inverse();
  const bool recoverable = recovered_inv != FieldT::zero();
  if (recoverable && recovered_inv != psi_inv_d) {
    std::cerr << "[psi] MISMATCH op=" << op << " limb=" << limb
              << " prime=" << fhe_prime << " N=" << ring_N << " derived(psi^-1)"
              << " != recovered-from-trace (convention error)\n";
  } else if (std::getenv("HECATE_PSI_DEBUG")) {
    std::cerr << "[psi] OK op=" << op << " limb=" << limb << " prime=" << fhe_prime
              << " derived(psi^-1)"
              << (recoverable ? " == recovered-from-trace"
                              : " (trace degenerate; derived used)")
              << "\n";
  }
  return psi_inv_d;
}

// --- vFHE benchmarking (process-wide accumulators) ---
std::uint64_t g_proof_ns = 0;    // total time inside on_trace_complete
std::uint64_t g_crs_gen_ns = 0;  // CRS-generation sub-part
std::size_t g_crs_count = 0;     // distinct CRS keys generated
std::size_t g_crs_bytes = 0;     // resident bytes attributable to CRS gen
std::uint64_t g_prove_ns = 0;    // total snark PROVE time (proof generation only)
std::uint64_t g_verify_ns = 0;   // always 0: the prover does not verify (see below)

// Timing wrapper around the SNARK prove. There is deliberately no verify
// counterpart: verifying needs the vk, whose secret key lets its holder forge
// proofs, so the vk stays with the client (CrsDiskCache.h, crs_vk_path) and the
// prover never loads it. A proof that comes back from prove is "produced";
// whether it is valid is for the `verify` binary to decide.
namespace vfhe_timing {
template <typename ppT, typename cpT, typename Params, typename... A>
inline auto prove(A &&...a) {
  const auto t0 = std::chrono::steady_clock::now();
  auto r = libsnark::r1cs_lattice_snark_prove<ppT, cpT, Params>(std::forward<A>(a)...);
  g_prove_ns += static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - t0)
          .count());
  return r;
}
}  // namespace vfhe_timing

// Resident set size of this process, in bytes (Linux /proc/self/statm).
std::size_t proc_rss_bytes() {
  std::ifstream f("/proc/self/statm");
  long total = 0, resident = 0;
  if (f >> total >> resident)
    return static_cast<std::size_t>(resident) *
           static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  return 0;
}

// RSS TICKER: sample resident memory on a background thread while a named phase
// runs, so a phase that grows for half an hour is attributed to itself rather than
// inferred afterwards from where the log happened to stop. Point samples either
// side of a phase cannot distinguish "allocated 500 GB steadily" from "allocated it
// in the last second", and that distinction is what separates a leak from a large
// working set. Prints peak on destruction.
struct RssTicker {
  std::string label;
  std::atomic<bool> stop{false};
  std::size_t peak = 0;
  std::thread th;
  explicit RssTicker(std::string l, unsigned every_s = 15) : label(std::move(l)) {
    th = std::thread([this, every_s] {
      const auto t0 = std::chrono::steady_clock::now();
      while (!stop.load(std::memory_order_relaxed)) {
        const std::size_t r = proc_rss_bytes();
        if (r > peak) peak = r;
        const double secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
        std::cout << "[region-mem]   .. " << label << " t=" << (int)secs
                  << "s rss=" << (r / 1073741824.0) << "GB" << std::endl;
        for (unsigned i = 0; i < every_s * 10 && !stop.load(); ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    });
  }
  ~RssTicker() {
    stop.store(true);
    if (th.joinable()) th.join();
    std::cout << "[region-mem]   == " << label
              << " PEAK rss=" << (peak / 1073741824.0) << "GB" << std::endl;
  }
};

// RAII: accumulate the enclosing scope's wall time into a counter (ns).
struct NsAccum {
  std::chrono::steady_clock::time_point t0;
  std::uint64_t &acc;
  explicit NsAccum(std::uint64_t &a)
      : t0(std::chrono::steady_clock::now()), acc(a) {}
  ~NsAccum() {
    acc += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
  }
};

// Times + sizes a CRS generation (call around the generator). Returns nothing;
// updates the global accumulators.
struct CrsGenMeter {
  std::chrono::steady_clock::time_point t0;
  std::size_t rss0;
  CrsGenMeter() : t0(std::chrono::steady_clock::now()), rss0(proc_rss_bytes()) {}
  ~CrsGenMeter() {
    g_crs_gen_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
    std::size_t rss1 = proc_rss_bytes();
    if (rss1 > rss0) g_crs_bytes += rss1 - rss0;
    ++g_crs_count;
  }
};

// Per-proof timing (opt-in: HECATE_PROOF_TIMING). On scope exit — covering early
// returns AND the crs_genonly_done throw — logs this proof's CRS-load / CRS-gen /
// prove+verify breakdown. The crs_* parts are deltas of the process-wide
// accumulators over this single call; prove+verify is the remainder of wall time.
struct ProofTimingLog {
  std::chrono::steady_clock::time_point t0;
  std::uint64_t gen0, load0, prove0, verify0;
  std::string topo;
  bool on;
  explicit ProofTimingLog(std::string_view t)
      : t0(std::chrono::steady_clock::now()),
        gen0(g_crs_gen_ns),
        load0(g_crs_load_ns),
        prove0(g_prove_ns),
        verify0(g_verify_ns),
        topo(t),
        on(std::getenv("HECATE_PROOF_TIMING") != nullptr) {}
  ~ProofTimingLog() {
    if (!on) return;
    auto ms = [](std::uint64_t ns) -> unsigned long long { return ns / 1000000ull; };
    const std::uint64_t total = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
    const std::uint64_t gen = g_crs_gen_ns - gen0;
    const std::uint64_t load = g_crs_load_ns - load0;
    // EXCLUSIVE snark time, from the timers that actually wrap
    // r1cs_lattice_snark_prove / _verify -- not a residual.
    const std::uint64_t prove = g_prove_ns - prove0;
    const std::uint64_t verify = g_verify_ns - verify0;
    // Everything else this call did: build the protoboard (gen_board_*), assign the
    // witness from the trace, write the artifact. The old line folded all of this
    // into a "prove+verify" residual, which read as SNARK work and is not -- the
    // board is rebuilt from scratch on every proof, with no cache.
    const std::uint64_t other =
        total > gen + load + prove + verify ? total - gen - load - prove - verify : 0;
    std::fprintf(stderr,
                 "[proof-timing] %s  crs_load=%llums crs_gen=%llums "
                 "board+witness=%llums prove=%llums verify=%llums total=%llums\n",
                 topo.c_str(), ms(load), ms(gen), ms(other), ms(prove), ms(verify),
                 ms(total));
  }
};

template <typename ppT, typename cpT, typename Params>
struct ProverContext {
  bool params_ready = false;
  std::unique_ptr<LWERandomness::PseudoRandomGenerator> prg;
  std::unique_ptr<LWERandomness::DiscreteGaussian> dg;
  // Lazy-allocate so the default-constructed ProverContext doesn't trigger
  // public_parameter's random sampling (which dereferences uninitialized
  // libsnark field PRG).
  std::unique_ptr<libsnark::r1cs_lattice_snark_crs<ppT, cpT, Params>> crs;
  std::unique_ptr<libsnark::r1cs_lattice_snark_verification_key<ppT, cpT, Params>> vk;

  // SEAL's 2N-th root psi mod q is a field constant, but it is recovered from
  // the trace (X_out - Y_out = 2*Y_in*psi at the deepest NTT stage), which is
  // degenerate when Y_in == 0 (zero coefficient patterns, e.g. ciphertexts
  // derived from a multiply-by-0). The CT_NTT constraints bake psi, so every
  // proof sharing a CRS MUST use the identical psi. Cache the first non-zero
  // recovery and reuse it for the CRS and all subsequent proofs on this ctx.
  libff::Fr<ppT> cached_psi;
  bool psi_set = false;

  // CACHED KEY-SWITCH BOARD. The relin/rotate R1CS is shape-only -- a function of
  // (N, ct size, factor, Lq_pad, P, psi, digit primes, rotation) -- i.e. of the
  // crs_id this context is keyed by, never of the trace. It was nevertheless
  // rebuilt from scratch for every proof: ~47M small allocations for a 15.6M-
  // constraint rotate board, measured at 12-14 s of the 51 s a 2^14 rotate proof
  // took, on ONE core while the GPU idled. Build it once per resident key, keep
  // the protoboard on the heap (the gadgets hold a reference to it), and per
  // trace only clear_values() + refill the witness. Dropped with the key by
  // on_evict (wired into ensure_crs's residency thunk) so memory tracks
  // residency, not the number of keys ever seen. board_sig guards against the
  // same context being asked for a different shape (it should never happen --
  // the context IS the crs_id -- but a silent wrong board would only surface as
  // a proof `verify` rejects). board_mtx serialises use when the server runs >1 worker.
  std::unique_ptr<libsnark::protoboard<libff::Fr<ppT>>> ks_pb;
  pbgen::RelinBoard<libff::Fr<ppT>> ks_bd;
  std::string ks_board_sig;
  std::mutex board_mtx;
  std::function<void()> on_evict;

  void ensure_params() {
    if (params_ready) return;
    std::cerr << "[ensure_params] init for p=" << Params::p_int << "...\n";
    prg = std::make_unique<LWERandomness::PseudoRandomGenerator>();
    dg = std::make_unique<LWERandomness::DiscreteGaussian>(
        Params::width, LWE::expand, *prg);
    libsnark::public_params_init<ppT, cpT>(prg.get(), dg.get());
    params_ready = true;
    std::cerr << "[ensure_params] done\n";
  }
};

// The Galois NTT permutation (result[i] = operand[gamma(i)]) that binds the
// rotate automorphism now lives in pbgen::galois_gamma (protoboard_generator_SEAL.h),
// used by the rotate board generators. gamma is a compile-time function of the
// public Galois element (a fixed wiring, not advice).

// ---------------------------------------------------------------------------
// Inter-proof binding (ChainVerifier.h). After a proof VERIFIES, take its
// boundary ports straight out of the statement the SNARK verifier was just handed
// and give them to the ChainVerifier keyed by (op_index, limb, port). chain_report
// then walks the compiler's declared edges and requires
// producer.out == consumer.in<operand>.
//
// Observations are taken ONLY on the verified path -- a proof that failed
// verification contributes nothing, so a bad proof cannot supply one half of a
// matching pair.
//
// IN-PROCESS ONLY, AND DIAGNOSTIC ONLY. This runs inside the prover, so it says
// nothing about a dishonest server -- it catches miscompilation, port-map drift
// and prover bugs, which is worth having while developing and is not a security
// claim. The real check is the `verify` binary over the emitted proof artifacts.
//
// There is no longer an out-of-process path. It used to ship a 64-bit FNV digest
// per port over the scheduler's reply pipe, because the real values are ~128 kB a
// port; but FNV is trivially collidable and a digest is only ever a compression
// for a channel that a proper verifier does not have (it holds the statements).
// So the pipe path is gone rather than papered over: under the scheduler each
// prover writes artifacts and `verify` does the composition check afterwards,
// with the values themselves.
// ---------------------------------------------------------------------------
static ::vfhe::ChainVerifier g_chain;

void chain_summary(std::ostream &os) {
  // Silent when this process holds no declared edges. A prover server under the
  // scheduler is exactly that case -- it proves a subset and never loads the
  // edges -- and 8 of them each announcing "not checked" was pure noise that
  // buried the one report that matters.
  if (g_chain.empty()) return;
  chain_print(os, g_chain.check(), g_chain.observation_count());
}

// PER-PROOF, so thread_local: a worker thread proving op A must not see the op
// index of whatever op B another thread is on. Joins g_crs_only / g_current_crs_id
// (already thread_local) in CrsGenOnly.h / CrsDiskCache.h.
static thread_local std::uint32_t g_current_op_index = UINT32_MAX;

// Hand each boundary port of a VERIFIED proof to the chain checker, as VALUES.
// The lattice-SNARK field stores its canonical residue in `.value` (uint64 on the
// 28-bit slots, unsigned __int128 on the big ones), so both halves are recorded --
// truncating to 64 bits would make two distinct big-field residues compare equal.
template <typename FieldT>
static void observe_ports(const ::vfhe::ConnectSpec &spec,
                          const std::vector<FieldT> &stmt,
                          std::uint32_t limb_index) {
  // Without an op_index the port cannot be placed in the program, and a net keyed
  // on a wrong owner is worse than no observation at all.
  if (!spec.valid || g_current_op_index == UINT32_MAX) return;
  for (const auto &p : spec.ports) {
    if (p.offset + p.length > stmt.size()) continue;  // never read past the end
    // A port may carry a PUBLIC REWIRING (ConnectPort::perm) -- today only the
    // split key-switch's combine output, whose automorphism was moved out of the
    // R1CS so one key serves every rotation. Applying it here is what makes the
    // published value gamma(res) while the proof is about res. A perm that does not
    // cover the port is a construction bug, not something to paper over: publishing
    // the unpermuted values would silently compare the wrong bytes on the net.
    if (!p.perm.empty() && p.perm.size() != p.length) continue;
    ::vfhe::PortValues vals;
    vals.reserve(p.length * 2);
    for (std::size_t i = 0; i < p.length; ++i) {
      const std::size_t src = p.perm.empty() ? i : (std::size_t)p.perm[i];
      if (src >= p.length) return;  // malformed map: publish nothing for this board
      const auto v = stmt[p.offset + src].value;
      vals.push_back(static_cast<std::uint64_t>(v));
      vals.push_back(static_cast<std::uint64_t>(
          static_cast<unsigned __int128>(v) >> 64));
    }
    g_chain.observe(g_current_op_index, limb_index, p.name, p.dir,
                    std::move(vals), p.cls);
  }
}

// ---------------------------------------------------------------------------
// Independent-verifier proof artifacts (ProofArtifact.h)
// ---------------------------------------------------------------------------
// The digest walk above is an IN-PROCESS check: it runs inside the prover, which
// is the party it constrains, so it catches honest-prover bugs (miscompilation,
// port drift, a broken hand-off) and nothing else. Emitting an artifact is the
// other half: the proof, the statement it was proved against, and enough routing
// metadata for a SEPARATE process holding the verification keys to redo the whole
// check itself. `verify` (tools/vfhe_verify_tool.cpp) consumes the directory.
//
// Off unless HECATE_VFHE_PROOF_DIR is set, so the default run pays nothing. When
// on, expect the statements to dominate the directory: a board's statement is
// every public wire it has, which is the operand+result ciphertexts plus the
// gadgets' public advice. That cost is inherent to the construction (verification
// is linear in the statement — see the ProofArtifact.h header), not to this
// format.
static const std::string &proof_artifact_dir() {
  static const std::string dir = [] {
    const char *e = std::getenv("HECATE_VFHE_PROOF_DIR");
    std::string d = (e && *e) ? std::string(e) : std::string();
    if (!d.empty()) ::vfhe::proof_artifact_mkdirs(d);
    return d;
  }();
  return dir;
}

// Per-dispatch context an artifact needs but a prove_* function does not take as
// an argument. Set by on_trace_complete_impl once the slot is resolved, and by the
// region path; `part` is set by an RAII guard around the sub-boards an op has
// beyond its main one (the rescale producing-side binding, the multi-P pieces).
struct ProofEmitCtx {
  std::string topology_key;
  std::string slot_id;
  std::uint64_t p_int = 0;
  std::uint32_t mod_count = 0;
  std::int32_t region_id = -1;
  std::int32_t member_count = 0;
  std::string part;
};
// PER-PROOF (see g_current_op_index): the emit context names the op/level/topology
// a proof artifact is attributed to, which is meaningless shared across threads.
static thread_local ProofEmitCtx g_emit;

// Scoped override of g_emit.part, so a nested sub-board writes under its own name
// and the outer dispatch is unaffected however it exits.
struct ScopedProofPart {
  std::string saved;
  explicit ScopedProofPart(std::string p) : saved(g_emit.part) {
    g_emit.part = std::move(p);
  }
  ~ScopedProofPart() { g_emit.part = saved; }
};

template <typename FieldT, typename ProofT>
static void emit_proof_artifact(std::uint64_t p_int,
                                const ::vfhe::ConnectSpec &spec,
                                const std::vector<FieldT> &stmt,
                                std::uint32_t limb_index, const ProofT &proof) {
  const std::string &dir = proof_artifact_dir();
  if (dir.empty()) return;

  ::vfhe::ProofMeta m;
  // A planned op carries its compile-time crs_id; an UNPLANNED one (the bootstrap
  // boards that still resolve through the FNV cache) has none, and the verifier
  // has no way to find its key. Name it so the gap is visible in the directory
  // listing rather than silently absent.
  m.crs_id = ::vfhe::g_current_crs_id.empty()
                 ? ("unplanned_" + g_emit.topology_key)
                 : ::vfhe::g_current_crs_id;
  m.topology_key = g_emit.topology_key;
  m.slot_id = g_emit.slot_id;
  // crs_plan_backend(), not the raw thread-local: the region path does not go
  // through on_trace_complete, so g_crs_backend_name can be unset there, and an
  // artifact with an empty backend names a key under the wrong directory (keys are
  // backend-namespaced because psi differs per backend for the same prime).
  m.backend = ::vfhe::crs_plan_backend();
  // The prime of the field THIS proof was constructed in, passed by the prover
  // (Params::p_int), NOT g_emit.p_int -- the ambient per-op value. Most boards run
  // in their op's own field so the two agree, but the producing-side boards do not:
  // rescale-dropped is proved in the DROPPED limb's field and a key-switch P factor
  // in a special prime's field, neither of which is the op's. The verifier routes
  // on this number to pick a field, so an op-level value sends the artifact to the
  // wrong modulus -- where the key file, its fnv, and its statement size all still
  // match, and the only symptom is that the proof decrypts to noise.
  m.p_int = p_int;
  m.op_index = g_current_op_index;
  m.limb_index = limb_index;
  m.mod_count = g_emit.mod_count;
  m.region_id = g_emit.region_id;
  m.member_count = g_emit.member_count;
  m.part = g_emit.part;
  m.ports = spec;

  // (lo, hi) per element, the same encoding observe_ports digests, so a verifier
  // reproduces the digests bit-for-bit without knowing the field type.
  std::vector<std::uint64_t> lohi;
  lohi.reserve(stmt.size() * 2);
  for (const auto &f : stmt) {
    const auto v = f.value;
    lohi.push_back(static_cast<std::uint64_t>(v));
    lohi.push_back(
        static_cast<std::uint64_t>(static_cast<unsigned __int128>(v) >> 64));
  }

  // The proof is one LWE::ciphertext: two Vectors, each a std::array of ring
  // elements that hold a single integer value. No internal pointers, so raw bytes
  // round-trip — the same argument CrsDiskCache.h makes for the CRS leaves.
  if (!::vfhe::write_proof_artifact(dir, m, lohi, &proof, sizeof(ProofT)))
    std::cerr << "[LatticeZKSink] failed to write proof artifact for "
              << m.crs_id << " limb " << limb_index << "\n";
}

// HECATE_CHAIN_STMT_DIR (CHAIN_ONLY sweeps only): write the board's STATEMENT as a
// proof-less artifact (proof_bytes = 0) under the same metadata a real artifact
// carries. No SNARK is involved, so it proves nothing -- what it allows is running
// the COMPOSITION half of verification (ChainVerifier over every port of every
// board, against the plan's declared edges) over a whole capture without a single
// key: tools/chain_stmt_check. Exactly the check that cannot run in CHAIN_ONLY
// otherwise, since observations are only taken on the proved path.
template <typename FieldT>
static void chain_only_statement(std::uint64_t p_int,
                                 const ::vfhe::ConnectSpec &spec,
                                 const std::vector<FieldT> &stmt,
                                 std::uint32_t limb_index) {
  static const std::string dir = [] {
    const char *e = std::getenv("HECATE_CHAIN_STMT_DIR");
    std::string d = (e && *e) ? std::string(e) : std::string();
    if (!d.empty()) ::vfhe::proof_artifact_mkdirs(d);
    return d;
  }();
  if (dir.empty()) return;
  ::vfhe::ProofMeta m;
  m.crs_id = ::vfhe::g_current_crs_id.empty()
                 ? ("unplanned_" + g_emit.topology_key)
                 : ::vfhe::g_current_crs_id;
  m.topology_key = g_emit.topology_key;
  m.slot_id = g_emit.slot_id;
  m.backend = ::vfhe::crs_plan_backend();
  m.p_int = p_int;
  m.op_index = g_current_op_index;
  m.limb_index = limb_index;
  m.mod_count = g_emit.mod_count;
  m.region_id = g_emit.region_id;
  m.member_count = g_emit.member_count;
  m.part = g_emit.part;
  m.ports = spec;
  std::vector<std::uint64_t> lohi;
  lohi.reserve(stmt.size() * 2);
  for (const auto &f : stmt) {
    const auto v = f.value;
    lohi.push_back(static_cast<std::uint64_t>(v));
    lohi.push_back(
        static_cast<std::uint64_t>(static_cast<unsigned __int128>(v) >> 64));
  }
  if (!::vfhe::write_proof_artifact(dir, m, lohi, nullptr, 0)) {
    std::cerr << "[LatticeZKSink] failed to write statement for " << m.crs_id
              << " limb " << limb_index << "\n";
    return;
  }
  // A v3 artifact carries no port array (the verifier takes it from the key's
  // .meta), and a CHAIN_ONLY sweep has no key -- so the board's own map goes
  // beside it, in the .meta text format.
  std::ofstream pf(dir + "/" + ::vfhe::proof_artifact_filename(m) + ".ports");
  pf << "stmt_size " << spec.primary_input_size << "\n"
     << ::vfhe::connect_serialize(spec);
}

// The single post-prove hook: bind the boundary ports for the in-process check
// AND persist the artifact for the independent one. Called once a proof has been
// produced; a prove that failed contributes neither an observation nor a file.
template <typename FieldT, typename ProofT>
static void record_proof(std::uint64_t p_int,
                         const ::vfhe::ConnectSpec &spec,
                         const std::vector<FieldT> &stmt,
                         std::uint32_t limb_index, const ProofT &proof) {
  observe_ports<FieldT>(spec, stmt, limb_index);
  emit_proof_artifact<FieldT, ProofT>(p_int, spec, stmt, limb_index, proof);
}

// Should the PROVER re-check its own witness against the R1CS before proving?
//
// OFF by default, and the reason is not speed. pb.is_satisfied() is the prover
// grading its own homework: it walks every constraint checking Az o Bz = Cz on the
// witness this same process just built. That is self-attestation -- it carries no
// weight with anyone else, and a dishonest prover simply would not run it. The
// party whose check means something is the VERIFIER, and an unsatisfied witness
// yields a proof that fails verification anyway, so skipping this loses no
// soundness: it only turns "rejected at verify" into "rejected here, naming the
// constraint index" (see report_first_unsatisfied).
//
// It is not free either. The check is O(constraints) of pure host work on boards
// that run to millions of rows -- gen_board_relin alone is ~3.7M constraints -- and
// it runs on every proof.
//
// HECATE_PROVER_SELFCHECK=1 turns it back on, which is what you want while
// debugging a board: a constraint index beats a verify failure with no location.
// CHAIN_ONLY and SATISFIED_ONLY force it regardless -- validating satisfaction is
// the entire point of those two modes.
static bool prover_selfcheck() {
  static const bool on = std::getenv("HECATE_PROVER_SELFCHECK") != nullptr ||
                         std::getenv("HECATE_CHAIN_ONLY") != nullptr ||
                         std::getenv("HECATE_SATISFIED_ONLY") != nullptr;
  return on;
}

// The first constraint a witness fails, by index, with its three evaluated terms.
//
// libsnark records constraint annotations only under -DDEBUG, and a release
// libsnark's is_satisfied() returns a bare bool -- which on a board with millions
// of constraints says nothing about WHICH relation broke. The index is enough to
// place it: gen_board_relin constrains in a fixed order, so "constraint 12 of
// 3.7M" is the mod-up NTT and "the last 5%" is the bindings. The terms usually
// finish the job (a booleanity failure has b = 1 - a; a MAC failure has a large
// unstructured c).
template <typename FieldT>
static void report_first_unsatisfied(const libsnark::protoboard<FieldT> &pb) {
  const auto &cs = pb.get_constraint_system();
  std::vector<FieldT> full = pb.primary_input();
  const auto &aux = pb.auxiliary_input();
  full.insert(full.end(), aux.begin(), aux.end());
  for (std::size_t c = 0; c < cs.constraints.size(); ++c) {
    const FieldT a = cs.constraints[c].a.evaluate(full);
    const FieldT b = cs.constraints[c].b.evaluate(full);
    const FieldT d = cs.constraints[c].c.evaluate(full);
    if (a * b == d) continue;
    // The prover fields carry a plain integer `value`, not libff's bigint.
    auto sh = [](const FieldT &f) {
      return static_cast<unsigned long long>(f.value);
    };
    std::cerr << "[sat-debug] first failure at constraint " << c << " of "
              << cs.constraints.size() << " (" << (100.0 * c / cs.constraints.size())
              << "% in); terms a=" << sh(a) << " b=" << sh(b)
              << " a*b=" << sh(a * b) << " c=" << sh(d) << "\n";
    return;
  }
  std::cerr << "[sat-debug] every constraint holds -- the failure is in the "
               "input/aux SIZES, not a relation\n";
}

// ===========================================================================
// PROOF BATCHING
//
// Several traces sharing ONE key are proved TOGETHER, via
// r1cs_lattice_snark_prove_batch. The win is per-KEY work that the one-at-a-time
// path repeated per proof: the a_vec matrix A (index*n AES blocks, re-derived
// every proof because it is far too large to keep resident on the big keys) and
// the enc_qs host->device upload. Batched, both are paid once and shared by every
// trace in the batch -- 2.2x on a_vec at K=5 at relin dimensions.
//
// The board-building code is UNTOUCHED. Each prove_* still builds its protoboard
// exactly as before and then hands the tail to prove_or_defer. While a batch is
// open that call stores the WITNESS and returns "provisionally true"; the flush
// proves and verifies the whole set. Only the assignment vectors are retained
// (~96 MB at relin size) -- the protoboard's constraint system, which is the
// multi-GB part, still dies with the board at the end of each prove_*.
//
// Collectors are keyed by ProverContext ADDRESS, not by field: one relin trace
// can produce factor proofs in several prover fields, and a rescale also proves
// its producing side in the dropped prime's field. Each such context accumulates
// its own batch and is flushed separately, so a proof is never batched against a
// key that is not its own.
namespace {

// One trace whose board is built but whose proof is deferred to the flush.
//
// It carries its OWN emit context, because g_emit is per-DISPATCH and a batch
// outlives the dispatch that filled it: witnesses for one key accumulate across
// several ops and are stamped at the flush, by which time g_emit describes
// whichever op happened to be current. op_index was already saved for exactly
// this reason; the rest of the context needs it just as much, and `mod_count`
// most of all -- it is what ChainVerifier::evk_pad_split routes an evaluation-key
// observation on, so a stale one files a blueprint PADDING digit onto the net
// carrying real key material. That is a conflict on a completely honest run,
// which is how it was found (ToyRegionOnly: five relins share
// relin__Q14_28__g1, so they batch, and all five were stamped with one op's
// mod_count).
template <typename ppT>
struct DeferredWitness {
  libsnark::r1cs_primary_input<libff::Fr<ppT>> primary;
  libsnark::r1cs_auxiliary_input<libff::Fr<ppT>> aux;
  ::vfhe::ConnectSpec ports;
  std::uint32_t limb = 0;
  std::uint32_t op_index = UINT32_MAX;  // artifacts must attribute to the RIGHT op
  ProofEmitCtx emit;                    // ...and to the right level, key and part
  std::string label;                    // this proof's "[LatticeZKSink] ..." prefix
};

// Type-erased view of every collector currently open, in first-defer order.
struct BatchState {
  bool open = false;
  // Returns how many deferred proofs turned out to FAIL. The caller optimistically
  // counted each deferral as a pass (on_trace_complete_impl counts on the return
  // value, which is not known yet at defer time), so the flush reports what to
  // reclassify rather than counting again.
  std::vector<std::function<std::size_t()>> flushes;
};
inline BatchState &batch_state() {
  // PER-THREAD batch. A batch is only a grouping of witnesses that share a key, so
  // one open batch per worker is correct -- and required: with a process-wide
  // BatchState two threads would interleave witnesses into one batch and
  // batch_flush would attribute verdicts to the wrong ops.
  static thread_local BatchState s;
  return s;
}

template <typename ppT, typename cpT, typename Params>
std::map<const void *, std::vector<DeferredWitness<ppT>>> &deferred_for() {
  // PER-THREAD, paired with batch_state(): these are the witnesses of THIS
  // thread's open batch, keyed by prover context.
  static thread_local std::map<const void *, std::vector<DeferredWitness<ppT>>> m;
  return m;
}

// Prove every witness collected for `ctx` in ONE batch, then verify and record
// each individually. Returns the number that failed.
template <typename ppT, typename cpT, typename Params>
std::size_t flush_deferred(ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  auto &all = deferred_for<ppT, cpT, Params>();
  auto it = all.find(&ctx);
  if (it == all.end() || it->second.empty()) return 0;
  std::vector<DeferredWitness<ppT>> v = std::move(it->second);
  all.erase(it);
  const std::size_t K = v.size();

  std::vector<char> ok;
  std::vector<libsnark::r1cs_lattice_snark_proof<ppT, cpT, Params>> proofs;
  try {
    proofs = libsnark::r1cs_lattice_snark_prove_batch<ppT, cpT, Params>(
        *ctx.crs, K,
        [&v](std::size_t k, libsnark::r1cs_primary_input<FieldT> &p,
             libsnark::r1cs_auxiliary_input<FieldT> &a) {
          p = v[k].primary;          // kept: verify + the artifact still need it
          a = std::move(v[k].aux);   // dead once the witness map has consumed it
          return true;
        },
        &ok);
  } catch (const std::exception &e) {
    // The batched prove died (CUDA OOM at high per_gpu_servers is the observed
    // cause). K witnesses were already counted as provisional passes, so every one
    // of them has to move to the failed side or the run under-reports its coverage.
    std::cerr << "[LatticeZKSink] PROOFS LOST: batched prove threw (" << e.what()
              << ") -- " << K << " proof(s) were NOT produced\n";
    for (const auto &d : v)
      std::cout << d.label << " proof=FAIL\n";
    return K;
  }

  const std::uint32_t saved_op = g_current_op_index;
  const ProofEmitCtx saved_emit = g_emit;
  std::size_t failed = 0;
  for (std::size_t k = 0; k < K; ++k) {
    const bool good = ok[k];
    if (good) {
      // Ports and the on-disk artifact are attributed to the op that PRODUCED
      // this trace -- its index, its level, its topology key, its part -- and not
      // to whichever dispatch happened to be current at flush time. See
      // DeferredWitness::emit for what a stale mod_count does.
      g_current_op_index = v[k].op_index;
      g_emit = v[k].emit;
      record_proof<FieldT>(Params::p_int, v[k].ports, v[k].primary, v[k].limb,
                              proofs[k]);
    } else {
      ++failed;
    }
    std::cout << v[k].label << " proof=" << (good ? "OK" : "FAIL") << "\n";
  }
  g_current_op_index = saved_op;
  g_emit = saved_emit;
  return failed;
}

}  // namespace

// The shared tail of every batchable prove_*: bake/attach the key, then either
// prove now or park the witness for the open batch. `label` is the exact
// "[LatticeZKSink] ..." prefix this proof would have printed; the verdict is
// appended here so a deferred proof reports identically, just later.
template <typename ppT, typename cpT, typename Params>
static bool prove_or_defer(ProverContext<ppT, cpT, Params> &ctx,
                           libsnark::protoboard<libff::Fr<ppT>> &pb,
                           const ::vfhe::ConnectSpec &ports,
                           std::uint32_t limb_index, std::string label) {
  using FieldT = libff::Fr<ppT>;
  // Only when the key is NOT resident. ensure_crs returns immediately on a
  // populated context, but libsnark's get_constraint_system() returns BY VALUE,
  // so this line used to copy the whole R1CS (15.6M constraints on a rotate
  // board) on every proof just to have it ignored. The residency thunk is
  // registered on the first call and survives, so nothing is lost by skipping.
  if (!ctx.crs)
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &ports,
                                 &ctx.on_evict);

  // Tag every proof with its R1CS size. Each prover is a separate process, so a
  // process-global counter would only ever see its own share -- carrying the count
  // on the line lets the whole run be totalled from the logs.
  label += " constraints=" + std::to_string(pb.num_constraints());

  BatchState &bs = batch_state();
  if (bs.open) {
    auto &slot = deferred_for<ppT, cpT, Params>()[&ctx];
    if (slot.empty())  // first witness for this context: register its flush
      bs.flushes.push_back([&ctx]() { return flush_deferred<ppT, cpT, Params>(ctx); });
    DeferredWitness<ppT> d;
    d.primary = pb.primary_input();
    d.aux = pb.auxiliary_input();
    d.ports = ports;
    d.limb = limb_index;
    d.op_index = g_current_op_index;
    d.emit = g_emit;  // snapshot NOW; the flush is a different dispatch
    d.label = std::move(label);
    slot.push_back(std::move(d));
    // Provisional: the real verdict is printed and reclassified at the flush.
    return true;
  }

  auto proof = vfhe_timing::prove<ppT, cpT, Params>(*ctx.crs, pb.primary_input(),
                                                    pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, ports, pb.primary_input(), limb_index,
                          proof);
  std::cout << label << " proof=OK\n";
  return true;
}

template <typename ppT, typename cpT, typename Params>
bool prove_addition(std::uint32_t limb_index, std::uint32_t mod_count,
                    std::size_t ct_size, const std::uint8_t *buf,
                    ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();

  const std::size_t bytes_per_poly =
      kN * static_cast<std::size_t>(mod_count) * sizeof(std::uint64_t);
  const std::size_t per_operand = ct_size * bytes_per_poly;
  auto limb_ptr = [&](std::size_t region, std::size_t poly) {
    return reinterpret_cast<const std::uint64_t *>(
        buf + region * per_operand + poly * bytes_per_poly +
        static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t));
  };

  libsnark::protoboard<FieldT> pb;
  auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                ? pbgen::lattigo::gen_board_add<FieldT>(pb, kN, ct_size)
                : pbgen::seal::gen_board_add<FieldT>(pb, kN, ct_size);

  // crs_only: the constraint SHAPE is complete (pure symbolic a+b=c, no baked
  // data) — generate the CRS from it and stop, skipping the trace-buffer witness.
  // Boundary port map for this board (ConnectSpec.h): persisted into the
  // key's meta at keygen, and used on the PROVE path to digest this proof's
  // boundary ciphertexts out of its verified statement.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;  // gen-only ensure_crs throws crs_genonly_done; return is a guard
  }

  for (std::size_t p = 0; p < ct_size; ++p) {
    const std::uint64_t *a_data = limb_ptr(0, p);
    const std::uint64_t *b_data = limb_ptr(1, p);
    const std::uint64_t *c_data = limb_ptr(2, p);
    for (std::size_t i = 0; i < kN; ++i) {
      const std::size_t k = p * kN + i;
      pb.val(bd.a[k]) = FieldT(a_data[i]);
      pb.val(bd.b[k]) = FieldT(b_data[i]);
      pb.val(bd.c[k]) = FieldT(c_data[i]);
    }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] R1CS not satisfied for limb " << limb_index
              << "\n";
    // add is the simplest board there is -- a per-coefficient a+b=c with no NTT,
    // no root of unity and no decomposition. If it fails, the trace bytes and the
    // field the prover is interpreting them in disagree, and the three raw
    // residues below say which: a value >= p_int means the limb is being read in
    // the wrong prime's field, while in-range values whose sum simply differs
    // means the offsets (kN / mod_count stride) point at the wrong data.
    if (std::getenv("HECATE_ADD_DEBUG")) {
      const std::uint64_t *a0 = limb_ptr(0, 0);
      const std::uint64_t *b0 = limb_ptr(1, 0);
      const std::uint64_t *c0 = limb_ptr(2, 0);
      // Params::p_int is unsigned __int128 on the big-int fields, which has no
      // operator<<; every prime that reaches this board fits in 64 bits.
      const std::uint64_t p64 = static_cast<std::uint64_t>(Params::p_int);
      std::cerr << "[add-dbg] limb=" << limb_index << " mod_count=" << mod_count
                << " kN=" << kN << " p_int=" << p64 << "\n";
      for (std::size_t i = 0; i < 3 && i < kN; ++i)
        std::cerr << "  [" << i << "] a=" << a0[i] << " b=" << b0[i]
                  << " c=" << c0[i] << "  (a+b)%p="
                  << static_cast<std::uint64_t>(
                         (static_cast<unsigned __int128>(a0[i]) + b0[i]) % p64)
                  << (a0[i] >= p64 || b0[i] >= p64 || c0[i] >= p64
                          ? "  <-- residue >= p_int (wrong field for this limb)"
                          : "")
                  << "\n";
    }
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;

  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);

  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());

  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] limb " << limb_index
            << " prime=" << Params::p_int
            << " op=add proof=OK" << "\n";
  return true;
}

// prove_negate: pointwise per-limb negation (Lattigo MulNew(ct,-1) / SEAL
// negate). The trace is [operand ct][result ct] per NegateTraceLayout; both are
// public input (the per-op statement, exactly as prove_addition).
template <typename ppT, typename cpT, typename Params>
bool prove_negate(std::uint32_t limb_index, std::uint32_t mod_count,
                  const std::uint8_t *buf,
                  ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();

  const ::vfhe::TraceParams tp{kN, static_cast<std::size_t>(mod_count), 0};
  const ::vfhe::NegateTraceLayout L = ::vfhe::layout_negate(tp, kCtSize);
  const std::size_t bytes_per_poly =
      kN * static_cast<std::size_t>(mod_count) * sizeof(std::uint64_t);
  const std::size_t limb_off =
      static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t);
  auto limb_ptr = [&](std::size_t region_off, std::size_t poly) {
    return reinterpret_cast<const std::uint64_t *>(
        buf + region_off + poly * bytes_per_poly + limb_off);
  };

  libsnark::protoboard<FieldT> pb;
  auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                ? pbgen::lattigo::gen_board_negate<FieldT>(pb, kN, kCtSize)
                : pbgen::seal::gen_board_negate<FieldT>(pb, kN, kCtSize);

  // Boundary port map for this board (ConnectSpec.h): persisted into the
  // key's meta at keygen, and used on the PROVE path to digest this proof's
  // boundary ciphertexts out of its verified statement.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  for (std::size_t p = 0; p < kCtSize; ++p) {
    const std::uint64_t *a_data = limb_ptr(L.operand_byte_offset, p);
    const std::uint64_t *c_data = limb_ptr(L.result_byte_offset, p);
    for (std::size_t i = 0; i < kN; ++i) {
      const std::size_t k = p * kN + i;
      pb.val(bd.a[k]) = FieldT(a_data[i]);
      pb.val(bd.c[k]) = FieldT(c_data[i]);
    }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] negate R1CS not satisfied for limb "
              << limb_index << "\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;

  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);

  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] limb " << limb_index
            << " prime=" << Params::p_int
            << " op=negate proof=OK" << "\n";
  return true;
}

// prove_modswitch: limb truncation (Lattigo DropLevel / SEAL modswitch). The op
// drops the TOP `downFactor` limbs and leaves every surviving limb byte-identical,
// so per surviving prime the circuit is c = a. The trace holds only the surviving
// limbs of both sides (ModswitchTraceLayout) -- a dropped limb has no downstream
// consumer, so there is nothing about it to bind.
//
// This is a deliberately trivial circuit; see the ModswitchBoard comment for what
// it does and does not buy. The point is that modswitch stops being an executed
// ciphertext op that produces no statement at all.
template <typename ppT, typename cpT, typename Params>
bool prove_modswitch(std::uint32_t limb_index, std::uint32_t mod_count,
                     const std::uint8_t *buf,
                     ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();

  const ::vfhe::TraceParams tp{kN, static_cast<std::size_t>(mod_count), 0};
  const ::vfhe::ModswitchTraceLayout L = ::vfhe::layout_modswitch(tp, kCtSize);
  const std::size_t bytes_per_poly =
      kN * static_cast<std::size_t>(mod_count) * sizeof(std::uint64_t);
  const std::size_t limb_off =
      static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t);
  auto limb_ptr = [&](std::size_t region_off, std::size_t poly) {
    return reinterpret_cast<const std::uint64_t *>(
        buf + region_off + poly * bytes_per_poly + limb_off);
  };

  libsnark::protoboard<FieldT> pb;
  auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                ? pbgen::lattigo::gen_board_modswitch<FieldT>(pb, kN, kCtSize)
                : pbgen::seal::gen_board_modswitch<FieldT>(pb, kN, kCtSize);

  // Boundary port map for this board (ConnectSpec.h): persisted into the
  // key's meta at keygen, and used on the PROVE path to digest this proof's
  // boundary ciphertexts out of its verified statement.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  for (std::size_t p = 0; p < kCtSize; ++p) {
    const std::uint64_t *a_data = limb_ptr(L.operand_byte_offset, p);
    const std::uint64_t *c_data = limb_ptr(L.result_byte_offset, p);
    for (std::size_t i = 0; i < kN; ++i) {
      const std::size_t k = p * kN + i;
      pb.val(bd.a[k]) = FieldT(a_data[i]);
      pb.val(bd.c[k]) = FieldT(c_data[i]);
    }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] modswitch R1CS not satisfied for limb "
              << limb_index << " (a surviving limb CHANGED across the drop)\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;

  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);

  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] limb " << limb_index
            << " prime=" << Params::p_int
            << " op=modswitch constraints=" << pb.num_constraints()
            << " proof=OK\n";
  return true;
}

// prove_mulcp / prove_addcp: plaintext ops. The trace holds the ciphertext
// operand (kCtSize polys), one plaintext poly, and the ciphertext result
// (kCtSize polys) per PlainOpTraceLayout. Both operand and result are public
// input (the per-op statement, exactly as prove_addition), and the PLAINTEXT is
// public input too -- it is the circuit's public constant, so binding it as a
// primary input is what makes the proof bind the actual constant rather than
// arbitrary advice. mulcp is a pointwise multiply in the evaluation domain;
// addcp adds the plaintext to ciphertext component 0 only.
template <typename ppT, typename cpT, typename Params>
bool prove_plainop(bool is_mul_op, std::uint32_t limb_index,
                   std::uint32_t mod_count, const std::uint8_t *buf,
                   ProverContext<ppT, cpT, Params> &ctx,
                   std::size_t ct_size = kCtSize) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();

  const ::vfhe::TraceParams tp{kN, static_cast<std::size_t>(mod_count), 0};
  const ::vfhe::PlainOpTraceLayout L = ::vfhe::layout_plainop(tp, ct_size);
  const std::size_t limb_off =
      static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t);
  auto u64 = [&](std::size_t off) {
    return reinterpret_cast<const std::uint64_t *>(buf + off);
  };
  auto operand_ptr = [&](std::size_t p) {
    return u64(L.operand_byte_offset + p * L.bytes_per_poly + limb_off);
  };
  auto pt_ptr = [&]() { return u64(L.plaintext_byte_offset + limb_off); };
  auto result_ptr = [&](std::size_t p) {
    return u64(L.result_byte_offset + p * L.bytes_per_poly + limb_off);
  };

  libsnark::protoboard<FieldT> pb;
  auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                ? pbgen::lattigo::gen_board_plainop<FieldT>(pb, kN, ct_size,
                                                            is_mul_op)
                : pbgen::seal::gen_board_plainop<FieldT>(pb, kN, ct_size,
                                                         is_mul_op);

  // crs_only: constraint shape complete (pointwise; the plaintext is a public
  // input, not a baked coefficient) — generate the CRS and skip the witness.
  // Boundary port map for this board (ConnectSpec.h): persisted into the
  // key's meta at keygen, and used on the PROVE path to digest this proof's
  // boundary ciphertexts out of its verified statement.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  for (std::size_t p = 0; p < ct_size; ++p) {
    const std::uint64_t *a_data = operand_ptr(p);
    const std::uint64_t *c_data = result_ptr(p);
    for (std::size_t i = 0; i < kN; ++i) {
      pb.val(bd.a[p * kN + i]) = FieldT(a_data[i]);
      pb.val(bd.c[p * kN + i]) = FieldT(c_data[i]);
    }
  }
  const std::uint64_t *pt_data = pt_ptr();
  for (std::size_t i = 0; i < kN; ++i) pb.val(bd.pt[i]) = FieldT(pt_data[i]);

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] plainop R1CS not satisfied for limb "
              << limb_index << "\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;

  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);

  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] limb " << limb_index
            << " prime=" << Params::p_int
            << " op=" << (is_mul_op ? "mulcp" : "addcp")
            << " proof=OK\n";
  return true;
}

// prove_sub: opOut = op0 - op1, one limb. The homomorphic DFT's real/imag split
// performs this in one step and had no board; proving it as negate-then-add would
// invent an intermediate with no name anywhere else.
template <typename ppT, typename cpT, typename Params>
bool prove_sub(std::uint32_t limb_index, std::uint32_t mod_count,
               std::size_t ct_size, const std::uint8_t *buf, ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const ::vfhe::TraceParams tp{kN, static_cast<std::size_t>(mod_count), 0};
  const ::vfhe::SubTraceLayout L = ::vfhe::layout_sub(tp, ct_size);
  const std::size_t limb_off =
      static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t);
  const std::size_t bpp = L.per_operand_bytes / ct_size;
  auto poly = [&](std::size_t base, std::size_t p) {
    return reinterpret_cast<const std::uint64_t *>(buf + base + p * bpp + limb_off);
  };

  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_sub<FieldT>(pb, kN, ct_size);
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }
  for (std::size_t p = 0; p < ct_size; ++p) {
    const std::uint64_t *a = poly(L.operand0_byte_offset, p);
    const std::uint64_t *b = poly(L.operand1_byte_offset, p);
    const std::uint64_t *c = poly(L.result_byte_offset, p);
    for (std::size_t i = 0; i < kN; ++i) {
      pb.val(bd.a[p * kN + i]) = FieldT(a[i]);
      pb.val(bd.b[p * kN + i]) = FieldT(b[i]);
      pb.val(bd.c[p * kN + i]) = FieldT(c[i]);
    }
  }
  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] sub R1CS not satisfied for limb " << limb_index
              << "\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(*ctx.crs, pb.primary_input(),
                                                    pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] limb " << limb_index << " prime=" << Params::p_int
            << " op=sub proof=OK" << "\n";
  return true;
}

// prove_intt: coeff = iNTT(eval), one limb, both ct components.
//
// This is the conversion at the head of ModUp. Untraced, it was the gap between
// the ciphertext that entered the bootstrap and the integer ModUp's centered lift
// binds: the lift could commit to any value at all and no proof connected it to
// the input. psi_inv is DERIVED from this limb's own prime, so the board builds
// with no trace and crs_only works.
template <typename ppT, typename cpT, typename Params>
bool prove_intt(std::uint32_t limb_index, std::uint32_t mod_count,
                const std::uint8_t *buf, ProverContext<ppT, cpT, Params> &ctx,
                std::uint64_t prime) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const FieldT psi_inv = resolve_psi_inv(prime, FieldT::zero(), "intt", 0, kN);
  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_intt<FieldT>(pb, kN, kCtSize, psi_inv);
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }
  const ::vfhe::TraceParams tp{kN, static_cast<std::size_t>(mod_count), 0};
  const ::vfhe::InttTraceLayout L = ::vfhe::layout_intt(tp, kCtSize);
  const std::size_t limb_off =
      static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t);
  const std::size_t bpp = L.per_operand_bytes / kCtSize;
  for (std::size_t p = 0; p < kCtSize; ++p) {
    auto in = reinterpret_cast<const std::uint64_t *>(
        buf + L.operand_byte_offset + p * bpp + limb_off);
    auto out = reinterpret_cast<const std::uint64_t *>(
        buf + L.result_byte_offset + p * bpp + limb_off);
    for (std::size_t i = 0; i < kN; ++i) pb.val(bd.in[p][i]) = FieldT(in[i]);
    // GS_INTT allocates an "intt_stage" variable array for every butterfly stage
    // but the last (the last stage's outputs ARE bd.out). Those are AUXILIARY
    // variables -- nothing outside the gadget assigns them -- so without this
    // call they stay zero and every stage constraint fails. The board is then
    // unsatisfiable however exact the trace is, which is what made
    // btp_intt_00000 the lone `op=intt` failure: its capture is correct
    // (verified: operand == bitrev(NTT(result)), Lattigo's CT convention, 1/N
    // included). Every other user of these gadgets already witnesses them --
    // relin-multip-combine calls bd.pgs->generate_r1cs_witness(), rescale calls
    // mdntt->generate_r1cs_witness_from_trace -- prove_intt was the omission.
    bd.intt[p]->generate_r1cs_witness();
    // The gadget DERIVES bd.out from bd.in, so the captured result is otherwise
    // never consulted. Compare it: a divergence means the capture and the proved
    // transform disagree, and that has to be loud rather than silently settled
    // in the gadget's favour.
    for (std::size_t i = 0; i < kN; ++i) {
      if (pb.val(bd.out[p][i]) != FieldT(out[i])) {
        std::cerr << "[LatticeZKSink] intt limb " << limb_index << " comp " << p
                  << " coeff " << i << ": GS_INTT(operand) != trace result\n";
        return false;
      }
    }
  }
  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] intt R1CS not satisfied for limb " << limb_index
              << " (psi_inv convention?)\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(*ctx.crs, pb.primary_input(),
                                                    pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] limb " << limb_index << " prime=" << Params::p_int
            << " op=intt proof=OK" << "\n";
  return true;
}

// prove_modup (Phase B): the bootstrap ModUp base extension, in ONE prime field.
// ModUp lifts the bottom-limb coeff a ∈ [0,q0) to a higher prime q_i as
// lift_i = centered(a) mod q_i (centered(a) = a or a−q0, |x| < q0/2), then NTTs
// it to eval form for the downstream key-switch. We prove BOTH halves:
//   1) centered CRT lift, via RnsDigitBinding over a SHARED public bit-
//      decomposition of a:
//        producing (F_q0,  wrap=0):  value = a      = Σ bits·2^k
//        consuming (F_q_i, wrap=q0): value = lift_i = Σ bits·2^k − wrap·q0 (mod q_i)
//      A producing proof + the per-q_i consuming proofs all fill `bits` from the
//      SAME q0 coeff a (PUBLIC), pinning a single integer and its centered lift
//      (Cascudo base extension).
//   2) the forward NTT, via CT_NTT (consuming side only): eval_i = NTT(lift_i),
//      the per-stage butterfly scratch filled from the captured trace, psi (the
//      2N-th root) recovered from the last two stages — same machinery as
//      prove_rescale. This ties ModUp's eval-domain output to the proven lift.
//
// The centering decision is CONSTRAINED, not witnessed (as it now is for rescale
// and mod-down too -- see RnsDigitBinding_gadget.h: a free wrap is not "±1-prime
// slack" when each limb may pick its own). ModUp's
// wrap IS the |centered(a)| < q0/2 guarantee; leaving it free lets a prover flip
// a coefficient's sign and hand every consuming proof a matching (self-consistent
// but uncentered) lift. `strict` selects Lattigo's per-component comparison:
// false = V[0]'s `a >= q0>>1` (ring.ModUpCentered), true = V[1]'s `a > q0>>1`
// (the q0->QP lift feeding the hoisted key-switch). It changes the R1CS, so the
// two components need distinct CRS cache slots.
//
// ONE BUFFER PER MODUP (kModUpMultiMagic, TraceLayout.h): every board of one ModUp
// reads its own (component, limb) section of a shared buffer, so they share a
// sub-op and their shared bits meet on one net. `limb_index` is the factor the
// lift lands in (0 for the producing board) and is the limb the proof records,
// so each consuming board's out.<comp> IS the lifted ciphertext at that limb. A
// legacy single-section buffer (no magic) is read at offset 0.
template <typename ppT, typename cpT, typename Params>
bool prove_modup(bool producing, std::uint64_t q0, const std::uint8_t *raw,
                 ProverContext<ppT, cpT, Params> &ctx, std::uint64_t q_self,
                 bool strict, std::uint32_t limb_index = 0,
                 std::size_t bytes = 0) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const ::vfhe::TraceParams tp{kN, 1, 0};
  const ::vfhe::ModUpTraceLayout L = ::vfhe::layout_modup(tp);
  const std::uint8_t *buf = raw;
  if (!g_crs_only && raw != nullptr && bytes >= ::vfhe::kModUpMultiHeader &&
      reinterpret_cast<const std::uint64_t *>(raw)[0] == ::vfhe::kModUpMultiMagic) {
    const std::size_t n_limb =
        static_cast<std::size_t>(reinterpret_cast<const std::uint64_t *>(raw)[1]);
    const std::size_t off = ::vfhe::modup_multi_section_offset(
        n_limb, strict ? 1 : 0, limb_index, L.total_bytes);
    if (limb_index >= n_limb || off + L.total_bytes > bytes) {
      std::cerr << "[LatticeZKSink] modup: section (comp " << (strict ? 1 : 0)
                << ", limb " << limb_index << ") is outside the " << bytes
                << "-byte buffer (n_limb=" << n_limb << ")\n";
      return false;
    }
    buf = raw + off;
  }
  auto u64 = [&](std::size_t off) {
    return reinterpret_cast<const std::uint64_t *>(buf + off);
  };
  // Trace pointers stay unread until after the crs_only cut below (buf is null there).
  const std::uint64_t *operand = nullptr, *lift = nullptr, *sign = nullptr;
  if (!g_crs_only) {
    operand = u64(L.operand_byte_offset);  // a (q0 coeff)
    lift = u64(L.lift_byte_offset);        // lift_i (coeff)
    sign = u64(L.sign_byte_offset);        // centering flag
  }
  // u_bits = ceil(log2 q0): a < q0 is represented exactly (and the width IS the
  // |x| < q0/2 bound, via the wrap term selecting the centered rep).
  const std::size_t u_bits = static_cast<std::size_t>(
      64 - __builtin_clzll(q0 > 1 ? (q0 - 1) : 1ULL));
  const std::size_t stages = L.stages;

  // Consuming side: load the per-stage forward-NTT of the lift (last stage =
  // canonical eval), and recover psi (group-0 twiddle psi^1 of the last stage).
  // psi is DERIVED from q_self either way (resolve_psi); the trace recovery only
  // feeds the convention assert, so crs_only simply skips it.
  std::vector<std::vector<std::uint64_t>> ntt_stages;
  FieldT psi = FieldT::zero();
  if (producing) {
    // The producing board's NTT(a) is in F_q0 (this proof's own field, q_self);
    // no trace for it -- the witness is computed from a.
    psi = resolve_psi(q_self, FieldT::zero(), "modup", 0, kN);
    ctx.cached_psi = psi;
    ctx.psi_set = true;
  } else {
    FieldT psi_trace = FieldT::zero();
    if (!g_crs_only) {
      const std::uint64_t *ntt = u64(L.ntt_byte_offset);
      ntt_stages.resize(stages);
      for (std::size_t s = 0; s < stages; ++s)
        ntt_stages[s].assign(ntt + s * kN, ntt + (s + 1) * kN);
      if (stages >= 2) {
        FieldT X_out(ntt_stages[stages - 1][0]), Y_out(ntt_stages[stages - 1][1]),
            Y_in(ntt_stages[stages - 2][1]);
        FieldT den = Y_in + Y_in;
        if (den != FieldT::zero()) psi_trace = (X_out - Y_out) * den.inverse();
      }
    }
    // psi is the 2N-th root of the CONSUMING field q_self (= this proof's prime),
    // derived from params; q0 is only the source prime for the lift.
    psi = resolve_psi(q_self, psi_trace, "modup", 0, kN);
    ctx.cached_psi = psi;
    ctx.psi_set = true;
  }

  // ModUp is Lattigo-only (bootstrap base extension). The board (RnsDigitBinding +
  // consuming-side CT_NTT) is compile-time-derived from N, q0, psi and `strict`.
  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_modup<FieldT>(pb, kN, producing, q0, psi,
                                                    strict);
  // Boundary ports (ConnectSpec.h): producing publishes the shared q0 coefficient
  // it was handed, consuming publishes the eval-domain lift the key-switch takes.
  // Without these the bootstrap boards reached ChainVerifier with nothing to say.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);

  // crs_only: the board is fully determined by (N, producing, q0, psi, strict) —
  // q0 is the catalog's 60-bit bottom prime, psi is derived from q_self — so the
  // shape is complete with no trace. Generate the CRS and stop before the witness.
  if (g_crs_only) {
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  const std::uint64_t *value_data = producing ? operand : lift;
  for (std::size_t j = 0; j < kN; ++j) pb.val(bd.val[j]) = FieldT(value_data[j]);
  // Fills the shared public bits from a AND, on the consuming side, the centering
  // wrap + its comparison witness. The wrap is no longer taken from the trace: the
  // board now CONSTRAINS wrap[j] == [a_j >= (q0>>1) + strict], so a prover cannot
  // flip a coefficient's centering and supply a matching uncentered lift. The
  // captured `sign` is kept only as a capture-faithfulness cross-check.
  bd.bind->assign_bits_from_shared(operand);  // shared public bits from a
  if (!producing) {
    std::size_t sign_mismatch = 0;
    for (std::size_t j = 0; j < kN; ++j) {
      const bool w = (pb.val(bd.bind->wrap[j]) != FieldT::zero());
      if (w != (sign[j] != 0)) ++sign_mismatch;
    }
    if (sign_mismatch) {
      // The constrained wrap disagrees with what the engine actually did. Either
      // the capture is unfaithful or `strict` is wrong for this component — both
      // are bugs that must not be papered over by trusting the trace.
      std::cerr << "[LatticeZKSink] modup centering mismatch: " << sign_mismatch
                << "/" << kN << " coefficients disagree with the captured sign"
                << " (strict=" << (strict ? 1 : 0) << ", q0=" << q0 << ")\n";
      return false;
    }
    for (std::size_t j = 0; j < kN; ++j)
      pb.val(bd.eval[j]) = FieldT(ntt_stages[stages - 1][j]);
    bd.ntt_gadget->generate_r1cs_witness_from_trace(ntt_stages);
  } else {
    bd.ntt_gadget->generate_r1cs_witness();
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] modup R1CS not satisfied ("
              << (producing ? "producing" : "consuming") << ")\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                       [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] modup "
            << (producing ? "producing(q0)" : "consuming")
            << " prime=" << Params::p_int << " proof=OK\n";
  return true;
}

// prove_lineartransform (CoeffsToSlots / SlotsToCoeffs DFT matrix): proves the
// plaintext-weighted accumulate out = Σ_k in_k · w_k (LinearTransform_gadget) in
// ONE prime field, for one matrix step. `in_k` are the (rotated) operands, `w_k`
// the PUBLIC plaintext diagonals (baked into the constraints ⇒ the CRS is
// specific to this matrix step's diagonals; cached by step_key), `out` the
// result — all eval-domain, both ct components. `aux_packed` carries
// (step_key << 16 | k_diagonals). This proves the linear-algebra accumulate; the
// in_k ← rotate(operand) binding is the existing rotate/key-switch gadget's job.
template <typename ppT, typename cpT, typename Params>
bool prove_lineartransform(std::uint32_t limb_index, std::uint64_t aux_packed,
                           const std::uint8_t *buf,
                           ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const std::size_t K = static_cast<std::size_t>(aux_packed & 0xFFFFu);
  const ::vfhe::TraceParams tp{kN, 1, 0};
  const ::vfhe::LinTransTraceLayout L =
      ::vfhe::layout_lineartransform(tp, K, kCtSize);
  auto u64 = [&](std::size_t off) {
    return reinterpret_cast<const std::uint64_t *>(buf + off);
  };
  auto in_ptr = [&](std::size_t k, std::size_t c) {
    return u64(L.in_byte_offset) + (k * kCtSize + c) * kN;
  };
  auto w_ptr = [&](std::size_t k) { return u64(L.w_byte_offset) + k * kN; };
  auto out_ptr = [&](std::size_t c) { return u64(L.out_byte_offset) + c * kN; };

  // Public plaintext DFT diagonals w[K][N] (baked into the constraint coefficients
  // ⇒ the CRS is specific to this matrix step). They are DATA-INDEPENDENT, so Part B
  // promotes them to the compile-time public-constants manifest. Trace-free path
  // (crs_only): load w from the manifest. Prove path: read w from the trace, and —
  // opt-in — capture it (HECATE_PUBCONST_WRITE) and/or assert manifest==trace
  // (HECATE_CRS_PUBCONST guard). Identical w ⇒ identical fnv, whichever source.
  const std::uint32_t step_key = static_cast<std::uint32_t>(aux_packed >> 16);
  const std::string field = std::to_string((unsigned long long)Params::p_int);
  const std::string pkey = ::vfhe::pubconst_key("lineartransform", field, step_key,
                                                static_cast<std::uint32_t>(K));
  // The diagonals are a public INPUT now, not a constraint coefficient, so the
  // R1CS -- hence the CRS -- no longer depends on them. crs_only therefore needs
  // nothing from the public-constants manifest for this family: K (from the
  // topology key) is the whole shape. That used to be the one hard reason the
  // manifest had to exist before key generation.
  std::vector<std::vector<FieldT>> w(K, std::vector<FieldT>(kN));
  if (g_crs_only) {
    libsnark::protoboard<FieldT> pb0;
    auto bd0 = pbgen::lattigo::gen_board_lineartransform<FieldT>(pb0, kN, kCtSize, K);
    const ::vfhe::ConnectSpec p0 =
        pbgen::add_connect<FieldT>(pb0, bd0, kN, g_emit.topology_key);
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb0.get_constraint_system(); }, &p0);
    return true;
  }
  {
    for (std::size_t k = 0; k < K; ++k) {
      const std::uint64_t *wk = w_ptr(k);
      for (std::size_t m = 0; m < kN; ++m) w[k][m] = FieldT(wk[m]);
    }
    if (const char *wd = ::vfhe::pubconst_write_dir()) {  // data-independent capture
      std::vector<std::uint64_t> flat(K * kN);
      for (std::size_t k = 0; k < K; ++k)
        std::memcpy(flat.data() + k * kN, w_ptr(k), kN * sizeof(std::uint64_t));
      if (!pubconst_capture(wd, pkey, ::vfhe::PubConstKind::LinTransDiagonals,
                            static_cast<std::uint32_t>(K), kN, flat.data(),
                            "manifest diagonals != trace"))
        return false;
    }
    // The diagonals are a public INPUT, so no key binds them: the CRS is one
    // blueprint per K and every matrix step's board is the same R1CS. That is what
    // collapsed 804 keys into a handful, and it is also why NOTHING in this proof
    // says which decoding matrix was applied. The manifest -- written from the
    // PARAMETERS by EmitLinTransDiagonals, never from a trace -- is the authority,
    // and comparing against it here is what keeps the trace honest.
    //
    // REQUIRED, not a transition guard, whenever the keys come from the plan.
    // crs_plan_dir() is the untrusted-prover regime: keys are pre-generated by a
    // setup the prover does not control, and every claim rests on the artifact set
    // matching that plan. In exactly that regime, leaving the comparison to whether
    // an env var happened to be exported meant a prover could substitute its own
    // DFT matrix, compute honestly with it, and pass every per-proof, composition
    // and endpoint check -- the bootstrap's decoding matrix is not something a
    // deployment should be able to skip checking by forgetting a variable.
    // (Without a plan dir the prover generates its own keys anyway, so there is no
    // claim to protect and the manifest stays optional.)
    const char *rd = ::vfhe::pubconst_read_dir();
    if (!rd && ::vfhe::crs_plan_dir()) {
      std::cerr << "[LatticeZKSink] FATAL " << pkey
                << ": planned keys are in use but no public-constants manifest is "
                   "readable (set HECATE_CRS_PUBCONST). The DFT diagonals are a "
                   "public input no CRS binds, so without the manifest nothing "
                   "pins them.\n";
      return false;
    }
    if (rd) {
      ::vfhe::PubConstEntry e;
      if (!::vfhe::pubconst_read(rd, g_crs_backend_name, pkey, e)) {
        // A MISSING entry used to pass silently, which is the same hole as a
        // missing manifest, one step finer: the family is pinned except for the
        // steps whose record nobody wrote.
        if (::vfhe::crs_plan_dir()) {
          std::cerr << "[LatticeZKSink] FATAL no public-constants entry for "
                    << pkey << " -- its diagonals would be unpinned\n";
          return false;
        }
      } else {
        bool ok = (e.count == K && e.N == kN);
        for (std::size_t k = 0; ok && k < K; ++k)
          for (std::size_t m = 0; m < kN; ++m)
            if (e.data[k * kN + m] != w_ptr(k)[m]) { ok = false; break; }
        if (!ok) {
          std::cerr << "[LatticeZKSink] FATAL pubconst mismatch for " << pkey
                    << " (manifest diagonals != trace)\n";
          return false;
        }
      }
    }
  }
  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_lineartransform<FieldT>(pb, kN, kCtSize, K);
  // Every port here is a real hand-off: in[k] is baby rotation k's output and
  // out is what the giant-step key-switch consumes. The diagonals ride along as a
  // GLOBAL constant keyed by the topology key -- see add_connect.
  const ::vfhe::ConnectSpec _ports =
      pbgen::add_connect<FieldT>(pb, bd, kN, g_emit.topology_key);

  // The diagonals are now part of the STATEMENT, so they must be assigned like any
  // other public input rather than living in the constraint coefficients.
  for (std::size_t k = 0; k < K; ++k)
    for (std::size_t m = 0; m < kN; ++m) pb.val(bd.w[k][m]) = w[k][m];

  for (std::size_t k = 0; k < K; ++k)
    for (std::size_t c = 0; c < kCtSize; ++c) {
      const std::uint64_t *p = in_ptr(k, c);
      for (std::size_t m = 0; m < kN; ++m)
        pb.val(bd.in[k][c * kN + m]) = FieldT(p[m]);
    }
  for (std::size_t c = 0; c < kCtSize; ++c) {
    const std::uint64_t *p = out_ptr(c);
    for (std::size_t m = 0; m < kN; ++m) pb.val(bd.out[c * kN + m]) = FieldT(p[m]);
  }
  bd.g->generate_r1cs_witness();  // prod = in * w (witness, not statement)

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] lineartransform R1CS not satisfied (limb "
              << limb_index << ", K=" << K << ")\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                       [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] lineartransform limb " << limb_index
            << " prime=" << Params::p_int << " K=" << K
            << " proof=OK\n";
  return true;
}

// prove_permaccum (CoeffsToSlots / SlotsToCoeffs DFT matrix, giant-step glue):
// proves the permuted accumulate out_c[m] = Σ_g in_g_c[idx_g[m]]
// (PermuteAccumulate_gadget) in ONE prime field, for one matrix step. `in_g` are
// the giant-step rotate inputs (cQP_g, both ct components), `idx_g` the PUBLIC
// automorphism index maps (baked into the gadget's variable indexing ⇒ the CRS is
// specific to this matrix step's permutation set; cached by step_key), `out` the
// accumulated step output — all eval-domain. `aux_packed` carries
// (step_key << 16 | n_giant). This proves the giant-step permutation+accumulate;
// the in_g ← KS(tmp1_g)+tmp0_g binding is the rotate/key-switch gadget's job and
// the inner sums feeding tmp are the LinearTransform gadget's — together they
// prove the full BSGS linear transform, chaining through in_g.
template <typename ppT, typename cpT, typename Params>
bool prove_permaccum(std::uint32_t limb_index, std::uint64_t aux_packed,
                     const std::uint8_t *buf,
                     ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const std::size_t G = static_cast<std::size_t>(aux_packed & 0xFFFFu);
  const ::vfhe::TraceParams tp{kN, 1, 0};
  const ::vfhe::PermAccumTraceLayout L = ::vfhe::layout_permaccum(tp, G, kCtSize);
  auto u64 = [&](std::size_t off) {
    return reinterpret_cast<const std::uint64_t *>(buf + off);
  };
  auto in_ptr = [&](std::size_t g, std::size_t c) {
    return u64(L.in_byte_offset) + (g * kCtSize + c) * kN;
  };
  auto idx_ptr = [&](std::size_t g) { return u64(L.idx_byte_offset) + g * kN; };
  auto out_ptr = [&](std::size_t c) { return u64(L.out_byte_offset) + c * kN; };

  // Public automorphism index maps idx[G][N] (baked into the gadget's variable
  // selection ⇒ the CRS is specific to this step's permutation set). They are
  // DATA-INDEPENDENT (a function of the giant-step Galois elements + N), so Part B
  // promotes them to the compile-time public-constants manifest. Trace-free path
  // (crs_only): load idx from the manifest. Prove path: read idx from the trace,
  // and — opt-in — capture it (HECATE_PUBCONST_WRITE) and/or assert manifest==trace
  // (HECATE_CRS_PUBCONST guard). (idx is stored directly; deriving it from captured
  // Galois elements via pbgen::galois_gamma is a further refinement once the runtime
  // emits the giant-step Galois elements.)
  const std::uint32_t step_key = static_cast<std::uint32_t>(aux_packed >> 16);
  const std::string field = std::to_string((unsigned long long)Params::p_int);
  const std::string pkey = ::vfhe::pubconst_key("permaccum", field, step_key,
                                                static_cast<std::uint32_t>(G));
  std::vector<std::vector<std::size_t>> idx(G, std::vector<std::size_t>(kN));
  if (g_crs_only) {
    ::vfhe::PubConstEntry e;
    const char *rd = ::vfhe::pubconst_read_dir();
    if (!rd || !::vfhe::pubconst_read(rd, g_crs_backend_name, pkey, e) ||
        e.count != G || e.N != kN) {
      std::cerr << "[LatticeZKSink] permaccum crs_only needs a public-constants"
                   " manifest entry for " << pkey << " (set HECATE_CRS_PUBCONST)\n";
      return false;
    }
    for (std::size_t g = 0; g < G; ++g)
      for (std::size_t m = 0; m < kN; ++m)
        idx[g][m] = static_cast<std::size_t>(e.data[g * kN + m]) % kN;
  } else {
    for (std::size_t g = 0; g < G; ++g) {
      const std::uint64_t *ig = idx_ptr(g);
      for (std::size_t m = 0; m < kN; ++m)
        idx[g][m] = static_cast<std::size_t>(ig[m]) % kN;
    }
    if (const char *wd = ::vfhe::pubconst_write_dir()) {  // data-independent capture
      std::vector<std::uint64_t> flat(G * kN);
      for (std::size_t g = 0; g < G; ++g)
        std::memcpy(flat.data() + g * kN, idx_ptr(g), kN * sizeof(std::uint64_t));
      if (!pubconst_capture(wd, pkey, ::vfhe::PubConstKind::PermAccumIdx,
                            static_cast<std::uint32_t>(G), kN, flat.data(),
                            "manifest idx != trace"))
        return false;
    }
    // REQUIRED under planned keys, for the same reason as the lintrans diagonals
    // above -- with one difference worth stating, because it is the reason this
    // used to look safe enough to leave optional: idx IS baked into the R1CS here,
    // so a substituted permutation changes crs_hash_cs and ensure_crs aborts on the
    // fnv assertion. That makes a swap fail CLOSED, but it does so by accident of
    // the key layout rather than by anyone checking, and it says nothing when the
    // key has not been generated yet. Comparing against the parameter-side manifest
    // (EmitPermAccumIdx) is the check that actually states the claim.
    const char *rd = ::vfhe::pubconst_read_dir();
    if (!rd && ::vfhe::crs_plan_dir()) {
      std::cerr << "[LatticeZKSink] FATAL " << pkey
                << ": planned keys are in use but no public-constants manifest is "
                   "readable (set HECATE_CRS_PUBCONST)\n";
      return false;
    }
    if (rd) {
      ::vfhe::PubConstEntry e;
      if (!::vfhe::pubconst_read(rd, g_crs_backend_name, pkey, e)) {
        if (::vfhe::crs_plan_dir()) {
          std::cerr << "[LatticeZKSink] FATAL no public-constants entry for "
                    << pkey << " -- its automorphism index map would be unpinned\n";
          return false;
        }
      } else {
        bool ok = (e.count == G && e.N == kN);
        for (std::size_t g = 0; ok && g < G; ++g)
          for (std::size_t m = 0; m < kN; ++m)
            if (static_cast<std::size_t>(e.data[g * kN + m]) % kN != idx[g][m]) { ok = false; break; }
        if (!ok) {
          std::cerr << "[LatticeZKSink] FATAL pubconst mismatch for " << pkey
                    << " (manifest idx != trace)\n";
          return false;
        }
      }
    }
  }
  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_permaccum<FieldT>(pb, kN, kCtSize, G, idx);
  // in[g] is giant step g's key-switch output; out is the matrix step's
  // accumulated result, which the per-step rescale then reads.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);

  // crs_only: idx came from the manifest, so the constraint shape is complete with
  // no trace. Generate the CRS and stop before the trace witness.
  if (g_crs_only) {
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  for (std::size_t gi = 0; gi < G; ++gi)
    for (std::size_t c = 0; c < kCtSize; ++c) {
      const std::uint64_t *p = in_ptr(gi, c);
      for (std::size_t m = 0; m < kN; ++m)
        pb.val(bd.in[gi][c * kN + m]) = FieldT(p[m]);
    }
  for (std::size_t c = 0; c < kCtSize; ++c) {
    const std::uint64_t *p = out_ptr(c);
    for (std::size_t m = 0; m < kN; ++m) pb.val(bd.out[c * kN + m]) = FieldT(p[m]);
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] permaccum R1CS not satisfied (limb "
              << limb_index << ", G=" << G << ")\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                       [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] permaccum limb " << limb_index
            << " prime=" << Params::p_int << " G=" << G
            << " proof=OK\n";
  return true;
}

// Minimal 256-bit unsigned for the multi-P CRT witness: X = CRT of up to nP
// residues (~61 bits each) is ~nP·61 bits — 244 bits at nP=4, exceeding __int128.
// Only the host-side ops the Garner reconstruction needs (the R1CS is unchanged).
struct u256 {
  std::uint64_t w[4]{};
  static u256 from_u64(std::uint64_t v) { u256 r; r.w[0] = v; return r; }
  void add(const u256 &a) {
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; ++i) {
      unsigned __int128 s = (unsigned __int128)w[i] + a.w[i] + c;
      w[i] = (std::uint64_t)s; c = s >> 64;
    }
  }
  void mul_u64(std::uint64_t m) {
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; ++i) {
      unsigned __int128 p = (unsigned __int128)w[i] * m + c;
      w[i] = (std::uint64_t)p; c = p >> 64;
    }
  }
  void sub(const u256 &a) {  // this -= a (assumes this >= a)
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
      unsigned __int128 d = (unsigned __int128)w[i] - a.w[i] - borrow;
      w[i] = (std::uint64_t)d;
      borrow = (d >> 64) & 1;
    }
  }
  std::uint64_t mod_u64(std::uint64_t m) const {
    unsigned __int128 r = 0;
    for (int i = 3; i >= 0; --i)
      r = (unsigned __int128)(((r << 64) | w[i]) % m);
    return (std::uint64_t)r;
  }
  bool bit(std::size_t b) const { return (w[b >> 6] >> (b & 63)) & 1ULL; }
  std::size_t bitlen() const {
    for (int i = 3; i >= 0; --i)
      if (w[i]) return (std::size_t)(i * 64 + (64 - __builtin_clzll(w[i])));
    return 0;
  }
  u256 shr1() const {
    u256 r = *this; std::uint64_t carry = 0;
    for (int i = 3; i >= 0; --i) {
      std::uint64_t nc = r.w[i] & 1ULL;
      r.w[i] = (r.w[i] >> 1) | (carry << 63); carry = nc;
    }
    return r;
  }
  static u256 product(const std::uint64_t *vals, std::size_t n) {
    u256 r = from_u64(1);
    for (std::size_t i = 0; i < n; ++i) r.mul_u64(vals[i]);
    return r;
  }
};

// THE CENTERING OFFSET OF A KEY-SWITCH DIGIT GROUP -- the constant the digit
// integer is shifted by before its CRT, D = CRT(c + off) and c == D - off (mod q):
// a residue wraps to its negative representative iff c >= grp - off.
//
// It must be LATTIGO'S cutoff, or the honest digit is unprovable. Lattigo's
// DecomposeAndSplit centres a multi-prime group through the exact base extension
// (adds grp>>1, wraps iff c >= ceil(grp/2)), so off = floor(grp/2) = grp.shr1().
// A SINGLE-prime group (the ragged last group whenever L % nP == 1) takes its
// copy path instead, `if coeff >= Q>>1 { negate }`: it wraps at floor(q/2), one
// value EARLIER, so off must be ceil(q/2) = q - floor(q/2). Using floor there left
// c == q>>1 unprovable -- ~N/2^31 per digit polynomial at a 28-bit prime
// (measured by the wrap probe against the fork, scratchpad triage/). Soundness is
// unchanged: either offset pins one integer per coefficient, bounded by grp.
inline u256 digit_group_offset(const u256 &grp, std::size_t group_primes) {
  const u256 half = grp.shr1();
  if (group_primes != 1) return half;
  u256 ceil = grp;
  ceil.sub(half);
  return ceil;
}

// prove_relin_multip — one RNS factor of a MULTI-special-prime (nP>=2) key-switch
// (the bootstrap CoeffsToSlots giant-step / baby-step rotate + ÷P mod-down, which
// the single-P prove_relin cannot model because of the GROUPED RNS decomposition).
// This is the validated multi-P key-switch engine (tools/mac_multip_test.cpp,
// verify=PASS end-to-end on real data) promoted to a DISPATCHED per-factor prover
// in the factor's own field F_q (each catalog prime → its own ppT via VFHE_BIND).
// Per factor fi it proves, on REAL captured data:
//   - MAC: prod[k] = Σ_{i<d} NTT_psi(modup_coeff[fi][i]) · evk[i][k]  (CT_NTT +
//     KeyswitchMAC over d grouped digits).
//   - mod-up binding (all factors): modup_coeff[fi][i] + grp_i/2 = Σ dbits·2^b,
//     dbits = the shared digit integer (CRT over the digit's in-group Q-primes).
//   - Q factors: mod-down ÷P — divround = Σ Xbits·2^b − PHalf (X = CRT of the nP
//     advice residues, shared bits), ks = (prod − NTT(divround))·P^-1, and the
//     Lattigo output automorphism result[s] = c_in[idx[s]] + ks[idx[s]].
//   - P factors: advice tie — GS_INTT(prod) = advice (producing) + advice =
//     Σ Xbits·2^b − PHalf (consuming, ties the shared X bits to the public advice).
// `raw` is the self-describing dump: header [N,L,nP,d, Q[L], P[nP]] then the
// layout_relin_multip buffer then idx[N]. The big-field X<P / digit<grp range
// proofs (the only bindings no small field can host) are
// prove_relin_multip_range_x / _digit, one manifest line and one key each.
template <class ppT, class cpT, class Params>
bool prove_relin_multip(std::uint32_t fi, const std::uint8_t *raw,
                        const MpShape &shape, const std::uint64_t *idx,
                        ProverContext<ppT, cpT, Params> &ctx,
                        std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  // Shape (N, L, nP, d, Q[], P[]) and the output automorphism `idx` both come from
  // the caller: the trace header/tail on the prove path, the public-constants
  // manifest on crs_only.
  const std::size_t N = shape.N, L = shape.L, nP = shape.nP, d = shape.k;
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4 + L + nP) * 8;
  auto g = ::vfhe::layout_relin_multip(N, L, nP, d, 2);
  const std::size_t st = g.stages, F = L + nP, ctOut = 2;
  const std::uint64_t qfi = shape.prime(fi);  // this factor's prime (Q[fi] or P[fi-L])
  const std::uint64_t *mc = nullptr, *mn = nullptr, *ev = nullptr, *pr = nullptr,
                      *dvr = nullptr, *cinp = nullptr, *resp = nullptr,
                      *advp = nullptr;
  if (!g_crs_only) {
    mc = reinterpret_cast<const std::uint64_t *>(buf + g.modup_coeff_byte_offset);
    mn = reinterpret_cast<const std::uint64_t *>(buf + g.modup_ntt_byte_offset);
    ev = reinterpret_cast<const std::uint64_t *>(buf + g.evk_byte_offset);
    pr = reinterpret_cast<const std::uint64_t *>(buf + g.prod_byte_offset);
    dvr = reinterpret_cast<const std::uint64_t *>(buf + g.md_divround_byte_offset);
    cinp = reinterpret_cast<const std::uint64_t *>(buf + g.c_in_byte_offset);
    resp = reinterpret_cast<const std::uint64_t *>(buf + g.result_byte_offset);
    advp = reinterpret_cast<const std::uint64_t *>(buf + g.md_advice_byte_offset);
  }
  auto coeffPtr = [&](std::size_t i) { return mc + (fi * d + i) * N; };
  auto nttPtr = [&](std::size_t i) { return mn + (fi * d + i) * st * N; };
  auto evkPtr = [&](std::size_t i, std::size_t k) { return ev + ((i * ctOut + k) * F + fi) * N; };
  auto prodPtr = [&](std::size_t k) { return pr + (k * F + fi) * N; };

  const bool isQ = fi < L;
  const std::vector<std::uint64_t> &Pp = shape.P;
  const u256 P = u256::product(Pp.data(), nP);   // ~nP·61 bits (244 at nP=4)
  const u256 PHalf = P.shr1();
  const std::size_t B = P.bitlen();
  FieldT two = FieldT::one() + FieldT::one();
  std::vector<FieldT> pow2(B);
  pow2[0] = FieldT::one();
  for (std::size_t b = 1; b < B; ++b) pow2[b] = pow2[b - 1] * two;
  const FieldT PHalf_q = FieldT((unsigned long)PHalf.mod_u64(qfi));
  // invP only meaningful for Q factors (for a P factor qfi | P ⇒ P mod qfi == 0).
  const FieldT invP_q =
      isQ ? FieldT((unsigned long)P.mod_u64(qfi)).inverse() : FieldT::zero();
  auto modinv = [](std::uint64_t a, std::uint64_t m) {
    long long t=0,nt=1,r=m,nr=a%m; while(nr){long long q=r/nr,tmp=t-q*nt;t=nt;nt=tmp;tmp=r-q*nr;r=nr;nr=tmp;} if(t<0)t+=m; return (std::uint64_t)t;
  };
  // Garner CRT of the nP advice residues (centred by +PHalf) → X ∈ [0,P), as u256.
  auto Xval = [&](std::size_t k, std::size_t s) -> u256 {
    std::uint64_t a0 = (PHalf.mod_u64(Pp[0]) + advp[(k*nP+0)*N+s]) % Pp[0];
    u256 x = u256::from_u64(a0), m = u256::from_u64(Pp[0]);
    for (std::size_t v = 1; v < nP; ++v) {
      std::uint64_t av = (PHalf.mod_u64(Pp[v]) + advp[(k*nP+v)*N+s]) % Pp[v];
      std::uint64_t mmod = m.mod_u64(Pp[v]), xmod = x.mod_u64(Pp[v]);
      std::uint64_t diff = (av + Pp[v] - xmod) % Pp[v];
      std::uint64_t t = (std::uint64_t)(((unsigned __int128)diff * modinv(mmod, Pp[v])) % Pp[v]);
      u256 mt = m; mt.mul_u64(t); x.add(mt);
      m.mul_u64(Pp[v]);
    }
    return x;
  };

  const std::vector<std::uint64_t> &Qp = shape.Q;
  std::vector<u256> grp(d), grpHalf(d);
  std::vector<std::size_t> Bd(d);
  std::vector<std::vector<FieldT>> pow2d(d);
  std::vector<FieldT> grpHalf_q(d);
  for (std::size_t i = 0; i < d; ++i) {
    std::size_t lo = i*nP, hi = (i+1)*nP < L ? (i+1)*nP : L;
    grp[i] = u256::product(Qp.data() + lo, hi - lo);
    grpHalf[i] = digit_group_offset(grp[i], hi - lo);
    Bd[i] = grp[i].bitlen();
    pow2d[i].resize(Bd[i]); pow2d[i][0]=FieldT::one();
    for (std::size_t b2=1;b2<Bd[i];++b2) pow2d[i][b2]=pow2d[i][b2-1]*two;
    grpHalf_q[i] = FieldT((unsigned long)grpHalf[i].mod_u64(qfi));
  }
  auto Dval = [&](std::size_t i, std::size_t s) -> u256 {  // digit_i[s]
    const std::size_t g0 = i*nP;
    std::uint64_t a0 = (grpHalf[i].mod_u64(Qp[g0]) + mc[(g0*d+i)*N+s]) % Qp[g0];
    u256 x = u256::from_u64(a0), m = u256::from_u64(Qp[g0]);
    for (std::size_t v = 1; v < nP && g0+v < L; ++v) {
      std::uint64_t qv = Qp[g0+v];
      std::uint64_t av = (grpHalf[i].mod_u64(qv) + mc[((g0+v)*d+i)*N+s]) % qv;
      std::uint64_t mmod = m.mod_u64(qv), xmod = x.mod_u64(qv);
      std::uint64_t diff = (av + qv - xmod) % qv;
      std::uint64_t t = (std::uint64_t)(((unsigned __int128)diff * modinv(mmod, qv)) % qv);
      u256 mt = m; mt.mul_u64(t); x.add(mt);
      m.mul_u64(qv);
    }
    return x;
  };

  // psi DERIVED from this factor's prime qfi; asserted against digit-0's last two
  // NTT stages (X_out - Y_out = 2*Y_in*psi) when a trace is present.
  FieldT psi_trace = FieldT::zero();
  if (!g_crs_only) {
    auto stage = [&](std::size_t i, std::size_t s) { return nttPtr(i) + s * N; };
    FieldT Xo(stage(0, st - 1)[0]), Yo(stage(0, st - 1)[1]), Yi(stage(0, st - 2)[1]);
    FieldT den = Yi + Yi;
    if (den != FieldT::zero()) psi_trace = (Xo - Yo) * den.inverse();
  }
  const FieldT psi = resolve_psi(qfi, psi_trace, "relin_multip", fi, N);
  ctx.cached_psi = psi;
  ctx.psi_set = true;

  // Multi-P key-switch board for this factor (compile-time-derived from the digit
  // count d, the per-digit group primes, the P-integer constants, psi, and the
  // Lattigo output automorphism idx). Gadgets used (CT_NTT/KeyswitchMAC/GS_INTT)
  // store arrays by value ⇒ safe in the moved-by-value board.
  libsnark::protoboard<FieldT> pb;
  // Which digit this factor is native to. Q factor fi sits in digit fi/nP, where
  // the base extension is the identity and the digit IS the switched polynomial's
  // limb; a P factor is in no group and has no diagonal.
  const int diag_digit = (isQ && fi < L) ? static_cast<int>(fi / nP) : -1;
  auto bd = pbgen::lattigo::gen_board_relin_multip<FieldT>(
      pb, N, d, ctOut, isQ, B, pow2, PHalf_q, invP_q, psi, Bd, pow2d, grpHalf_q,
      idx, diag_digit);
  // M_k boundary ports: the input ciphertext and the key-switched result.
  // Digits and evk are deliberately absent -- see the family note in
  // protoboard_generator_Lattigo.h.
  //
  // The topology key is the evk net's KEY IDENTITY (PortClass::Global): it fixes
  // the digit count, the P count, the Galois element and the RNS factor, i.e.
  // exactly which slice of which published key this board reads. Every proof that
  // reads that slice therefore lands on one net and must agree. It comes from the
  // dispatch context rather than the board because the board is shape-only -- one
  // R1CS serves every key of that shape, which is the whole reason evk is a public
  // input and not baked into the CRS.
  const ::vfhe::ConnectSpec _ports =
      pbgen::add_connect<FieldT>(pb, bd, N, g_emit.topology_key);

  // crs_only: shape primes + idx + psi are all in hand, so the constraint shape is
  // complete. Generate the CRS and stop before the trace witness.
  if (g_crs_only) {
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  // witness
  for (std::size_t k = 0; k < ctOut; ++k)
    for (std::size_t s = 0; s < N; ++s) {
      u256 X = Xval(k, s);
      for (std::size_t b = 0; b < B; ++b)
        pb.val(bd.xbits[k][s][b]) = X.bit(b) ? FieldT::one() : FieldT::zero();
    }
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t s = 0; s < N; ++s) pb.val(bd.modup_in[i][s]) = FieldT(coeffPtr(i)[s]);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t s = 0; s < N; ++s) {
      u256 D = Dval(i, s);
      for (std::size_t b = 0; b < Bd[i]; ++b)
        pb.val(bd.dbits[i][s][b]) = D.bit(b) ? FieldT::one() : FieldT::zero();
    }
  for (std::size_t k = 0; k < ctOut; ++k)
    for (std::size_t s = 0; s < N; ++s) pb.val(bd.prod_arr[k][s]) = FieldT(prodPtr(k)[s]);
  auto stage_vec = [&](std::size_t i) {
    std::vector<std::vector<std::uint64_t>> v(st);
    for (std::size_t s = 0; s < st; ++s) v[s].assign(nttPtr(i) + s * N, nttPtr(i) + (s + 1) * N);
    return v;
  };
  for (std::size_t i = 0; i < d; ++i) bd.ntt[i]->generate_r1cs_witness_from_trace(stage_vec(i));
  for (std::size_t k = 0; k < ctOut; ++k) {
    std::vector<std::vector<std::uint64_t>> host_evk(d, std::vector<std::uint64_t>(N));
    for (std::size_t i = 0; i < d; ++i)
      for (std::size_t s = 0; s < N; ++s) host_evk[i][s] = evkPtr(i, k)[s];
    bd.mac[k]->generate_r1cs_witness(host_evk);
  }
  if (isQ) {
    auto mdn = reinterpret_cast<const std::uint64_t *>(buf + g.md_ntt_byte_offset);
    for (std::size_t k = 0; k < ctOut; ++k) {
      for (std::size_t s = 0; s < N; ++s) {
        pb.val(bd.divr_arr[k][s]) = FieldT(dvr[(k * L + fi) * N + s]);
        pb.val(bd.cin_arr[k][s]) = FieldT(cinp[(k * L + fi) * N + s]);
        pb.val(bd.res_arr[k][s]) = FieldT(resp[(k * L + fi) * N + s]);
      }
      std::vector<std::vector<std::uint64_t>> mds(st);
      const std::uint64_t *base = mdn + (k * L + fi) * st * N;
      for (std::size_t s = 0; s < st; ++s) mds[s].assign(base + s * N, base + (s + 1) * N);
      bd.mdntt[k]->generate_r1cs_witness_from_trace(mds);
      for (std::size_t s = 0; s < N; ++s)
        pb.val(bd.ks_arr[k][s]) = (pb.val(bd.prod_arr[k][s]) - pb.val(bd.ntt_back[k][s])) * invP_q;
    }
  } else {
    for (std::size_t k = 0; k < ctOut; ++k) {
      for (std::size_t s = 0; s < N; ++s)
        pb.val(bd.adv_arr[k][s]) = FieldT(advp[(k * nP + (fi - L)) * N + s]);
      bd.pgs[k]->generate_r1cs_witness();
    }
  }

  // Record the PUBLIC X bits (the key-switch mod-down CRT integer) for cross-proof
  // chaining — every factor + the X<P range must commit the same X.
  if (chain_out) {
    // X bits (mod-down CRT integer): shared by every factor + the X<P range.
    auto &xb = (*chain_out)["X"];
    xb.assign(ctOut * N * B, 0);
    for (std::size_t k = 0; k < ctOut; ++k)
      for (std::size_t s = 0; s < N; ++s) {
        u256 X = Xval(k, s);
        for (std::size_t b = 0; b < B; ++b)
          xb[(k * N + s) * B + b] = X.bit(b) ? 1 : 0;
      }
    // Mod-up DIGIT bits (the gruped-decomposition integers): each digit i's bits
    // are shared by every factor + the digit<grp range.
    for (std::size_t i = 0; i < d; ++i) {
      auto &db = (*chain_out)["D" + std::to_string(i)];
      db.assign(N * Bd[i], 0);
      for (std::size_t s = 0; s < N; ++s) {
        u256 D = Dval(i, s);
        for (std::size_t b = 0; b < Bd[i]; ++b) db[s * Bd[i] + b] = D.bit(b) ? 1 : 0;
      }
    }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] relin-multip R1CS not satisfied (factor " << fi
              << ", q=" << qfi << ")\n";
    return false;
  }
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), fi);
  if (std::getenv("HECATE_CHAIN_ONLY")) {
    std::cout << "[LatticeZKSink] relin-multip factor " << fi << " q=" << qfi
              << " is_satisfied=1 (chain-only)\n";
    return true;
  }
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), fi, proof);
  std::cout << "[LatticeZKSink] relin-multip factor " << fi << " q=" << qfi
            << (isQ ? " [Q]" : " [P]") << " constraints=" << pb.num_constraints()
            << " proof=OK\n";
  return true;
}

// ===========================================================================
// SPLIT multi-P key-switch (Option A) — shrink the per-factor MPKS circuit below
// the 2-adicity wall (top-level monolith = 52.9M constraints → 2^27 domain, needs
// field 2-adicity s>=27; 28-bit primes have s=25). The d digit terms of the MAC
// (prod[k] = Σ_i NTT(modup_coeff[i])·evk[i][k]) are INDEPENDENT, so we prove each as
// a separate sub-circuit (~1 NTT each → 2^25 domain, fits s=25 on the NATIVE GPU
// path) and a per-component combine. Composition is sound because every shared value
// (partial[i][k], the digit/X CRT bits) is PUBLIC and matched across sub-proofs via
// chain_out (the existing record_chain mechanism).
//
// prove_relin_multip_digit — ONE digit `di` of factor `fi`:
//   - CT_NTT: operands = NTT_psi(modup_coeff[fi][di])        (the dominant cost)
//   - mod-up binding: modup_coeff[fi][di] + grp_di/2 = Σ dbits·2^b   (digit integer)
//   - pointwise: partial[k] = operands · evk[di][k]          (PUBLIC output → combine)
// chain_out records D<di> (digit bits) + PART<fi>_<di>_<k> (the partial, matched by
// the combine). is_satisfied/verify in the factor's own (now-fitting) field.
template <class ppT, class cpT, class Params>
bool prove_relin_multip_digit(std::uint32_t fi, std::uint32_t di, const std::uint8_t *raw,
                              const MpShape &shape,
                              ProverContext<ppT, cpT, Params> &ctx,
                              std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const std::size_t N = shape.N, L = shape.L, nP = shape.nP, d = shape.k;
  if (di >= d) { std::cerr << "[LatticeZKSink] relin-multip-digit di>=d\n"; return false; }
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4 + L + nP) * 8;
  auto g = ::vfhe::layout_relin_multip(N, L, nP, d, 2);
  const std::size_t st = g.stages, F = L + nP, ctOut = 2;
  const std::uint64_t qfi = shape.prime(fi);
  const std::uint64_t *mc = nullptr, *mn = nullptr, *ev = nullptr;
  if (!g_crs_only) {
    mc = reinterpret_cast<const std::uint64_t *>(buf + g.modup_coeff_byte_offset);
    mn = reinterpret_cast<const std::uint64_t *>(buf + g.modup_ntt_byte_offset);
    ev = reinterpret_cast<const std::uint64_t *>(buf + g.evk_byte_offset);
  }
  auto coeffPtr = [&](std::size_t i) { return mc + (fi * d + i) * N; };
  auto nttPtr = [&](std::size_t i) { return mn + (fi * d + i) * st * N; };
  auto evkPtr = [&](std::size_t i, std::size_t k) { return ev + ((i * ctOut + k) * F + fi) * N; };

  // Digit-di group integer (CRT over the digit's in-group Q-primes), centred by +grp/2.
  //
  // ...UNLESS the shape carries ModUp's digit bound (_W). ModUp performs no
  // gadget DECOMPOSITION -- every digit is the same centered q0 lift times a
  // scalar -- so this digit's group product does not bound its digits, and for
  // the ragged last group (a single prime) the value does not even fit. Where
  // that bound is present, size the board from it and reconstruct from enough
  // factors to pin a value that wide. Sound either way: the binding forces every
  // one of the F factor boards onto the SAME integer, so a reconstruction taken
  // from a subset of factors is still checked against all of them; and the width
  // stays the tightest one that admits the honest value.
  const std::vector<std::uint64_t> &Qp = shape.Q;
  const std::size_t g0 = di * nP, ghi = (di + 1) * nP < L ? (di + 1) * nP : L;
  const bool modup_bounded = shape.digit_bound != 0;
  u256 grp, grpHalf;
  if (modup_bounded) {
    grpHalf = u256::from_u64(shape.digit_bound);   // range [-bound, +bound]
    grp = grpHalf; grp.add(grpHalf);
  } else {
    grp = u256::product(Qp.data() + g0, ghi - g0);
    grpHalf = digit_group_offset(grp, ghi - g0);
  }
  const std::size_t Bd = grp.bitlen();
  // The factor set the CRT runs over. Data-INDEPENDENT (a function of the shape),
  // so crs_only and prove build byte-identical constraints.
  std::vector<std::size_t> recon;
  if (modup_bounded) {
    u256 m = u256::from_u64(1);
    for (std::size_t f = 0; f < L && m.bitlen() <= Bd; ++f) {
      recon.push_back(f);
      m.mul_u64(Qp[f]);
    }
  } else {
    for (std::size_t f = g0; f < ghi; ++f) recon.push_back(f);
  }
  FieldT two = FieldT::one() + FieldT::one();
  std::vector<FieldT> pow2d(Bd); pow2d[0] = FieldT::one();
  for (std::size_t b = 1; b < Bd; ++b) pow2d[b] = pow2d[b - 1] * two;
  const FieldT grpHalf_q = FieldT((unsigned long)grpHalf.mod_u64(qfi));
  auto modinv = [](std::uint64_t a, std::uint64_t m) {
    long long t=0,nt=1,r=m,nr=a%m; while(nr){long long q=r/nr,tmp=t-q*nt;t=nt;nt=tmp;tmp=r-q*nr;r=nr;nr=tmp;} if(t<0)t+=m; return (std::uint64_t)t;
  };
  auto Dval = [&](std::size_t s) -> u256 {
    // Offsetting each residue by grpHalf BEFORE the CRT is what centres the
    // result: v + grpHalf lies in [0, 2*grpHalf], inside the reconstruction
    // modulus, so this is exact and needs no signed arithmetic.
    const std::size_t f0 = recon[0];
    std::uint64_t a0 = (grpHalf.mod_u64(Qp[f0]) + mc[(f0*d+di)*N+s]) % Qp[f0];
    u256 x = u256::from_u64(a0), m = u256::from_u64(Qp[f0]);
    for (std::size_t ri = 1; ri < recon.size(); ++ri) {
      const std::size_t fv = recon[ri];
      std::uint64_t qv = Qp[fv];
      std::uint64_t av = (grpHalf.mod_u64(qv) + mc[(fv*d+di)*N+s]) % qv;
      std::uint64_t mmod = m.mod_u64(qv), xmod = x.mod_u64(qv);
      std::uint64_t diff = (av + qv - xmod) % qv;
      std::uint64_t t = (std::uint64_t)(((unsigned __int128)diff * modinv(mmod, qv)) % qv);
      u256 mt = m; mt.mul_u64(t); x.add(mt); m.mul_u64(qv);
    }
    return x;
  };

  // psi DERIVED from qfi; asserted against digit-0's last two NTT stages.
  FieldT psi_trace = FieldT::zero();
  if (!g_crs_only) {
    auto stage0 = [&](std::size_t s) { return nttPtr(0) + s * N; };
    FieldT Xo(stage0(st - 1)[0]), Yo(stage0(st - 1)[1]), Yi(stage0(st - 2)[1]);
    FieldT den = Yi + Yi;
    if (den != FieldT::zero()) psi_trace = (Xo - Yo) * den.inverse();
  }
  const FieldT psi = resolve_psi(qfi, psi_trace, "relin_multip_digit", fi, N);
  ctx.cached_psi = psi; ctx.psi_set = true;

  // One-digit multi-P board (CT_NTT + pointwise partial + mod-up binding).
  libsnark::protoboard<FieldT> pb;
  // This board carries the switched polynomial exactly when its factor lies in its
  // own digit's prime group (see gen_board_relin_multip's diag_digit).
  const bool is_diag = (fi < L) && (fi / nP == di);
  auto bd = pbgen::lattigo::gen_board_relin_multip_digit<FieldT>(
      pb, N, ctOut, Bd, pow2d, grpHalf_q, psi, is_diag);
  // The digit board's whole output is the partials it hands the combine
  // boards -- an intra-op net, sub-indexed by the digit so d digits of one
  // op do not collide on a single net.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(
      pb, bd, di, g_emit.topology_key, N,
      ::vfhe::mp_fused_tensor(g_emit.topology_key));

  // crs_only: board determined by the digit's group primes + psi — no trace needed.
  if (g_crs_only) {
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  // witness
  for (std::size_t s = 0; s < N; ++s) pb.val(bd.modup_in[s]) = FieldT(coeffPtr(di)[s]);
  for (std::size_t k = 0; k < ctOut; ++k)
    for (std::size_t s = 0; s < N; ++s) pb.val(bd.evk_k[k][s]) = FieldT(evkPtr(di, k)[s]);
  for (std::size_t s = 0; s < N; ++s) {
    u256 D = Dval(s);
    for (std::size_t b = 0; b < Bd; ++b) pb.val(bd.dbits_s[s][b]) = D.bit(b) ? FieldT::one() : FieldT::zero();
  }
  std::vector<std::vector<std::uint64_t>> stages(st);
  for (std::size_t s = 0; s < st; ++s) stages[s].assign(nttPtr(di) + s * N, nttPtr(di) + (s + 1) * N);
  bd.ntt->generate_r1cs_witness_from_trace(stages);
  for (std::size_t k = 0; k < ctOut; ++k)
    for (std::size_t s = 0; s < N; ++s)
      pb.val(bd.partial[k][s]) = pb.val(bd.operands[s]) * pb.val(bd.evk_k[k][s]);

  if (chain_out) {  // PUBLIC shared values for cross-proof matching
    auto &db = (*chain_out)["D" + std::to_string(di)];
    db.assign(N * Bd, 0);
    for (std::size_t s = 0; s < N; ++s) { u256 D = Dval(s);
      for (std::size_t b = 0; b < Bd; ++b) db[s * Bd + b] = D.bit(b) ? 1 : 0; }
    for (std::size_t k = 0; k < ctOut; ++k) {  // partial[k] canonical residues (8 bytes each)
      auto &pp = (*chain_out)["PART" + std::to_string(fi) + "_" + std::to_string(di) + "_" + std::to_string(k)];
      pp.assign(N * 8, 0);
      for (std::size_t s = 0; s < N; ++s) {
        std::uint64_t v = (std::uint64_t)(((unsigned __int128)nttPtr(di)[(st-1)*N+s] * evkPtr(di,k)[s]) % qfi);
        std::memcpy(pp.data() + s * 8, &v, 8);
      }
    }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] relin-multip-digit R1CS not satisfied (fi=" << fi
              << " di=" << di << " q=" << qfi << ")\n";
    // WHICH relation broke, not just that one did. report_first_unsatisfied was
    // written for exactly this and had no call site, so an unsatisfied witness said
    // only "not satisfied" on a board with ~590k constraints.
    //
    // This matters for the RAGGED LAST DIGIT GROUP: with L=17, nP=4, d=5 the five
    // digit groups want 20 primes and the chain has 17, so digit 4 covers a single
    // prime ([16,17)) where digits 0-3 cover four. Every full group satisfies; the
    // short one does not -- and its bad partials then fail every relin-multip-combine
    // downstream (measured: 439 of 476 proof failures in one run).
    std::cerr << "[sat-debug] group=[" << g0 << "," << ghi << ") size=" << (ghi - g0)
              << " of nP=" << nP << "  Bd=" << Bd << "  is_diag=" << is_diag << "\n";
    // BOTH SIDES of the mod-up binding for slot 0, so the discrepancy is visible
    // rather than inferred:  D - grpHalf  ==?  modup_in  (mod q_fi)
    if (!g_crs_only && mc) {
      const u256 D0 = Dval(0);
      const std::uint64_t lhs =
          (D0.mod_u64(qfi) + qfi - grpHalf.mod_u64(qfi) % qfi) % qfi;
      const std::uint64_t rhs = coeffPtr(di)[0] % qfi;
      std::cerr << "[sat-debug]   s=0  D=" << D0.mod_u64(qfi)
                << "  grpHalf%q=" << grpHalf.mod_u64(qfi)
                << "  (D-grpHalf)%q=" << lhs
                << "  modup_in=" << rhs
                << (lhs == rhs ? "   MATCH" : "   MISMATCH") << "\n";
      std::cerr << "[sat-debug]   grp.bitlen=" << grp.bitlen()
                << "  Qp[g0]=" << Qp[g0] << "  q_fi=" << qfi << "\n";
      // WHICH SLOT actually holds this digit's own residue? Compare mc[f][di] for
      // every factor against +/-coeff mod q_fi, where coeff is taken from g0.
      // Lattigo's single-prime branch (basis_extension.go, decompLvl<0) writes
      //   out[i] = coeff mod Q[i]           if coeff <  Q[g0]>>1
      //          = Q[i] - (Q[g0]-coeff)%Q[i] if coeff >= Q[g0]>>1
      {
        const std::uint64_t Qg = Qp[g0];
        const std::uint64_t coeff = mc[(g0 * d + di) * N + 0];
        const bool negv = coeff >= (Qg >> 1);
        const std::uint64_t mag = negv ? (Qg - coeff) : coeff;
        std::cerr << "[sat-debug]   coeff(mc[" << g0 << "][" << di << "])=" << coeff
                  << "  Qg>>1=" << (Qg >> 1) << "  signed=" << (negv ? "NEG" : "POS")
                  << "  mag=" << mag << "  Qg_odd=" << (Qg & 1ULL) << "\n";
        for (std::size_t f = 0; f < L + nP; ++f) {
          const std::uint64_t qf = shape.prime(f);
          if (!qf) continue;
          const std::uint64_t got = mc[(f * d + di) * N + 0] % qf;
          const std::uint64_t m = mag % qf;
          const std::uint64_t want = negv ? (qf - m) % qf : m;
          if (got == want)
            std::cerr << "[sat-debug]     f=" << f << " MATCHES lattigo-signed ("
                      << got << ")\n";
        }
      }
    }
    report_first_unsatisfied<FieldT>(pb);
    return false;
  }
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), fi);
  if (std::getenv("HECATE_CHAIN_ONLY")) {
    std::cout << "[LatticeZKSink] relin-multip-digit fi=" << fi << " di=" << di
              << " is_satisfied=1 (chain-only)\n";
    return true;
  }
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), fi, proof);
  std::cout << "[LatticeZKSink] relin-multip-digit fi=" << fi << " di=" << di << " q=" << qfi
            << " constraints=" << pb.num_constraints() << " proof=OK\n";
  return true;
}

// prove_relin_multip_combine — ONE ct-component `k` of factor `fi`'s combine: ties the
// d digit-proofs together (prod[k] = Σ_i partial[i][k]) and proves the mod-down (Q) /
// advice tie (P). Split PER COMPONENT because the Q mod-down has one CT_NTT per
// component (2 in one combine = 2^26 > 2^25). partial[i][k] are PUBLIC (the digit
// proofs' outputs, derived identically here = NTT(modup_coeff[i])·evk[i][k]); chain_out
// records PART<fi>_<i>_<k> (→ matched against the digit proofs) and X<k> (→ the X<P range).
//   - prod[k] = Σ_i partial[i][k]                                   (linear)
//   - Q: ntt_back = NTT(divround); divround = Σ Xbits·2^b − PHalf; ks = (prod−ntt_back)·P^-1;
//        result[s] = c_in[idx[s]] + ks[idx[s]]                     (Lattigo output perm)
//   - P: GS_INTT(prod) = advice;  advice = Σ Xbits·2^b − PHalf      (X advice tie)
// prove_baby_combine — the QP-BASIS result of one hoisted BABY ROTATION, one
// component, one RNS factor:
//
//     out = gamma( SUM_i partial_i  [+ P*c0 on component 0 of a Q factor] )
//
// WHY THIS EXISTS ALONGSIDE prove_relin_multip_combine. Both prove the same
// key-switch; they publish DIFFERENT QUANTITIES. The combine publishes the value
// after the ÷P mod-down, in the Q basis -- which is what a giant rotation hands
// its consumer. A hoisted baby rotation hands the BSGS inner sum the LAZY value:
// still in QP, before any mod-down, with P*c0 rather than c0 added. Same
// computation, different published value, which is why every inner-sum operand
// resolved to no producing proof even though its producer was proved.
//
// On a P factor the c0 term vanishes: P == 0 mod each p_j, so P*c0 == 0 there and
// the board takes no c_in. That is a property of the factor, not an omission --
// connect_finalize would reject the board if a claimed wire went unused.
template <class ppT, class cpT, class Params>
bool prove_baby_combine(std::uint32_t fi, std::uint32_t kk, const std::uint8_t *raw,
                        const MpShape &shape, const std::uint64_t *idx,
                        ProverContext<ppT, cpT, Params> &ctx,
                        std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr,
                        bool giant = false, std::size_t raw_bytes = 0) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const std::size_t N = shape.N, L = shape.L, nP = shape.nP, d = shape.k, ctOut = 2;
  const std::size_t k = kk;
  if (k >= ctOut) { std::cerr << "[LatticeZKSink] baby-combine k>=ctOut\n"; return false; }
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4 + L + nP) * 8;
  auto g = ::vfhe::layout_relin_multip(N, L, nP, d, ctOut);
  const std::size_t st = g.stages, F = L + nP;
  const std::uint64_t qfi = shape.prime(fi);
  const bool isQ = fi < L;
  // Baby form: P*c0 only on component 0 of a Q factor (P*c0 == 0 mod every p_j).
  // Giant form: c_in = tmp0 on component 0 of EVERY factor, unit coefficient -- the
  // accumulate operand is KS_lazy(tmp1) + tmp0 in QP, and tmp0's P half is not zero.
  const bool with_cin = (k == 0) && (isQ || giant);

  const std::uint64_t *mn = nullptr, *ev = nullptr, *ci = nullptr, *ciP = nullptr;
  if (!g_crs_only) {
    mn = reinterpret_cast<const std::uint64_t *>(buf + g.modup_ntt_byte_offset);
    ev = reinterpret_cast<const std::uint64_t *>(buf + g.evk_byte_offset);
    ci = reinterpret_cast<const std::uint64_t *>(buf + g.c_in_byte_offset);
    if (giant && !isQ && with_cin) {
      // The P half of c_in rides AFTER the automorphism-index trailer:
      //   [hdr][relin_multip][F primes][N idx][nP*N c_inP]
      const std::size_t off = (4 + L + nP) * 8 + g.total_bytes + F * 8 + N * 8 +
                              (fi - L) * N * 8;
      if (raw_bytes != 0 && off + N * 8 > raw_bytes) {
        std::cerr << "[LatticeZKSink] giant baby-combine factor " << fi
                  << ": the buffer carries no P-basis c_in (" << raw_bytes
                  << " bytes) -- recapture with the giant-step c_in trailer\n";
        return false;
      }
      ciP = reinterpret_cast<const std::uint64_t *>(raw + off);
    }
  }
  auto nttLast = [&](std::size_t i) { return mn + (fi * d + i) * st * N + (st - 1) * N; };
  auto evkPtr  = [&](std::size_t i) { return ev + ((i * ctOut + k) * F + fi) * N; };
  // partial_i = NTT(digit_i) * evk_i[k], exactly as the combine derives it -- the
  // digit boards prove this same product, and the partials meet on their `t` nets.
  auto partialVal = [&](std::size_t i, std::size_t s) -> std::uint64_t {
    return (std::uint64_t)(((unsigned __int128)nttLast(i)[s] * evkPtr(i)[s]) % qfi);
  };

  // FAIL LOUDLY ON AN EMPTY SHAPE rather than dividing by it.
  //
  // qfi is shape.prime(fi), and mod_u64(qfi) below is an integer division. When the
  // shape did not load, prime() returns 0 and this board SIGFPEs -- observed as
  // "Floating point exception (core dumped)" 90 times in one keygen (2 per ctos_ks
  // buffer x 45 buffers), which is every baby_combine key in the plan. The crash
  // gives no message, so it reads as a mysterious job failure rather than as the
  // missing manifest entry it is.
  //
  // This is the only multi-P board that touches prime(fi) BEFORE the crs_only early
  // return, which is why the others survived the same empty shape. Guarding here
  // costs nothing and turns an unattributable core dump into the real diagnosis:
  // mp_shape_load found no MpHeader entry for this shape (see the pubconst note in
  // bootstrap_verify_gate.sh's capture -- HECATE_PUBCONST_WRITE must be set on the
  // capture, or nothing ever writes mpks__L<..>__P<..>__k<..>).
  if (qfi == 0 || !shape.valid()) {
    std::cerr << "[LatticeZKSink] baby-combine factor " << fi
              << ": shape has no prime for this factor (qfi=0, L=" << L
              << " nP=" << nP << " |Q|=" << shape.Q.size() << " |P|="
              << shape.P.size() << "). The multi-P shape header did not load --"
                 " crs_only needs an MpHeader public-constants entry for it.\n";
    return false;
  }

  // P mod q_fi, the multiplier on c0. Zero on a P factor by construction. The giant
  // form's c_in enters with coefficient ONE (it is already the QP value tmp0).
  u256 Pint = u256::product(shape.P.data(), nP);
  const FieldT P_q = giant ? FieldT::one() : FieldT((unsigned long)Pint.mod_u64(qfi));

  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_baby_combine<FieldT>(pb, N, d, with_cin, P_q);
  // The automorphism rides on the out PORT, so one key serves every Galois
  // element; the partials are the other end of the digit boards' `t` nets. A giant
  // form is published unrotated (the accumulate applies the rotation itself).
  const ::vfhe::ConnectSpec _ports =
      pbgen::add_connect<FieldT>(pb, bd, k, giant ? nullptr : idx, N);

  if (g_crs_only) {
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t s = 0; s < N; ++s)
      pb.val(bd.partial[i][s]) = FieldT(partialVal(i, s));
  if (with_cin)
    for (std::size_t s = 0; s < N; ++s)
      pb.val(bd.cin[s]) = FieldT(isQ ? ci[(0 * L + fi) * N + s] : ciP[s]);
  for (std::size_t s = 0; s < N; ++s) {
    FieldT acc = FieldT::zero();
    for (std::size_t i = 0; i < d; ++i) acc += pb.val(bd.partial[i][s]);
    if (with_cin) acc += P_q * pb.val(bd.cin[s]);
    pb.val(bd.out[s]) = acc;
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] baby-combine R1CS not satisfied (factor " << fi
              << " comp " << k << ")\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), fi);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                       [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), fi, proof);
  std::cout << "[LatticeZKSink] baby-combine factor " << fi << " comp " << k
            << " prime=" << qfi << " proof=OK\n";
  return true;
}

template <class ppT, class cpT, class Params>
bool prove_relin_multip_combine(std::uint32_t fi, std::uint32_t kk, const std::uint8_t *raw,
                                const MpShape &shape, const std::uint64_t *idx,
                                ProverContext<ppT, cpT, Params> &ctx,
                                std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  const std::size_t N = shape.N, L = shape.L, nP = shape.nP, d = shape.k;
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4 + L + nP) * 8;
  auto g = ::vfhe::layout_relin_multip(N, L, nP, d, 2);
  const std::size_t st = g.stages, F = L + nP, ctOut = 2, k = kk;
  if (k >= ctOut) { std::cerr << "[LatticeZKSink] combine k>=ctOut\n"; return false; }
  const std::uint64_t qfi = shape.prime(fi);
  const bool isQ = fi < L;
  const std::uint64_t *mn = nullptr, *ev = nullptr, *pr = nullptr, *dvr = nullptr,
                      *cinp = nullptr, *resp = nullptr, *advp = nullptr;
  if (!g_crs_only) {
    mn = reinterpret_cast<const std::uint64_t *>(buf + g.modup_ntt_byte_offset);
    ev = reinterpret_cast<const std::uint64_t *>(buf + g.evk_byte_offset);
    pr = reinterpret_cast<const std::uint64_t *>(buf + g.prod_byte_offset);
    dvr = reinterpret_cast<const std::uint64_t *>(buf + g.md_divround_byte_offset);
    cinp = reinterpret_cast<const std::uint64_t *>(buf + g.c_in_byte_offset);
    resp = reinterpret_cast<const std::uint64_t *>(buf + g.result_byte_offset);
    advp = reinterpret_cast<const std::uint64_t *>(buf + g.md_advice_byte_offset);
  }
  auto nttLast = [&](std::size_t i) { return mn + (fi * d + i) * st * N + (st - 1) * N; };
  auto evkPtr = [&](std::size_t i) { return ev + ((i * ctOut + k) * F + fi) * N; };
  auto prodPtr = [&]() { return pr + (k * F + fi) * N; };
  // partial[i][s] = NTT(modup_coeff[fi][i])[s] · evk[i][k][s] (mod qfi) — same as the digit.
  auto partialVal = [&](std::size_t i, std::size_t s) -> std::uint64_t {
    return (std::uint64_t)(((unsigned __int128)nttLast(i)[s] * evkPtr(i)[s]) % qfi);
  };

  const std::vector<std::uint64_t> &Pp = shape.P;
  const u256 P = u256::product(Pp.data(), nP);
  const u256 PHalf = P.shr1();
  const std::size_t B = P.bitlen();
  FieldT two = FieldT::one() + FieldT::one();
  std::vector<FieldT> pow2(B); pow2[0] = FieldT::one();
  for (std::size_t b = 1; b < B; ++b) pow2[b] = pow2[b - 1] * two;
  const FieldT PHalf_q = FieldT((unsigned long)PHalf.mod_u64(qfi));
  const FieldT invP_q =
      isQ ? FieldT((unsigned long)P.mod_u64(qfi)).inverse() : FieldT::zero();
  auto modinv = [](std::uint64_t a, std::uint64_t m) {
    long long t=0,nt=1,r=m,nr=a%m; while(nr){long long q=r/nr,tmp=t-q*nt;t=nt;nt=tmp;tmp=r-q*nr;r=nr;nr=tmp;} if(t<0)t+=m; return (std::uint64_t)t;
  };
  auto Xval = [&](std::size_t s) -> u256 {
    std::uint64_t a0 = (PHalf.mod_u64(Pp[0]) + advp[(k*nP+0)*N+s]) % Pp[0];
    u256 x = u256::from_u64(a0), m = u256::from_u64(Pp[0]);
    for (std::size_t v = 1; v < nP; ++v) {
      std::uint64_t av = (PHalf.mod_u64(Pp[v]) + advp[(k*nP+v)*N+s]) % Pp[v];
      std::uint64_t mmod = m.mod_u64(Pp[v]), xmod = x.mod_u64(Pp[v]);
      std::uint64_t diff = (av + Pp[v] - xmod) % Pp[v];
      std::uint64_t t = (std::uint64_t)(((unsigned __int128)diff * modinv(mmod, Pp[v])) % Pp[v]);
      u256 mt = m; mt.mul_u64(t); x.add(mt); m.mul_u64(Pp[v]);
    }
    return x;
  };
  // psi DERIVED from qfi; asserted against digit-0's last two NTT stages.
  FieldT psi_trace = FieldT::zero();
  if (!g_crs_only) {
    auto s0 = [&](std::size_t s) { return mn + (fi * d + 0) * st * N + s * N; };
    FieldT Xo(s0(st - 1)[0]), Yo(s0(st - 1)[1]), Yi(s0(st - 2)[1]);
    FieldT den = Yi + Yi;
    if (den != FieldT::zero()) psi_trace = (Xo - Yo) * den.inverse();
  }
  const FieldT psi = resolve_psi(qfi, psi_trace, "relin_multip_combine", fi, N);
  ctx.cached_psi = psi; ctx.psi_set = true;

  // One-component multi-P combine board (prod=Σ partial + Q mod-down / P tie).
  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_relin_multip_combine<FieldT>(
      pb, N, d, isQ, B, pow2, PHalf_q, invP_q, psi);
  // The other end of the digit boards' partial nets, plus (on a Q factor) the M_k
  // boundary this component closes. `idx` no longer shapes the board -- it rides
  // on the `out` port, so the CRS is shared across Galois elements.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(
      pb, bd, k, idx, N, ::vfhe::mp_fused_tensor(g_emit.topology_key));

  // crs_only: P-integer constants + psi + idx in hand ⇒ shape complete, no trace.
  if (g_crs_only) {
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  // witness
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t s = 0; s < N; ++s) pb.val(bd.partial[i][s]) = FieldT(partialVal(i, s));
  for (std::size_t s = 0; s < N; ++s) pb.val(bd.prod[s]) = FieldT(prodPtr()[s]);
  for (std::size_t s = 0; s < N; ++s) {
    u256 X = Xval(s);
    for (std::size_t b = 0; b < B; ++b) pb.val(bd.xbits[s][b]) = X.bit(b) ? FieldT::one() : FieldT::zero();
  }
  if (isQ) {
    auto mdn = reinterpret_cast<const std::uint64_t *>(buf + g.md_ntt_byte_offset);
    for (std::size_t s = 0; s < N; ++s) {
      pb.val(bd.divr[s]) = FieldT(dvr[(k * L + fi) * N + s]);
      pb.val(bd.cin[s]) = FieldT(cinp[(k * L + fi) * N + s]);
    }
    // `result` in the trace is the PERMUTED output of the rotation:
    //     resp[m] == res[idx[m]].
    // The board deliberately proves the UNPERMUTED relation cin[s]+ks[s]==res[s]
    // so that ONE CRS serves every Galois element (crs_id_test.cpp asserts
    // "mpks_combine: the Galois element does NOT separate keys"), and the
    // automorphism rides on the `out` port, whose perm[] add_connect fills with
    // idx. Witnessing res straight from the trace therefore asserts permuted
    // values against unpermuted cin/ks, making the R1CS unsatisfiable for every
    // NON-identity rotation. That was 446 of the 467 real failures in the
    // 13q3d32 run: all 17 Q factors x 2 components of the 14 rotating ctos_ks
    // dumps. ctos_ks_00000 is the bootstrap ModUp/SparseToDense switch whose idx
    // IS the identity, so both forms coincide there and it passed -- which is
    // exactly what hid this. Invert the permutation here; the out port re-applies
    // it, so the chain still binds the true, permuted output.
    for (std::size_t m = 0; m < N; ++m) {
      const std::size_t t = idx ? (std::size_t)idx[m] : m;
      if (t >= N) {
        std::cerr << "[LatticeZKSink] relin-multip-combine idx[" << m << "]=" << t
                  << " out of range (N=" << N << ")\n";
        return false;
      }
      pb.val(bd.res[t]) = FieldT(resp[(k * L + fi) * N + m]);
    }
    std::vector<std::vector<std::uint64_t>> mds(st);
    const std::uint64_t *base = mdn + (k * L + fi) * st * N;
    for (std::size_t s = 0; s < st; ++s) mds[s].assign(base + s * N, base + (s + 1) * N);
    bd.mdntt->generate_r1cs_witness_from_trace(mds);
    for (std::size_t s = 0; s < N; ++s)
      pb.val(bd.ks[s]) = (pb.val(bd.prod[s]) - pb.val(bd.ntt_back[s])) * invP_q;
  } else {
    for (std::size_t s = 0; s < N; ++s) pb.val(bd.adv[s]) = FieldT(advp[(k * nP + (fi - L)) * N + s]);
    bd.pgs->generate_r1cs_witness();
  }

  if (chain_out) {  // PART<fi>_<i>_<k> (→ digit proofs) + X<k> (→ X<P range)
    for (std::size_t i = 0; i < d; ++i) {
      auto &pp = (*chain_out)["PART" + std::to_string(fi) + "_" + std::to_string(i) + "_" + std::to_string(k)];
      pp.assign(N * 8, 0);
      for (std::size_t s = 0; s < N; ++s) { std::uint64_t v = partialVal(i, s); std::memcpy(pp.data()+s*8, &v, 8); }
    }
    auto &xb = (*chain_out)["X" + std::to_string(k)];
    xb.assign(N * B, 0);
    for (std::size_t s = 0; s < N; ++s) { u256 X = Xval(s);
      for (std::size_t b = 0; b < B; ++b) xb[s * B + b] = X.bit(b) ? 1 : 0; }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] relin-multip-combine R1CS not satisfied (fi=" << fi
              << " k=" << k << " q=" << qfi << ")\n";
    return false;
  }
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), fi);
  if (std::getenv("HECATE_CHAIN_ONLY")) {
    std::cout << "[LatticeZKSink] relin-multip-combine fi=" << fi << " k=" << k
              << " is_satisfied=1 (chain-only)\n";
    return true;
  }
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), fi, proof);
  std::cout << "[LatticeZKSink] relin-multip-combine fi=" << fi << " k=" << k << " q=" << qfi
            << (isQ ? " [Q]" : " [P]") << " constraints=" << pb.num_constraints()
            << " proof=OK\n";
  return true;
}

// prove_moddown — one RNS factor of a standalone multi-P ÷P MOD-DOWN (the CtS/StC
// inner-sum tmp1 reduction that feeds the giant-step key-switch, and the final
// accumulate reduction that produces the matrix-step output). Reads the
// layout_moddown_p buffer (header [N,L,nP,nComp, Q[L], P[nP]] then the buffer) and
// proves, in the factor's field, the mod-down relation via ModDownP_gadget + CT_NTT:
//   Q factor: divround_i = ΣXbits·2^b − PHalf, NTT(divround_i)=ntt_back,
//             ks_i = (prod_i − ntt_back)·P^-1  (over every component).
//   P factor: advice_v   = ΣXbits·2^b − PHalf  (ties the shared X to the public c_P).
// X = centered CRT of the nP advice residues (u256, nP=4 ⇒ ~244-bit). The X<P range
// closer is the same big-field proof prove_relin_multip_range_x runs (shared bits).
template <class ppT, class cpT, class Params>
bool prove_moddown(std::uint32_t fi, const std::uint8_t *raw,
                   const MpShape &shape,
                   ProverContext<ppT, cpT, Params> &ctx,
                   std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  // Shape (N, L, nP, nComp, Q[], P[]) comes from mp_shape_load — the trace header on
  // the prove path, the public-constants manifest on crs_only.
  const std::size_t N = shape.N, L = shape.L, nP = shape.nP, nComp = shape.k;
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4 + L + nP) * 8;
  auto g = ::vfhe::layout_moddown_p(N, L, nP, nComp);
  const std::size_t st = g.stages;
  const std::uint64_t qfi = shape.prime(fi);
  const bool isQ = fi < L;
  auto u64 = [&](std::size_t off) {
    return reinterpret_cast<const std::uint64_t *>(buf + off);
  };
  const std::uint64_t *prodp = nullptr, *advp = nullptr, *divrp = nullptr,
                      *nttp = nullptr, *ksp = nullptr, *prodPp = nullptr;
  if (!g_crs_only) {
    prodp = u64(g.prod_byte_offset);
    advp = u64(g.advice_byte_offset);
    divrp = u64(g.divround_byte_offset);
    nttp = u64(g.ntt_byte_offset);
    ksp = u64(g.ks_byte_offset);
    prodPp = u64(g.prodp_byte_offset);
  }

  const std::vector<std::uint64_t> &Pp = shape.P;
  const u256 P = u256::product(Pp.data(), nP);
  const u256 PHalf = P.shr1();
  const std::size_t B = P.bitlen();
  FieldT two = FieldT::one() + FieldT::one();
  std::vector<FieldT> pow2(B);
  pow2[0] = FieldT::one();
  for (std::size_t b = 1; b < B; ++b) pow2[b] = pow2[b - 1] * two;
  const FieldT PHalf_q = FieldT((unsigned long)PHalf.mod_u64(qfi));
  const FieldT invP_q =
      isQ ? FieldT((unsigned long)P.mod_u64(qfi)).inverse() : FieldT::zero();
  auto modinv = [](std::uint64_t a, std::uint64_t m) {
    long long t=0,nt=1,r=m,nr=a%m; while(nr){long long q=r/nr,tmp=t-q*nt;t=nt;nt=tmp;tmp=r-q*nr;r=nr;nr=tmp;} if(t<0)t+=m; return (std::uint64_t)t;
  };
  auto Xval = [&](std::size_t comp, std::size_t s) -> u256 {
    std::uint64_t a0 = (PHalf.mod_u64(Pp[0]) + advp[(comp*nP+0)*N+s]) % Pp[0];
    u256 x = u256::from_u64(a0), m = u256::from_u64(Pp[0]);
    for (std::size_t v = 1; v < nP; ++v) {
      std::uint64_t av = (PHalf.mod_u64(Pp[v]) + advp[(comp*nP+v)*N+s]) % Pp[v];
      std::uint64_t mmod = m.mod_u64(Pp[v]), xmod = x.mod_u64(Pp[v]);
      std::uint64_t diff = (av + Pp[v] - xmod) % Pp[v];
      std::uint64_t t = (std::uint64_t)(((unsigned __int128)diff * modinv(mmod, Pp[v])) % Pp[v]);
      u256 mt = m; mt.mul_u64(t); x.add(mt);
      m.mul_u64(Pp[v]);
    }
    return x;
  };

  // psi (Q only) DERIVED from qfi; asserted against divround's NTT stages
  // [comp 0, this factor's limb] when a trace is present (crs_only has none, and
  // the derivation is the source of truth either way).
  FieldT psi = FieldT::zero();
  if (isQ) {
    FieldT psi_trace = FieldT::zero();
    if (!g_crs_only) {
      auto stage = [&](std::size_t s) { return nttp + ((0 * L + fi) * st + s) * N; };
      FieldT Xo(stage(st - 1)[0]), Yo(stage(st - 1)[1]), Yi(stage(st - 2)[1]);
      FieldT den = Yi + Yi;
      if (den != FieldT::zero()) psi_trace = (Xo - Yo) * den.inverse();
    }
    psi = resolve_psi(qfi, psi_trace, "moddown", fi, N);
    ctx.cached_psi = psi;
    ctx.psi_set = true;
  } else {
    // The P factor's board now proves adv = iNTT(prodP) in its own field, so it
    // needs that field's root too -- derived, like every other psi here.
    psi = resolve_psi(qfi, FieldT::zero(), "moddown", fi, N);
    ctx.cached_psi = psi;
    ctx.psi_set = true;
  }

  // ModDown is Lattigo-only. The board (per-component ModDownP + Q-side CT_NTT) is
  // compile-time-derived from N, nComp, isQ, and the P-derived constants
  // (bit-width B, pow2, PHalf mod q, P^-1 mod q, psi).
  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_moddown<FieldT>(
      pb, N, nComp, isQ, B, pow2, PHalf_q, invP_q, psi,
      isQ ? -1 : static_cast<int>(fi - L));
  // prod is what the inner sum / giant-step accumulate produced in this
  // prime; ks is the reduced value the next op reads. The capture-side
  // check calls this edge "inner-sum/accumulate -> div-P".
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, N);

  // crs_only: every board determinant above came from the shape + psi derivation, so
  // the constraint shape is complete. Generate the CRS and stop before the witness.
  if (g_crs_only) {
    ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk,
                                         [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  // witness
  for (std::size_t c = 0; c < nComp; ++c) {
    for (std::size_t s = 0; s < N; ++s) {
      u256 X = Xval(c, s);
      for (std::size_t b = 0; b < B; ++b)
        pb.val(bd.xbits[c][s][b]) = X.bit(b) ? FieldT::one() : FieldT::zero();
    }
    if (isQ) {
      for (std::size_t s = 0; s < N; ++s) {
        pb.val(bd.prod[c][s]) = FieldT(prodp[(c*L+fi)*N+s]);
        pb.val(bd.divr[c][s]) = FieldT(divrp[(c*L+fi)*N+s]);
        pb.val(bd.ks[c][s]) = FieldT(ksp[(c*L+fi)*N+s]);
      }
      std::vector<std::vector<std::uint64_t>> stv(st);
      const std::uint64_t *base = nttp + (c*L+fi) * st * N;
      for (std::size_t s = 0; s < st; ++s) stv[s].assign(base + s * N, base + (s + 1) * N);
      bd.ntt[c]->generate_r1cs_witness_from_trace(stv);
    } else {
      // prodP is the P-basis limb of the input (NTT form, possibly lazily reduced
      // by the engine -- the field reduces it, and the canonical residue is what
      // the producer publishes). adv is then COMPUTED as its iNTT, and must be the
      // captured advice: the X bits above were reconstructed from that advice.
      const std::uint64_t Pv = qfi;
      for (std::size_t s = 0; s < N; ++s)
        pb.val(bd.prod[c][s]) = FieldT(prodPp[(c*nP+(fi-L))*N+s] % Pv);
      bd.pgs[c]->generate_r1cs_witness();
      std::size_t adv_mismatch = 0;
      for (std::size_t s = 0; s < N; ++s)
        if (pb.val(bd.adv[c][s]) != FieldT(advp[(c*nP+(fi-L))*N+s])) ++adv_mismatch;
      if (adv_mismatch) {
        std::cerr << "[LatticeZKSink] moddown P factor " << fi << " comp " << c
                  << ": iNTT(prodP) disagrees with the captured advice at "
                  << adv_mismatch << "/" << N << " coefficients (capture predates "
                  "the prodP region, or the P-basis input is not what the "
                  "mod-down read)\n";
        return false;
      }
    }
  }

  // Record the PUBLIC X bits this proof commits (the shared CRT integer) so the
  // run can confirm every factor's proof + the range agree on the same X.
  if (chain_out) {
    auto &xb = (*chain_out)["X"];
    xb.assign(nComp * N * B, 0);
    for (std::size_t c = 0; c < nComp; ++c)
      for (std::size_t s = 0; s < N; ++s) {
        u256 X = Xval(c, s);
        for (std::size_t b = 0; b < B; ++b)
          xb[(c * N + s) * B + b] = X.bit(b) ? 1 : 0;
      }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] moddown R1CS not satisfied (factor " << fi
              << ", q=" << qfi << ", nComp=" << nComp << ")\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: validate R1CS satisfaction + record the X commitment, skip
  // the heavy CRS/prove (for fast cross-proof chaining checks across many factors).
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), fi);
  if (std::getenv("HECATE_CHAIN_ONLY")) {
    std::cout << "[LatticeZKSink] moddown factor " << fi << " q=" << qfi
              << " is_satisfied=1 (chain-only)\n";
    return true;
  }
  ::vfhe::ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), fi, proof);
  std::cout << "[LatticeZKSink] moddown factor " << fi << " q=" << qfi
            << (isQ ? " [Q]" : " [P]") << " nComp=" << nComp
            << " constraints=" << pb.num_constraints()
            << " proof=OK\n";
  return true;
}

// prove_wide_range — the big-field range proof X[j] ∈ [0,M) for a set of u256
// values, M a u256 modulus (~244-bit at nP=4). Pins each X via X+Y=M−1 with X,Y
// bit-bound (the WideRangeP relation, inlined here in u256 so nP>2 works — no field
// can hold M, so this is the ONLY place X<M is asserted; the per-factor proofs bind
// X mod q for free in F_q). The X bits are PUBLIC (the SAME bits the per-factor
// proofs use); Y bits private. The field must already be initialised (caller's
// ctx.ensure_params()).
//
// IT NOW PUBLISHES. This used to prove, verify in-process, return a bool, and stop:
// no ConnectSpec, so no port map, no `.meta` ports, no observation, and no artifact
// on disk. The independent verifier therefore never saw the one board that makes
// every base extension non-vacuous, and the in-process check did not see it either
// — a manifest line is one prover process, and the range line is its own, so its
// bits never met the factor proofs' bits in either place. It ranged over a number
// nothing else used.
//
// `role`/`group` name the Shared ports so they land on the factor boards' own X-bit
// nets ("xbits.<k>.<j>", "dbits.<i>.<j>"); `part` separates the several range
// artifacts one dispatch writes. See add_connect(WideRangeBoard) for the argument.
template <class ppT, class cpT, class Params>
static bool prove_wide_range(const std::vector<u256> &X, const u256 &M,
                             const char *tag, std::size_t which,
                             const char *role, std::size_t per_group,
                             std::size_t group_base = 0) {
  using FieldT = libff::Fr<ppT>;
  const std::size_t n = X.size();
  const std::size_t B = M.bitlen();
  // M's bits, for the prefix comparator. No field recomposition of M or of X: the
  // field here is the q0 slot (~60 bits) and B is a special-prime product's width,
  // so anything arithmetic in this board compares residues rather than integers.
  std::vector<bool> mbits(B);
  for (std::size_t b = 0; b < B; ++b) mbits[b] = M.bit(b);
  auto mbit = [&mbits](std::size_t k) { return k < mbits.size() && mbits[k]; };

  libsnark::protoboard<FieldT> pb;
  auto bd = pbgen::lattigo::gen_board_wide_range<FieldT>(pb, n, B, mbit);
  // The X bits, named so they collide with the factor proofs' Shared nets. Derived
  // BEFORE the crs_only cut: the port map goes into the key's .meta at keygen, and
  // a key baked without it makes every range artifact `ports_missing` at verify.
  const ::vfhe::ConnectSpec _ports =
      pbgen::add_connect<FieldT>(pb, bd, role, per_group, group_base);

  // crs_only: the range board is sized by (n, B) and bakes only M−1 — the X values
  // themselves are witness, so the caller passes none and the shape is complete.
  if (g_crs_only) {
    using CRS0 = libsnark::r1cs_lattice_snark_crs<ppT, cpT, Params>;
    using VK0 = libsnark::r1cs_lattice_snark_verification_key<ppT, cpT, Params>;
    std::unique_ptr<CRS0> crs0;
    std::unique_ptr<VK0> vk0;
    ::vfhe::ensure_crs<ppT, cpT, Params>(crs0, vk0, [&] { return pb.get_constraint_system(); },
                                         &_ports);
    return true;
  }

  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t b = 0; b < B; ++b)
      pb.val(bd.xb[j][b]) = X[j].bit(b) ? FieldT::one() : FieldT::zero();
    ::vfhe::prefix_ge_witness<FieldT>(
        pb, bd.eq[j], [&, j](std::size_t k) { return X[j].bit(k); }, mbit, B);
  }
  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cout << "[LatticeZKSink] " << tag << " " << which << " is_satisfied=0\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), 0);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  using CRS = libsnark::r1cs_lattice_snark_crs<ppT, cpT, Params>;
  using VK = libsnark::r1cs_lattice_snark_verification_key<ppT, cpT, Params>;
  // Route through ensure_crs so this obeys the untrusted-prover policy: LOAD the CRS
  // from the trusted-setup store (FNV disk cache, keyed by the R1CS content hash);
  // generate it ONLY under gen-only pre-bake; abort at prove time if it is missing.
  // (Was a local generate-every-time CRS — on-demand generation, now removed.)
  std::unique_ptr<CRS> crs;
  std::unique_ptr<VK> vk;
  ::vfhe::ensure_crs<ppT, cpT, Params>(crs, vk, [&] { return pb.get_constraint_system(); },
                                       &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(*crs, pb.primary_input(), pb.auxiliary_input());
  // Publish + persist. limb 0: the range board lives in the big field addressed by
  // the q0 slot and has no per-limb identity of its own -- its net is the limb-free
  // Shared one, and the manifest dispatches it at limb 0.
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), 0, proof);
  std::cout << "[LatticeZKSink] " << tag << " " << which << " proof=OK"
            << " ports=" << _ports.ports.size()
            << (_ports.total ? " (total)" : " (INCOMPLETE)") << "\n";
  return true;
}

// modinv64 — modular inverse of a 64-bit residue (for the Garner CRT witness).
static inline std::uint64_t modinv64(std::uint64_t a, std::uint64_t m) {
  long long t=0,nt=1,r=m,nr=a%m; while(nr){long long q=r/nr,tmp=t-q*nt;t=nt;nt=tmp;tmp=r-q*nr;r=nr;nr=tmp;} if(t<0)t+=m; return (std::uint64_t)t;
}

// garner_crt — reconstruct X ∈ [0, ∏mod) from residues (res_v + half) mod mod_v.
static inline u256 garner_crt(const std::uint64_t *res, std::size_t n,
                              const std::uint64_t *mod, const u256 &half) {
  std::uint64_t a0 = (half.mod_u64(mod[0]) + res[0]) % mod[0];
  u256 x = u256::from_u64(a0), m = u256::from_u64(mod[0]);
  for (std::size_t v = 1; v < n; ++v) {
    std::uint64_t av = (half.mod_u64(mod[v]) + res[v]) % mod[v];
    std::uint64_t mmod = m.mod_u64(mod[v]), xmod = x.mod_u64(mod[v]);
    std::uint64_t diff = (av + mod[v] - xmod) % mod[v];
    std::uint64_t t = (std::uint64_t)(((unsigned __int128)diff * modinv64(mmod, mod[v])) % mod[v]);
    u256 mt = m; mt.mul_u64(t); x.add(mt);
    m.mul_u64(mod[v]);
  }
  return x;
}

// range_nck — how many of the N coefficients a range board covers.
//
// HECATE_MPRANGE_NCK trades soundness coverage for CRS cost, and a capped run has
// to SAY so: the factor proofs publish X bits for all N coefficients while the
// closer ranges over a prefix, so the uncovered ones keep exactly the freedom the
// closer exists to remove. It is now visible either way -- the Shared nets the
// range board does not reach stay restated-once, which the verifier reports as
// `shared > shared_bound` and rejects -- but silence here would still make a
// deliberate cap look like a bug at verify time rather than a choice made here.
inline std::size_t range_nck(std::size_t N, const char *what) {
  const char *env = std::getenv("HECATE_MPRANGE_NCK");
  if (!env) return N;
  const std::size_t nck = (std::size_t)std::strtoull(env, nullptr, 10);
  if (nck < N)
    std::cerr << "[LatticeZKSink] " << what << ": HECATE_MPRANGE_NCK caps the "
                 "big-field range at " << nck << "/" << N
              << " coefficients -- the remaining " << (N - nck)
              << " shared X value(s) stay UNCLOSED (verify will report them as "
                 "restated by a single proof)\n";
  return nck;
}

// prove_relin_multip_range_x — the X<P big-field soundness-closer for the multi-P
// key-switch's mod-down half.
//
// The per-factor F_q proofs bind divround = X mod q_i to a shared bit
// decomposition, but only X < P forces those bits to describe ONE integer — and no
// small FHE-prime field can range-check a ~nP·61-bit number. This reconstructs the
// SAME X (u256, nP=4 ⇒ ~244-bit) and proves the bound over it.
//
// SPLIT FROM THE DIGIT CLOSER. Both used to run under one MPRANGE dispatch, which
// meant d+1 different constraint systems addressed by one crs_id — fine while every
// key came from the runtime FNV cache, a hard abort under crs-plan addressing. They
// are now separate manifest lines (MPRANGEX / MPRANGED_I<i>), so each has its own
// key identity through the derivation the plan and the prover share.
template <class ppT, class cpT, class Params>
bool prove_relin_multip_range_x(const std::uint8_t *raw, const MpShape &shape,
                                ProverContext<ppT, cpT, Params> &ctx,
                                std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr) {
  ctx.ensure_params();
  const std::size_t N=shape.N, L=shape.L, nP=shape.nP, d=shape.k, ctOut=2;
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4+L+nP)*8;
  auto g = ::vfhe::layout_relin_multip(N, L, nP, d, 2);
  const std::uint64_t *advp = g_crs_only ? nullptr
      : reinterpret_cast<const std::uint64_t*>(buf + g.md_advice_byte_offset);
  const std::vector<std::uint64_t> &Pp = shape.P;
  const u256 P = u256::product(Pp.data(), nP);
  const u256 PHalf = P.shr1();
  const std::size_t B = P.bitlen();
  const std::size_t nck = range_nck(N, "relin-multip X<P");
  std::vector<std::uint8_t> *xb = nullptr;
  if (chain_out) { xb = &(*chain_out)["X"]; xb->assign(ctOut * N * B, 0); }
  // ONE board over BOTH components, group-major: "xbits.<k>.<j>" is the net the
  // mod-down factor proofs already publish those bits under, and the group is part
  // of the port map, so a board per component would present a different layout
  // under the same key and be rejected as unauthenticated. crs_only: only (n, P)
  // size the board, so hand it the empty witness and let it cut to CRS gen.
  if (g_crs_only)
    return prove_wide_range<ppT,cpT,Params>(std::vector<u256>(ctOut * nck), P,
                                            "relin-multip X<P range comps=", ctOut,
                                            "xbits", nck);
  std::vector<u256> X;
  X.reserve(ctOut * nck);
  for(std::size_t k=0;k<ctOut;++k){
    for(std::size_t s=0;s<N;++s){
      std::uint64_t res[4]; for(std::size_t v=0;v<nP;++v) res[v]=advp[(k*nP+v)*N+s];
      const u256 x = garner_crt(res, nP, Pp.data(), PHalf);
      if (xb) for(std::size_t b=0;b<B;++b) (*xb)[(k*N+s)*B+b]=x.bit(b)?1:0;
      // The chain commitment covers all N; the range PROOF covers the prefix.
      if (s < nck) X.push_back(x);
    }
  }
  // (No CHAIN_ONLY cut here: prove_wide_range makes it itself, AFTER writing the
  // board's statement -- the closer's bits are the other restatement of every X
  // the factor boards publish, so a keyless sweep that skipped it saw the X nets
  // restated in fewer fields than a real run presents.)
  return prove_wide_range<ppT,cpT,Params>(X, P, "relin-multip X<P range comps=",
                                          ctOut, "xbits", nck);
}

// prove_relin_multip_range_digit — the mod-UP half's closer for ONE digit:
// digit_i < ∏(the Q primes digit i decomposes over). Its width Bd is the bit length
// of that group product, and the groups differ (the last one is short), which is
// why each digit is its own board, its own manifest line and its own key.
template <class ppT, class cpT, class Params>
bool prove_relin_multip_range_digit(std::size_t di, const std::uint8_t *raw,
                                    const MpShape &shape,
                                    ProverContext<ppT, cpT, Params> &ctx,
                                    std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr) {
  ctx.ensure_params();
  const std::size_t N=shape.N, L=shape.L, nP=shape.nP, d=shape.k;
  if (di >= d) {
    std::cerr << "[LatticeZKSink] MPRANGED digit " << di << " out of range (d=" << d
              << ")\n";
    return false;
  }
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4+L+nP)*8;
  auto g = ::vfhe::layout_relin_multip(N, L, nP, d, 2);
  const std::uint64_t *mc = g_crs_only ? nullptr
      : reinterpret_cast<const std::uint64_t*>(buf + g.modup_coeff_byte_offset);
  const std::vector<std::uint64_t> &Qp = shape.Q;
  const std::size_t nck = range_nck(N, "relin-multip digit");
  const std::size_t g0=di*nP, gn=((di+1)*nP<L?(di+1)*nP:L)-g0;
  // Mirrors prove_relin_multip_digit: where the shape carries ModUp's true digit
  // bound (_W), this digit is NOT group-bounded -- ModUp does not decompose --
  // so range it against that bound and reconstruct from a PREFIX of the Q
  // factors wide enough to pin a value that big. The two boards must agree
  // exactly: this one proves the range of the very integer that one binds.
  const bool modup_bounded = shape.digit_bound != 0;
  std::size_t rg0 = g0, rgn = gn;
  u256 grp, gH;
  if (modup_bounded) {
    gH = u256::from_u64(shape.digit_bound);
    grp = gH; grp.add(gH);
    rg0 = 0; rgn = 0;
    u256 m = u256::from_u64(1);
    while (rgn < L && m.bitlen() <= grp.bitlen()) { m.mul_u64(Qp[rgn]); ++rgn; }
  } else {
    grp = u256::product(Qp.data()+g0, gn);
    gH = digit_group_offset(grp, gn);  // the digit board's offset, exactly
  }
  const std::size_t Bd = grp.bitlen();
  // group_base = di: this board proves ONE digit and must name its bits
  // "dbits.<di>.<j>". Each digit already has its own key (the "_I" token), so the
  // per-digit layout is consistent with the per-digit crs_id.
  if (g_crs_only)
    return prove_wide_range<ppT,cpT,Params>(std::vector<u256>(nck), grp,
                                            "relin-multip digit range i=", di,
                                            "dbits", nck, di);
  std::vector<u256> Dall(N);
  std::vector<std::uint8_t> *db = nullptr;
  if (chain_out) { db = &(*chain_out)["D"+std::to_string(di)]; db->assign(N*Bd, 0); }
  std::vector<std::uint64_t> res(rgn);
  for(std::size_t s=0;s<N;++s){
    for(std::size_t v=0;v<rgn;++v) res[v]=mc[((rg0+v)*d+di)*N+s];
    Dall[s]=garner_crt(res.data(), rgn, Qp.data()+rg0, gH);
    if (db) for(std::size_t b=0;b<Bd;++b) (*db)[s*Bd+b]=Dall[s].bit(b)?1:0;
  }
  // (CHAIN_ONLY is cut inside prove_wide_range, after the statement is written.)
  std::vector<u256> D(Dall.begin(), Dall.begin()+nck);
  // "dbits.<i>.<j>": the net mpks_nonboundary_ports gives the same decomposition on
  // every factor board of this key-switch.
  return prove_wide_range<ppT,cpT,Params>(D, grp, "relin-multip digit range i=", di,
                                          "dbits", nck, di);
}

// prove_moddown_range — the X<P big-field closer for a standalone ÷P mod-down
// (layout_moddown_p). Reconstructs X = centered CRT of the nP advice residues per
// component (the SAME X prove_moddown's per-factor proofs bind X mod q against) and
// runs prove_wide_range. HECATE_MPRANGE_NCK caps coeffs (default N).
template <class ppT, class cpT, class Params>
bool prove_moddown_range(const std::uint8_t *raw, const MpShape &shape,
                         ProverContext<ppT, cpT, Params> &ctx,
                         std::map<std::string, std::vector<std::uint8_t>> *chain_out = nullptr) {
  ctx.ensure_params();
  const std::size_t N=shape.N, L=shape.L, nP=shape.nP, nComp=shape.k;
  const std::uint8_t *buf = g_crs_only ? nullptr : raw + (4+L+nP)*8;
  auto g = ::vfhe::layout_moddown_p(N, L, nP, nComp);
  const std::uint64_t *advp = g_crs_only ? nullptr
      : reinterpret_cast<const std::uint64_t*>(buf + g.advice_byte_offset);
  const std::vector<std::uint64_t> &Pp = shape.P;
  const u256 P = u256::product(Pp.data(), nP);
  const u256 PHalf = P.shr1();
  const std::size_t B = P.bitlen();
  const std::size_t nck = range_nck(N, "moddown X<P");
  std::vector<std::uint8_t> *xb = nullptr;
  if (chain_out) { xb = &(*chain_out)["X"]; xb->assign(nComp * N * B, 0); }
  // ONE board over every component, group-major, exactly as the key-switch's X<P
  // closer above: the "xbits.<c>.<j>" group is part of the port map, and nComp is a
  // crs_id determinant (the key's "_C" token), so layout and key stay in step.
  bool ok=true;
  if (g_crs_only) {  // board sized by (n, P) alone -- no witness needed
    ok = prove_wide_range<ppT,cpT,Params>(std::vector<u256>(nComp * nck), P,
                                          "moddown X<P range comps=", nComp,
                                          "xbits", nck);
  } else {
    std::vector<u256> X;
    X.reserve(nComp * nck);
    for(std::size_t c=0;c<nComp;++c){
      for(std::size_t s=0;s<N;++s){
        std::uint64_t res[4]; for(std::size_t v=0;v<nP;++v) res[v]=advp[(c*nP+v)*N+s];
        const u256 x = garner_crt(res, nP, Pp.data(), PHalf);
        if (xb) for(std::size_t b=0;b<B;++b) (*xb)[(c*N+s)*B+b]=x.bit(b)?1:0;
        // The range PROOF caps at nck (CRS cost); the chain commitment covers all N.
        if (s < nck) X.push_back(x);
      }
    }
    // (CHAIN_ONLY is cut inside prove_wide_range, after the statement is written.)
    ok = prove_wide_range<ppT,cpT,Params>(X, P, "moddown X<P range comps=", nComp,
                                          "xbits", nck);
  }
  return ok;
}

// Magic statics: each context is constructed on first use (post-main), so we
// avoid the static-init-order issue with libsnark globals like
// libff::Fr<...>::root_of_unity. Separate caches per op kind because the
// R1CS shape (and thus CRS) differs.
// Keyed by (side, centering strictness). The producing board (wrap 0) and the
// consuming board (wrap q0 + the baked centering comparison) are different
// systems, and V[0]'s `a >= q0>>1` and V[1]'s `a > q0>>1` bake different
// constants — so all four must have their own cache slot. ensure_crs returns
// early on a populated context, so a shared slot would silently prove against
// another board's key without ever reaching the fnv comparison. Mirrors the
// crs_id variants ("prodc0" / "consc1" / ...) in CrsPlan.h.
inline std::uint32_t modup_ctx_key(bool producing, bool strict) {
  return (producing ? 2u : 0u) | (strict ? 1u : 0u);
}

template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_sub_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_intt_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_modup_ctx(std::uint32_t key) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[key];
}
// Per-matrix-step CRS: the linear-transform gadget bakes that step's plaintext
// diagonals into the constraints, so each DFT matrix step (step_key) gets its
// own CRS. step_key also discriminates the diagonal count K (different R1CS).
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_lintrans_ctx(std::uint32_t step_key) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[step_key];
}
// Per-matrix-step CRS: the permute-accumulate gadget bakes that step's
// automorphism index maps into the constraints (which variable each term
// selects), so each DFT matrix step (step_key) gets its own CRS. step_key also
// discriminates the giant-step count G (different R1CS).
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_permaccum_ctx(std::uint32_t step_key) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[step_key];
}
// Multi-P key-switch per-factor CRS, keyed by (d, role): the Q-factor circuit
// (MAC + mod-down + mod-up) and the P-factor circuit (MAC + advice tie + mod-up)
// have different R1CS shapes, and the digit count d sizes the MAC. A given prime's
// ppT only ever plays one role (Q/P sets are disjoint), so one cache per ppT
// suffices; key by d*2+role for safety across param sets.
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_relin_multip_ctx(std::uint32_t key) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[key];
}
// SPLIT digit-proof CRS (Option A), keyed by digit index `di` within the factor's
// field — di fixes the in-group primes (hence the binding-circuit size Bd) for a
// given catalog chain, so the d digit-proofs of every factor/rotation in that field
// reuse this CRS. The circuit is ~1 NTT (2^25 domain), so unlike the monolith it
// fits the 28-bit primes' 2-adicity (s=25) on the native GPU path.
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_relin_multip_digit_ctx(std::uint32_t di) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[di];
}
// SPLIT combine-proof CRS, keyed by (component k, Q/P role) — the Q combine (mod-down
// CT_NTT + ks + output perm) and the P combine (GS_INTT advice tie) differ; one CT_NTT
// per component → 2^25 domain. Shared across all factors of a role in this field.
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_relin_multip_combine_ctx(std::uint32_t key) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[key];
}
// Baby-rotation combine: one constraint per coefficient, so the only determinants
// are the digit count, the component and whether this factor carries the P*c0 term.
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_baby_combine_ctx(std::uint32_t key) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[key];
}
// Big-field range proofs (X<P, digit<grp) resolve their CRS by crs_id inside
// prove_wide_range -- one key per board SHAPE, which is why MPRANGEX and each
// MPRANGED digit are separate topology keys. This ctx only carries the field init
// (ensure_params); it holds no CRS of its own.
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_relin_multip_range_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}
// ÷P mod-down per-factor CRS, keyed by (nComp, role) — the Q-factor circuit
// (CT_NTT + divround/ks) and the P-factor circuit (advice tie) differ, and nComp
// (1 inner-sum / 2 accumulate) sizes the component count.
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_moddown_ctx(std::uint32_t key) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[key];
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_add_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_negate_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_modswitch_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_mul_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}
// PER-DROPPED-PRIME CRS, for the same reason get_modup_ctx/get_lintrans_ctx are
// keyed: the rescale board BAKES q_last -- as the RnsDigitBinding wrap_modulus and,
// through rns_binding_u_bits(q_last), as the binding WIDTH. Two rescales at the same
// surviving limb that drop different primes are therefore different R1CS.
//
// With a single unkeyed static they shared one ProverContext, and ensure_crs's
// `if (crs) return;` fast path does not re-check the held key against the `cs` it is
// handed -- so whichever shape proved first pinned its CRS and every later shape was
// proved against the WRONG key. The witness still satisfies its own R1CS, so the
// prover's self-check passes and the failure only surfaces at the verifier as
// "QAP divisibility check failed".
//
// It bites exactly where a limb sees more than one dropped-prime width. On the
// uniform 2^13/6-limb chain, Atapoor's rescales drop Q17 (u31) at mod_count=3 and
// Q18/Q19 (u32) at mod_count=4/5; limbs 0..2 see both and limbs 3..4 see only u32 --
// which is precisely the 18 failing / 9 passing u32 split that found this.
//
// Keyed by q_last, not by u_bits: equal widths do not imply equal boards (the wrap
// modulus is the prime itself), and the batch collector keys on ProverContext
// ADDRESS, so distinct contexts also keep distinct shapes out of one batch.
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_rescale_ctx(std::uint64_t q_last) {
  // Guarded: rescale proofs run concurrently across the GPU pool, and a bare
  // std::map insert from several workers at once is a data race. ensure_crs takes
  // its own lock for the load; this one only covers the lookup.
  static std::map<std::uint64_t, ProverContext<ppT, cpT, Params>> m;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  return m[q_last];
}
// mulcp (pointwise multiply) and addcp (component-0 add) have distinct R1CS
// shapes, so each gets its own CRS cache.
//
// Keyed by the ciphertext COMPONENT count (_C<n>): a one-polynomial plaintext
// multiply (ModUp's message-ratio scaling of c0, its V[1] digit scaling) is a
// different R1CS from the two-component one, with its own crs_id (mulcp__..__c1).
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_mulcp_ctx(std::size_t ct = 2) {
  static std::map<std::size_t, ProverContext<ppT, cpT, Params>> m;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  return m[ct];
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_addcp_ctx(std::size_t ct = 2) {
  static std::map<std::size_t, ProverContext<ppT, cpT, Params>> m;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  return m[ct];
}
// Two CRS caches for relin: the base-limb circuit (mod-up NTT + MAC + mod-down)
// and the P-factor circuit (mod-up NTT + MAC) have different R1CS shapes. Unlike
// add/mul/rescale (level-independent), the key-switch circuit's size scales with
// the op's level (the decomposition has mod_count digits), so the CRS must be
// cached per (field, mod_count) -- otherwise a multi-level circuit reuses a
// mismatched CRS. (rotate shares these caches: its R1CS is byte-identical.)
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_relin_base_ctx(std::uint32_t mod_count) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[mod_count];
}
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_relin_p_ctx(std::uint32_t mod_count) {
  static std::map<std::uint32_t, ProverContext<ppT, cpT, Params>> m;
  return m[mod_count];
}

// CKKS cipher-cipher multiplication R1CS over one limb. The trace buffer
// contains size-2 operands (a, b) and a size-3 result c (tensor product,
// pre-relinearization). In NTT form, per slot i:
//   c_0[i] = a_0[i] * b_0[i]
//   c_1[i] = a_0[i] * b_1[i] + a_1[i] * b_0[i]
//   c_2[i] = a_1[i] * b_1[i]
// Encoded as 5 constraints per coefficient: 4 mul + 1 linear (cross sum).
template <typename ppT, typename cpT, typename Params>
bool prove_multiplication(std::uint32_t limb_index, std::uint32_t mod_count,
                          const std::uint8_t *buf,
                          ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();

  const std::size_t bytes_per_poly =
      kN * static_cast<std::size_t>(mod_count) * sizeof(std::uint64_t);
  const std::size_t operand0_off = 0;
  const std::size_t operand1_off = kCtSize * bytes_per_poly;
  const std::size_t result_off = 2 * kCtSize * bytes_per_poly;
  auto limb_ptr = [&](std::size_t base_off, std::size_t poly_index) {
    return reinterpret_cast<const std::uint64_t *>(
        buf + base_off + poly_index * bytes_per_poly +
        static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t));
  };

  libsnark::protoboard<FieldT> pb;
  auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                ? pbgen::lattigo::gen_board_mul<FieldT>(pb, kN)
                : pbgen::seal::gen_board_mul<FieldT>(pb, kN);

  // crs_only: pure symbolic tensor-product constraints — generate + stop.
  // Boundary port map for this board (ConnectSpec.h): persisted into the
  // key's meta at keygen, and used on the PROVE path to digest this proof's
  // boundary ciphertexts out of its verified statement.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  const std::uint64_t *a0d = limb_ptr(operand0_off, 0);
  const std::uint64_t *a1d = limb_ptr(operand0_off, 1);
  const std::uint64_t *b0d = limb_ptr(operand1_off, 0);
  const std::uint64_t *b1d = limb_ptr(operand1_off, 1);
  const std::uint64_t *c0d = limb_ptr(result_off, 0);
  const std::uint64_t *c1d = limb_ptr(result_off, 1);
  const std::uint64_t *c2d = limb_ptr(result_off, 2);
  for (std::size_t i = 0; i < kN; ++i) {
    pb.val(bd.a0[i]) = FieldT(a0d[i]);
    pb.val(bd.a1[i]) = FieldT(a1d[i]);
    pb.val(bd.b0[i]) = FieldT(b0d[i]);
    pb.val(bd.b1[i]) = FieldT(b1d[i]);
    pb.val(bd.c0[i]) = FieldT(c0d[i]);
    pb.val(bd.c1[i]) = FieldT(c1d[i]);
    pb.val(bd.c2[i]) = FieldT(c2d[i]);
    pb.val(bd.t01[i]) = pb.val(bd.a0[i]) * pb.val(bd.b1[i]);
    pb.val(bd.t10[i]) = pb.val(bd.a1[i]) * pb.val(bd.b0[i]);
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] mul R1CS not satisfied for limb "
              << limb_index << "\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;

  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);

  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  std::cout << "[LatticeZKSink] limb " << limb_index
            << " prime=" << Params::p_int
            << " op=mul proof=OK" << "\n";
  return true;
}

// CKKS rescale (rescale_to_next), one proof per SURVIVING limb i in field q_i.
// Mirrors the kept-limb branch of multi-GPU-vFHE's rescale composite: it proves
// the forward NTT that re-encodes the dropped limb's contribution (delta_i)
// into limb i's evaluation domain, then the divide-by-q_last arithmetic that
// produces the rescaled coefficient. Per ciphertext component p in {0,1}:
//   ntt_p  = NTT(delta_p)                       [CT_NTT_gadget over NTT scratch]
//   inv_q * (operand_p - ntt_p) = result_p      [rescale arithmetic]
// delta_p (divide-and-round coeff output), operand_p, result_p and inv_q are
// public inputs; the dumped per-stage NTT scratch supplies the gadget witness.
// (The dropped-limb iNTT lives in q_last's field, so it is bound by a separate
// proof there, not here -- same factoring as the reference.)
template <typename ppT, typename cpT, typename Params>
bool prove_rescale(std::uint32_t limb_index, std::uint32_t mod_count,
                   std::uint64_t q_last, const std::uint8_t *buf,
                   ProverContext<ppT, cpT, Params> &ctx,
                   std::uint64_t q_self) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();

  // mod_count is the surviving (output) limb count; the operand had one more.
  const std::size_t out_limbs = static_cast<std::size_t>(mod_count);
  const std::size_t in_limbs = out_limbs + 1;
  const ::vfhe::TraceParams tp{kN, in_limbs, 0};
  const ::vfhe::RescaleTraceLayout L = ::vfhe::layout_rescale(tp, kCtSize);
  const std::size_t stages = L.stages;
  const std::size_t i = static_cast<std::size_t>(limb_index);

  auto u64 = [&](std::size_t byte_off) {
    return reinterpret_cast<const std::uint64_t *>(buf + byte_off);
  };
  auto operand_ptr = [&](std::size_t p) {  // [comp][in_limb][coeff]
    return u64(L.operand_byte_offset) + (p * in_limbs + i) * kN;
  };
  auto delta_ptr = [&](std::size_t p) {  // [comp][out_limb][coeff]
    return u64(L.divround_coeff_byte_offset) + (p * out_limbs + i) * kN;
  };
  auto ntt_stage_ptr = [&](std::size_t p, std::size_t s) {  // [comp][out][stage]
    return u64(L.ntt_scratch_byte_offset) +
           ((p * out_limbs + i) * stages + s) * kN;
  };
  auto result_ptr = [&](std::size_t p) {  // [comp][out_limb][coeff]
    return u64(L.result_byte_offset) + (p * out_limbs + i) * kN;
  };
  // Dropped limb in coefficient form (c_last = iNTT(operand_last)) — the SHARED
  // integer whose bit-decomposition every surviving limb and the producing-side
  // F_{q_last} proof must agree on. One poly per ct component (dropped_limbs=1).
  auto advice_ptr = [&](std::size_t p) {
    return u64(L.advice_byte_offset) + p * kN;
  };

  std::vector<std::vector<std::uint64_t>> stages0(stages), stages1(stages);
  if (!g_crs_only) {
    for (std::size_t s = 0; s < stages; ++s) {
      const std::uint64_t *p0 = ntt_stage_ptr(0, s);
      const std::uint64_t *p1 = ntt_stage_ptr(1, s);
      stages0[s].assign(p0, p0 + kN);
      stages1[s].assign(p1, p1 + kN);
    }
  }

  // Recover SEAL's 2N-th root psi mod q from the last two forward-NTT stages:
  // the deepest stage's group-0 twiddle is psi^1, with X_out-Y_out = 2*Y_in*psi.
  // Y_in == 0 (a degenerate coefficient pattern, e.g. a ciphertext component
  // derived from a multiply-by-0) makes this component uninformative, so try
  // both components, and reuse the ctx-cached value once a good psi is known --
  // psi is a field constant and the CRS bakes it, so it must be identical across
  // every proof sharing this ctx.
  auto recover_psi = [&](const std::vector<std::vector<std::uint64_t>> &st)
      -> FieldT {
    if (stages < 2) return FieldT::zero();
    FieldT X_out(st[stages - 1][0]), Y_out(st[stages - 1][1]),
        Y_in(st[stages - 2][1]);
    FieldT den = Y_in + Y_in;
    return den != FieldT::zero() ? (X_out - Y_out) * den.inverse()
                                 : FieldT::zero();
  };
  // psi is now DERIVED from (kN, q_self, backend) — a compile-time constant per
  // prime — so it is available even for a degenerate (all-zero) trace, and the
  // CRS/prove use the identical root. We still recover it from the trace to
  // assert the derivation matches the backend's actual NTT root.
  FieldT psi_trace = g_crs_only ? FieldT::zero() : recover_psi(stages0);
  if (!g_crs_only && psi_trace == FieldT::zero()) psi_trace = recover_psi(stages1);
  const FieldT psi = resolve_psi(q_self, psi_trace, "rescale", limb_index, kN);
  ctx.cached_psi = psi;
  ctx.psi_set = true;

  // The kept-limb rescale board (CT_NTT with derived psi + RnsDigitBinding with
  // q_last-derived wrap width) is backend-invariant given psi/q_last, so both
  // backends build the identical constraints — the wrappers differ only in name.
  libsnark::protoboard<FieldT> pb;
  // The binding recomposes the DROPPED prime's residue, so its width is
  // bitlen(q_last) -- not a chain-wide maximum. chain_max_u_bits() scans only the
  // catalog's NOMINALLY-28-bit Q slots and returns 32; that is right for a uniform
  // 28-bit chain, where it is within a bit of every dropped prime, but a bootstrap
  // chain drops 39/56/60-bit primes and the honest value then does not fit at all
  // -- every ctos_rs_* board was unsatisfiable for that reason. (The binding now
  // also constrains wrap == [bits >= q_last - (q_last>>1)] and bits < q_last, so the
  // exact prime -- not just its width -- is baked, and rides in the key as _D<slot>;
  // see gen_board_rescale.) The width is
  // identical on the crs_only and prove paths (q_last is a public input either
  // way) and rides in the topology key as _U<bits> so the crs id separates it.
  const std::size_t rs_u_bits =
      static_cast<std::size_t>(::vfhe::rns_binding_u_bits(q_last));
  auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                ? pbgen::lattigo::gen_board_rescale<FieldT>(pb, kN, psi, q_last,
                                                            rs_u_bits)
                : pbgen::seal::gen_board_rescale<FieldT>(pb, kN, psi, q_last,
                                                         rs_u_bits);

  // crs_only: the kept-limb constraint shape is complete (CT_NTT with derived
  // psi + RnsDigitBinding with catalog-derived q_last). Generate + stop; the
  // divide-and-round witness and the dropped-side proof need the trace. (The
  // dropped-side CRS is not pre-baked today either — the genonly throw exits
  // before it — so this matches existing behavior.)
  // Boundary port map for this board (ConnectSpec.h): persisted into the
  // key's meta at keygen, and used on the PROVE path to digest this proof's
  // boundary ciphertexts out of its verified statement.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
    return true;
  }

  const std::uint64_t *d0 = delta_ptr(0), *d1 = delta_ptr(1);
  const std::uint64_t *o0 = operand_ptr(0), *o1 = operand_ptr(1);
  const std::uint64_t *r0 = result_ptr(0), *r1 = result_ptr(1);
  for (std::size_t j = 0; j < kN; ++j) {
    pb.val(bd.delta0[j]) = FieldT(d0[j]);
    pb.val(bd.delta1[j]) = FieldT(d1[j]);
    pb.val(bd.op0[j]) = FieldT(o0[j]);
    pb.val(bd.op1[j]) = FieldT(o1[j]);
    pb.val(bd.res0[j]) = FieldT(r0[j]);
    pb.val(bd.res1[j]) = FieldT(r1[j]);
  }
  bd.g0->generate_r1cs_witness_from_trace(stages0);
  bd.g1->generate_r1cs_witness_from_trace(stages1);
  // Fill the public bit-witness from the SHARED dropped-limb integer c_last
  // (advice region), NOT this field's delta — so the bits are byte-identical
  // across all surviving limbs and the producing proof. The recomposition
  // constraint then forces delta_i = (Σ bits·2^k) mod q_i = [c_last]_{q_i}.
  bd.bind0->assign_bits_from_shared(advice_ptr(0));
  bd.bind1->assign_bits_from_shared(advice_ptr(1));

  // inv_q = q_last^{-1} mod q_i, recovered from any coefficient whose
  // (operand - ntt_out) is invertible; the same inverse satisfies every j.
  FieldT inv = FieldT::zero();
  bool found = false;
  for (std::size_t j = 0; j < kN && !found; ++j) {
    FieldT d = pb.val(bd.op0[j]) - pb.val(bd.ntt0[j]);
    if (d != FieldT::zero()) { inv = pb.val(bd.res0[j]) * d.inverse(); found = true; }
  }
  for (std::size_t j = 0; j < kN && !found; ++j) {
    FieldT d = pb.val(bd.op1[j]) - pb.val(bd.ntt1[j]);
    if (d != FieldT::zero()) { inv = pb.val(bd.res1[j]) * d.inverse(); found = true; }
  }
  pb.val(bd.inv_q) = inv;

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] rescale R1CS not satisfied for limb "
              << limb_index << "\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;

  // BATCHABLE: rescale is one of the three ops the scheduler groups per key, so
  // the tail goes through prove_or_defer (proves now, or parks the witness for
  // the open batch and reports at the flush).
  return prove_or_defer<ppT, cpT, Params>(
      ctx, pb, _ports, limb_index,
      "[LatticeZKSink] limb " + std::to_string(limb_index) +
          " prime=" + std::to_string(Params::p_int) + " op=rescale");
}

// Separate CRS cache for the rescale producing-side proof (its R1CS shape — GS
// iNTT + bit-decomposition — differs from the kept-limb circuit).
template <typename ppT, typename cpT, typename Params>
ProverContext<ppT, cpT, Params> &get_rescale_drop_ctx() {
  static ProverContext<ppT, cpT, Params> ctx;
  return ctx;
}

// PRODUCING-SIDE binding for rescale, run ONCE per op in the DROPPED prime's
// field F_{q_last}. Per ct component p it ties the shared divide-and-round
// integer c_last (the `advice` region the surviving-limb proofs decompose) to
// the dropped operand limb that is already bound upstream:
//   gs_out_p = iNTT(operand_last_p)   [GS_INTT, witnessed from intt_scratch]
//   gs_out_p = Σ_k bits_p[k]·2^k      [RnsDigitBinding; bits filled from advice]
// operand_last_p (eval) and bits_p are PUBLIC; bits_p are byte-identical to the
// surviving-limb proofs (same advice source). This is what makes the kept-limb
// proofs authentic: delta_i is pinned to [c_last]_{q_i} with c_last =
// iNTT(operand_last), up to the ±1-prime approximate relaxation. is_satisfied
// also self-checks the GS_INTT N^{-1} normalisation (gs_out must equal advice).
template <typename ppT, typename cpT, typename Params>
bool prove_rescale_dropped(std::uint32_t mod_count, std::uint64_t q_last,
                           const std::uint8_t *buf,
                           ProverContext<ppT, cpT, Params> &ctx) {
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();

  // crs_only: the producing-side board (GS_INTT + c_last bit-binding at the
  // DROPPED prime's width) is a pure function of kN/ctSize/psi_inv/q_last — and
  // psi_inv is DERIVED from q_last (this proof's own dropped-prime field) via
  // resolve_psi_inv, not read from the trace. So the CRS builds with NO trace,
  // exactly like the kept-side rescale and rotate. Its key is addressed by the
  // dropped prime's field (crs_id rescale_dropped__<slot>), set by the caller.
  if (g_crs_only) {
    const FieldT psi_inv =
        resolve_psi_inv(q_last, FieldT::zero(), "rescale_dropped", 0, kN);
    libsnark::protoboard<FieldT> pb;
    auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                  ? pbgen::lattigo::gen_board_rescale_dropped<FieldT>(
                        pb, kN, kCtSize, psi_inv,
                        ::vfhe::rns_binding_u_bits(q_last), q_last)
                  : pbgen::seal::gen_board_rescale_dropped<FieldT>(
                        pb, kN, kCtSize, psi_inv,
                        ::vfhe::rns_binding_u_bits(q_last), q_last);
    const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);
    return true;
  }

  const std::size_t out_limbs = static_cast<std::size_t>(mod_count);
  const std::size_t in_limbs = out_limbs + 1;
  const std::size_t dropped = out_limbs;  // operand's dropped (last) limb index
  const ::vfhe::TraceParams tp{kN, in_limbs, 0};
  const ::vfhe::RescaleTraceLayout L = ::vfhe::layout_rescale(tp, kCtSize);
  const std::size_t stages = L.stages;

  auto u64 = [&](std::size_t off) {
    return reinterpret_cast<const std::uint64_t *>(buf + off);
  };
  auto opl = [&](std::size_t p) {  // dropped limb, eval form
    return u64(L.operand_byte_offset) + (p * in_limbs + dropped) * kN;
  };
  auto advice = [&](std::size_t p) {  // dropped limb, coeff form (= c_last)
    return u64(L.advice_byte_offset) + p * kN;
  };
  auto intt_stage = [&](std::size_t p, std::size_t s) {  // [comp][stage]
    return u64(L.intt_scratch_byte_offset) + (p * stages + s) * kN;
  };

  // Recover SEAL's inverse 2N-th root psi_inv in q_last's field from the first
  // GS stage: butterfly 0 gives intt_stage0[1] = (in[0] - in[1])·psi_inv.
  auto recover_psi_inv = [&](std::size_t p) -> FieldT {
    const std::uint64_t *in = opl(p);
    const std::uint64_t *s0 = intt_stage(p, 0);
    FieldT den = FieldT(in[0]) - FieldT(in[1]);
    return den != FieldT::zero() ? FieldT(s0[1]) * den.inverse() : FieldT::zero();
  };
  // psi_inv is the inverse 2N-th root of the DROPPED prime's field (q_last, this
  // proof's own field) — DERIVED from params and asserted against the trace.
  FieldT psi_inv_trace = recover_psi_inv(0);
  if (psi_inv_trace == FieldT::zero()) psi_inv_trace = recover_psi_inv(1);
  FieldT psi_inv = resolve_psi_inv(q_last, psi_inv_trace, "rescale_dropped", 0, kN);
  ctx.cached_psi = psi_inv;
  ctx.psi_set = true;

  // Producing-side rescale board (GS_INTT + c_last bit-binding, wrap=0) is
  // backend-invariant given psi_inv/q_last.
  libsnark::protoboard<FieldT> pb;
  auto bd = (g_psi_backend == PsiBackend::LATTIGO)
                ? pbgen::lattigo::gen_board_rescale_dropped<FieldT>(
                      pb, kN, kCtSize, psi_inv,
                        ::vfhe::rns_binding_u_bits(q_last), q_last)
                : pbgen::seal::gen_board_rescale_dropped<FieldT>(
                      pb, kN, kCtSize, psi_inv,
                        ::vfhe::rns_binding_u_bits(q_last), q_last);
  // Boundary port map (ConnectSpec.h): the operand at the DROPPED limb. This is
  // the only proof that observes that limb -- the kept-side rescale runs in the
  // surviving primes' fields and never sees it -- so without these ports the
  // limb a rescale discards passes through entirely unbound.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, bd, kN);
  for (std::size_t p = 0; p < kCtSize; ++p) {
    const std::uint64_t *in = opl(p);
    for (std::size_t j = 0; j < kN; ++j) pb.val(bd.opl_v[p][j]) = FieldT(in[j]);
    std::vector<std::vector<std::uint64_t>> st(stages);
    for (std::size_t s = 0; s < stages; ++s) {
      const std::uint64_t *sp = intt_stage(p, s);
      st[s].assign(sp, sp + kN);
    }
    bd.gs[p]->generate_r1cs_witness_from_trace(st);
    bd.binds[p]->assign_bits_from_shared(advice(p));
    // Soundness self-test: HECATE_VFHE_NEGTEST flips one bit of the claimed
    // divide-and-round advice. Authentic binding => recompose(bits) no longer
    // equals iNTT(operand_last), so is_satisfied must FAIL (a vacuous proof
    // would still pass). Demonstrates the advice is genuinely pinned.
    if (p == 0 && std::getenv("HECATE_VFHE_NEGTEST")) {
      pb.val(bd.binds[p]->bits[0][0]) =
          FieldT::one() - pb.val(bd.binds[p]->bits[0][0]);
    }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] rescale-dropped R1CS not satisfied (prime "
              << Params::p_int << ") -- check GS_INTT N^-1 / psi_inv / intt "
                 "stage indexing\n";
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), static_cast<std::uint32_t>(dropped));
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  std::cout << "[LatticeZKSink] rescale-dropped prime=" << Params::p_int
            << " constraints=" << pb.num_constraints()
            << " proof=OK\n";
  // The dropped limb is the last one of the PRE-rescale ciphertext, i.e. index
  // `dropped` (== out_limbs == mod_count) of the operand's in_limbs = mod_count+1
  // limbs -- the same index opl() reads above. It is NOT mod_count-1: that is the
  // last SURVIVING limb, so filing the drop board's ports there collides them, on
  // the producer's output net, with the kept-side proof that legitimately observes
  // that limb -- two different primes' residues of one wire, which the chain
  // checker reports as a conflict.
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(),
                          static_cast<std::uint32_t>(dropped), proof);
  return true;
}

// CKKS relinearize, proved per RNS factor of the extended basis {q_0..q_{L-1}, P}.
// `buf` is the combined [mul][relin] buffer; the relin sub-region starts at
// layout_mul(...).total_bytes. `factor_index` is the RNS factor this proof
// covers (a base limb i, or L for the special prime P, when is_p_factor).
//   Base factor i (field q_i): mod-up NTTs of the off-diagonal digits + key MAC
//     -> prod[i], then mod-down (NTT-back of the divide-and-round coeff,
//     ks = (prod - NTT(divround)) * P^-1, result = c_in + ks).
//   P factor (field P): mod-up NTTs of all digits + key MAC -> prod[P].
// The mod-up base extension and the mod-down rounding are taken as trace advice
// (paper 4.2.2); evk is a public-input variable so the CRS is key-agnostic.
template <typename ppT, typename cpT, typename Params>
bool prove_relin(std::uint32_t factor_index, bool is_p_factor, std::uint32_t mod_count,
                 std::uint64_t P_prime, const std::uint8_t *buf, bool fused,
                 ProverContext<ppT, cpT, Params> &ctx, std::uint64_t q_self,
                 bool centered_modup = false, bool lattigo_rotate = false,
                 std::int64_t rot_offset = 0, std::size_t ring_N = kN) {
  // lattigo_rotate: Lattigo's Automorphism key-switches c1 FIRST, then permutes the
  // OUTPUT (output = gamma(c0 + ks)), the opposite of SEAL's input permutation. So
  // we do NOT use SEAL's do_perm; instead the result constraint applies Lattigo's
  // automorphism index to (c_in + ks): result[s] = c_in[idx[s]] + ks[idx[s]]. The
  // index (N values) is appended after the digit primes at rb+layout_relin.total_bytes.
  // centered_modup: Lattigo CENTERS the mod-up RNS decomposition (digit c2_J is
  // base-extended via its centered representative), so the consuming mod-up
  // binding must use wrap = q_J (the digit's own prime) instead of SEAL's wrap=0.
  // The digit primes q_0..q_{L-1} are appended to the trace by the Lattigo runtime
  // at rb + layout_relin.total_bytes. This is the one genuine Lattigo-vs-SEAL
  // key-switch difference; everything else (NTT/MAC/mod-down) is shared.
  using FieldT = libff::Fr<ppT>;
  ctx.ensure_params();
  // Per-phase wall clock for HECATE_PROOF_TIMING: where a key-switch proof's
  // host time goes now that the board is cached (setup / board / fill /
  // gadget witness / hand-off to the prover).
  const bool _pt = std::getenv("HECATE_PROOF_TIMING") != nullptr;
  auto _now = [] { return std::chrono::steady_clock::now(); };
  auto _t_setup0 = _now();
  std::chrono::steady_clock::time_point _t_board0, _t_fill0, _t_gad0, _t_hand0;

  // RING DEGREE FOR THIS BOARD. The circuit families (relin/rotate) are compiled at
  // the catalog's ActiveConfig::kPolyDegree, and every offset below used to read that
  // compile-time constant directly. The bootstrap's single-P key-switch (KS1) is the
  // same circuit at the FHE parameters' N, which it declares in its dump header --
  // and psi is the 2N-th root, so a wrong N here is not merely a wrong offset but a
  // different twiddle: the board comes out unsatisfiable rather than misaligned.
  // Shadowing the file-scope constant makes the whole body read "this board's N".
  const std::size_t kN = ring_N;
  const std::size_t Lq = mod_count;
  const ::vfhe::TraceParams mptp{kN, Lq, 0};
  // relin (fused into mulcc) prepends the multiply trace; rotate's key-switch
  // is standalone, so its relin layout sits at offset 0.
  const std::size_t mul_off =
      fused ? ::vfhe::layout_mul(mptp, kCtSize, kCtSize).total_bytes : 0;
  const ::vfhe::TraceParams rtp{kN, Lq, 1};
  const ::vfhe::RelinTraceLayout L = ::vfhe::layout_relin(rtp, kCtSize);
  const std::size_t st = L.stages, F = L.rns_factors;
  const std::size_t fi = factor_index;
  const std::uint8_t *rb = buf + mul_off;
  auto U = [&](std::size_t off) {
    return reinterpret_cast<const std::uint64_t *>(rb + off);
  };
  const std::uint64_t *target = U(L.target_byte_offset);
  const std::uint64_t *modup_coeff = U(L.modup_coeff_byte_offset);
  const std::uint64_t *modup_ntt = U(L.modup_ntt_byte_offset);
  const std::uint64_t *evk = U(L.evk_byte_offset);
  const std::uint64_t *prod = U(L.prod_byte_offset);
  const std::uint64_t *md_divround = U(L.md_divround_byte_offset);
  const std::uint64_t *md_ntt = U(L.md_ntt_byte_offset);
  const std::uint64_t *ks = U(L.ks_byte_offset);
  const std::uint64_t *c_in = U(L.c_in_byte_offset);
  const std::uint64_t *result = U(L.result_byte_offset);
  // Mod-down (divide-by-P) binding regions: md_advice[k] = the special-prime
  // limb in coeff form (= iNTT(prod[P]) = the SHARED integer c_P); md_intt = its
  // per-stage iNTT dump. Mirrors rescale's advice / intt_scratch with q_last→P.
  const std::uint64_t *md_advice = U(L.md_advice_byte_offset);
  auto md_advice_ptr = [&](std::size_t k) { return md_advice + k * kN; };
  const std::size_t u_bits_P = static_cast<std::size_t>(
      64 - __builtin_clzll(P_prime > 1 ? (P_prime - 1) : 1ULL));
  // md_advice is SEAL's LAZY iNTT of prod[P] (unreduced); reduce mod P to the
  // canonical shared integer c_P that both factors decompose into bits.
  auto cP_canon = [&](std::size_t k) {
    std::vector<std::uint64_t> v(kN);
    const std::uint64_t *a = md_advice_ptr(k);
    for (std::size_t s = 0; s < kN; ++s) v[s] = P_prime ? (a[s] % P_prime) : a[s];
    return v;
  };

  auto stage_vec = [&](const std::uint64_t *base) {
    std::vector<std::vector<std::uint64_t>> v(st);
    for (std::size_t s = 0; s < st; ++s) v[s].assign(base + s * kN, base + (s + 1) * kN);
    return v;
  };
  auto extract_psi = [&](const std::uint64_t *stages) -> FieldT {
    if (st < 2) return FieldT::zero();
    FieldT Xo(stages[(st - 1) * kN + 0]), Yo(stages[(st - 1) * kN + 1]),
        Yi(stages[(st - 2) * kN + 1]);
    FieldT den = Yi + Yi;
    return den != FieldT::zero() ? (Xo - Yo) * den.inverse() : FieldT::zero();
  };
  // All forward NTTs in this factor's field share the same root psi — now DERIVED
  // from q_self (this factor's prime) and asserted against the trace. crs_only has
  // no trace, so skip the assertion source; resolve_psi returns the derived psi.
  const FieldT psi_trace =
      g_crs_only ? FieldT::zero()
                 : (is_p_factor ? extract_psi(modup_ntt + (fi * Lq + 0) * st * kN)
                                : extract_psi(md_ntt + (0 * Lq + fi) * st * kN));
  const FieldT psi = resolve_psi(q_self, psi_trace, "relin", factor_index, kN);
  // Inverse root for the P-factor producing tie (GS_INTT of prod[P]). SEAL's
  // key-switch mod-down uses the LAZY, non-traced inverse NTT, so md_intt is NOT
  // dumped and md_advice is unreduced — we therefore compute the iNTT IN-WITNESS
  // (GS_INTT::generate_r1cs_witness) with psi_inv = psi^{-1}, where psi is the
  // validated forward root already used by the mod-up NTTs.
  const FieldT psi_inv = is_p_factor ? psi.inverse() : FieldT::zero();

  // BLUEPRINT (Atapoor §3.2): build the key-switch board at a blueprint
  // decomposition length Lq_bp >= Lq, zero-padding digits [Lq..Lq_bp). A zero digit
  // contributes nothing (MAC(0,·)=0; its centered mod-up binding is satisfiable
  // with bits=0), so ONE key covers a whole range of levels instead of one per
  // (op, slot, level). Lq (=mod_count) is the ACTUAL length, used only for the
  // trace reads; Lq_bp is the circuit shape (⇒ fnv identical across the range).
  //
  // Lq_bp is the cap of this level's blueprint BUCKET (MaintenanceKeys.h), not a
  // fixed chain top: with num_maintenance_keys > 1 a low-level op proves against a
  // smaller board than the top of the chain, which is the whole point. The compiler
  // mints the crs_id from the SAME maintenance_cap_for, so the key this proof loads
  // was generated at exactly this length.
  const std::size_t Lq_bp =
      static_cast<std::size_t>(vfhe::maintenance_cap_for(mod_count));
  const std::size_t Lq_pad = Lq_bp > Lq ? Lq_bp : Lq;  // guard mod_count>maxLevel

  // Per-digit centered mod-up primes (Lattigo), sized to Lq_pad and CATALOG-derived
  // (chain_digit_prime) on BOTH paths — level-independent, so the baked constraint
  // coefficients (and fnv) are the same at every level. For the provable chain the
  // catalog values equal the runtime's real per-digit primes. SEAL is non-centered
  // ⇒ digit_primes stays null (u_bits_P width, wrap 0).
  // Needed by BOTH backends now. Centering decides the WRAP modulus; the per-digit
  // bit WIDTH is a property of q_J either way, and getting it from the special
  // prime instead (the old non-centered fallback) truncates any digit whose prime
  // is wider than P. Catalog-derived and level-independent, so the baked
  // constraints -- and the fnv -- are the same at every level.
  std::vector<std::uint64_t> digit_primes_cat(Lq_pad);
  {
    const bool has_q0_60 = chain_has_q0_60();
    for (std::size_t J = 0; J < Lq_pad; ++J)
      digit_primes_cat[J] = chain_digit_prime(J, has_q0_60);
  }
  const std::uint64_t *digit_primes = digit_primes_cat.data();
  // Rotate permutation determinants. SEAL input-perm bakes the public Galois
  // element; Lattigo output-perm reads the automorphism index from the trace tail.
  // do_perm names ONE thing: a SEAL input-permutation rotate. It was derived purely
  // by exclusion -- "standalone, base factor, not a Lattigo rotate" -- which quietly
  // assumed every standalone Lattigo key-switch is a rotate. KS1 (ModUp's
  // encapsulation switch) is standalone and does NOT permute, and under the Lattigo
  // branch below it already builds gen_board_relin, so do_perm was true for a board
  // with no permutation in it: the Galois gate then read the digit-prime trailer as
  // an automorphism element and refused a correct proof. Excluding the centered
  // backend outright says what was meant; it can only change this case.
  const bool do_perm =
      !fused && !is_p_factor && !lattigo_rotate && !centered_modup;
  // The SEAL rotate board BAKES its permutation, so crs_only must derive the same
  // element the prove path will read from the trace -- otherwise the key is built
  // for galois_elt = 0 and every rotate proof dies on the fnv check with
  // "constraint system drifted from the planned CRS". It is derivable: the element
  // is a pure function of the rotation offset, which is a compile-time determinant
  // already carried in the topology key and folded into the crs_id. This mirrors
  // seal::util::GaloisTool::get_elt_from_step (generator 3, modulus 2N) and is
  // asserted against the trace below on the prove path.
  auto seal_galois_elt = [&](std::int64_t step) -> std::uint64_t {
    const std::uint64_t m = 2 * kN;
    if (step == 0) return m - 1;
    std::uint64_t pos = static_cast<std::uint64_t>(step < 0 ? -step : step) & (m - 1);
    std::uint64_t s = step < 0 ? (kN / 2 - pos) : pos;
    std::uint64_t e = 1;
    while (s--) e = (e * 3) & (m - 1);
    return e;
  };
  const std::uint64_t galois_elt =
      !do_perm ? 0
               : (g_crs_only ? seal_galois_elt(rot_offset) : U(L.total_bytes)[0]);
  // Faithfulness gate, the SEAL analogue of the Lattigo automorphism-index check
  // below: if the element the trace carries is not the one the offset in the
  // crs_id names, the key was built for a different permutation than the rotation
  // that ran. Refuse rather than prove against it.
  if (!g_crs_only && do_perm && galois_elt != seal_galois_elt(rot_offset)) {
    std::cerr << "[LatticeZKSink] rotate Galois element mismatch (offset "
              << rot_offset << "): compile-time " << seal_galois_elt(rot_offset)
              << " vs trace " << galois_elt << "\n";
    return false;
  }
  const std::uint64_t *rot_idx =
      (!g_crs_only && lattigo_rotate) ? (U(L.total_bytes) + Lq) : nullptr;
  // Faithfulness gate: the trace-appended automorphism index MUST equal the one
  // derived purely from the PUBLIC rotation offset (the compile-time determinant
  // that keys the rotate CRS). If they disagree, the offset baked into the
  // topology_key/crs_id does not describe the rotation that actually ran — refuse
  // rather than prove against a CRS built for a different permutation.
  if (!g_crs_only && lattigo_rotate && !is_p_factor && rot_idx) {
    const std::vector<std::uint64_t> ct_idx =
        pbgen::lattigo_rotate_index(kN, rot_offset);
    for (std::size_t s = 0; s < kN; ++s)
      if (ct_idx[s] != rot_idx[s]) {
        std::cerr << "[LatticeZKSink] rotate automorphism index mismatch at s="
                  << s << " (offset=" << rot_offset << "): compile-time "
                  << ct_idx[s] << " vs trace " << rot_idx[s] << "\n";
        return false;
      }
  }
  // Helpers the witness (below) shares with the board: which digits are NTT'd, and
  // the shared c2_J diagonal (modup_coeff (J,J)) the mod-up bindings decompose.
  auto needs_ntt = [&](std::size_t J) { return is_p_factor || J != fi; };
  auto c2diag_ptr = [&](std::size_t J) { return modup_coeff + (J * Lq + J) * kN; };

  // Build the key-switch board. The backend (centered mod-up + permutation kind)
  // selects the named generator; the SEAL/Lattigo bodies share one core.
  // Everything the board depends on, as a signature. All of it is fixed by the
  // crs_id this ctx is keyed by (plus psi, cached on the ctx after its first
  // recovery), so on every proof after a key's first this is a cache hit.
  auto board_sig = [&] {
    std::string sg = std::to_string(kN) + "|" + std::to_string(kCtSize) + "|" +
                     std::to_string(fi) + "|" + (is_p_factor ? "P" : "Q") + "|" +
                     std::to_string(Lq_pad) + "|" + std::to_string(P_prime) + "|" +
                     std::to_string(static_cast<unsigned long long>(psi.value)) + "|" +
                     (centered_modup ? "c" : "n") + (lattigo_rotate ? "r" : "-") +
                     (do_perm ? "p" : "-") + "|" + std::to_string(galois_elt) + "|" +
                     std::to_string(rot_offset) + "|";
    for (std::size_t J = 0; J < Lq_pad; ++J) sg += std::to_string(digit_primes[J]) + ",";
    return sg;
  }();
  auto build_board = [&](libsnark::protoboard<FieldT> &pb) -> pbgen::RelinBoard<FieldT> {
    if (centered_modup) {  // Lattigo: centered mod-up
      if (lattigo_rotate) {
        // crs_only: derive the output-automorphism permutation from the PUBLIC
        // rotation offset alone (no trace) — this is what makes rotate's CRS
        // compile-time-generable like relin/rescale. prove: bind the identical
        // index the runtime appended to the trace tail.
        return g_crs_only
                   ? pbgen::lattigo::gen_board_rotate<FieldT>(
                         pb, kN, kCtSize, fi, is_p_factor, Lq_pad, P_prime, psi,
                         psi_inv, digit_primes, rot_offset)
                   : pbgen::lattigo::gen_board_rotate<FieldT>(
                         pb, kN, kCtSize, fi, is_p_factor, Lq_pad, P_prime, psi,
                         psi_inv, digit_primes, rot_idx);
      }
      return pbgen::lattigo::gen_board_relin<FieldT>(
          pb, kN, kCtSize, fi, is_p_factor, Lq_pad, P_prime, psi, psi_inv,
          digit_primes);
    }
    // SEAL: non-centered mod-up; do_perm ⇒ input-permutation rotate
    return do_perm
               ? pbgen::seal::gen_board_rotate<FieldT>(pb, kN, kCtSize, fi,
                                                       is_p_factor, Lq_pad, P_prime,
                                                       psi, psi_inv, galois_elt,
                                                       digit_primes)
               : pbgen::seal::gen_board_relin<FieldT>(pb, kN, kCtSize, fi,
                                                      is_p_factor, Lq_pad, P_prime,
                                                      psi, psi_inv, digit_primes);
  };
  // crs_only builds a throwaway board (one key per process, no reuse). The prove
  // path uses the context's cached board: built on the first proof under this key,
  // cleared + refilled on every later one, dropped when the key is evicted.
  _t_board0 = _now();
  libsnark::protoboard<FieldT> pb_local;
  pbgen::RelinBoard<FieldT> bd_local;
  std::unique_lock<std::mutex> board_lk(ctx.board_mtx, std::defer_lock);
  if (g_crs_only) {
    bd_local = build_board(pb_local);
  } else {
    board_lk.lock();
    if (!ctx.ks_pb || ctx.ks_board_sig != board_sig) {
      const auto tb0 = std::chrono::steady_clock::now();
      ctx.ks_bd = pbgen::RelinBoard<FieldT>();
      ctx.ks_pb = std::make_unique<libsnark::protoboard<FieldT>>();
      ctx.ks_bd = build_board(*ctx.ks_pb);
      ctx.ks_board_sig = board_sig;
      ctx.on_evict = [&ctx] {
        std::lock_guard<std::mutex> lk(ctx.board_mtx);
        ctx.ks_bd = pbgen::RelinBoard<FieldT>();
        ctx.ks_pb.reset();
        ctx.ks_board_sig.clear();
      };
      if (std::getenv("HECATE_PROOF_TIMING"))
        std::fprintf(stderr,
                     "[board-cache] built key-switch board for %s: %zu constraints in %.2f s\n",
                     ::vfhe::g_current_crs_id.c_str(), ctx.ks_pb->num_constraints(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0)
                         .count());
    } else {
      ctx.ks_pb->clear_values();  // stale witness from the previous trace
    }
  }
  libsnark::protoboard<FieldT> &pb = g_crs_only ? pb_local : *ctx.ks_pb;
  pbgen::RelinBoard<FieldT> &bd = g_crs_only ? bd_local : ctx.ks_bd;

  if (std::getenv("HECATE_VFHE_SAT_DEBUG")) {
    std::size_t wbits = 0;
    for (std::size_t J = 0; J < Lq_pad; ++J)
      wbits += digit_primes[J] > 1
                   ? (64 - __builtin_clzll(digit_primes[J] - 1)) : 1;
    std::cerr << "[sat-debug] board fi=" << fi << " Lq=" << Lq
              << " Lq_pad=" << Lq_pad << " is_p=" << is_p_factor
              << " do_perm=" << do_perm << " fused=" << fused
              << " crs_only=" << g_crs_only << " galois=" << galois_elt
              << " sum_digit_bits=" << wbits << " u_bits_P=" << u_bits_P
              << " constraints=" << pb.num_constraints()
              << "\n";
  }
  // Boundary port map for this board (ConnectSpec.h). `fused` means relin, which
  // in this pipeline is fused into ckks.mulcc and carries the multiply trace as a
  // prefix -- so it runs under the MULTIPLY's op_index and its input is that op's
  // own pre-relin tensor product, not an SSA operand. Its input ports therefore
  // join the intra-op net t<op>, which is exactly what the mul board's result
  // ports carry. rotate consumes a real SSA operand instead.
  // Key identity for the evk's GLOBAL net. The compile-time crs_id is the right
  // handle: it is set identically in gen-only and at prove time (both are driven
  // by the same plan), and it already distinguishes the op kind, the blueprint
  // bucket and -- for rotate -- the offset, which is exactly "which key, which
  // slice". Falling back to the topology key keeps the unplanned/FNV path from
  // collapsing every board's evk onto one unnamed net.
  const std::string _evk_key_id = !::vfhe::g_current_crs_id.empty()
                                      ? ::vfhe::g_current_crs_id
                                      : g_emit.topology_key;
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(
      pb, bd, fi, fused ? pbgen::KsIn::FusedTensor : pbgen::KsIn::Rotate,
      _evk_key_id, Lq);

  // crs_only: the constraint shape is now complete (all gadgets constrained above,
  // with psi/digit-primes/P derived from the catalog — no trace). Generate the CRS
  // and stop before the trace-fed witness. ensure_crs throws crs_genonly_done.
  if (g_crs_only) {
    ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                 &_ports);
    return true;
  }

  // --- Witness assignment from the trace. ---
  // Blueprint: read the ACTUAL Lq digits from the trace, ZERO-FILL the padding
  // digits [Lq..Lq_pad). A zero digit's NTT/MAC contribution is 0, so the padded
  // proof proves the same statement as the real Lq-digit relin.
  _t_fill0 = _now();
  const std::vector<std::uint64_t> zeroN(kN, 0);
  const std::vector<std::vector<std::uint64_t>> zeroStages(
      st, std::vector<std::uint64_t>(kN, 0));
  for (std::size_t J = 0; J < Lq_pad; ++J) {
    if (needs_ntt(J)) {
      const std::uint64_t *src =
          (J < Lq) ? (modup_coeff + (fi * Lq + J) * kN) : zeroN.data();
      #pragma omp parallel for schedule(static)
      for (std::size_t s = 0; s < kN; ++s) pb.val(bd.modup_in[J][s]) = FieldT(src[s]);
    } else {
      const std::uint64_t *src = target + fi * kN;  // diagonal: target limb fi
      #pragma omp parallel for schedule(static)
      for (std::size_t s = 0; s < kN; ++s) pb.val(bd.operands[J][s]) = FieldT(src[s]);
    }
  }
  for (std::size_t k = 0; k < kCtSize; ++k) {
    const std::uint64_t *pr = prod + (k * F + fi) * kN;
    #pragma omp parallel for schedule(static)
    for (std::size_t s = 0; s < kN; ++s) pb.val(bd.prod_arr[k][s]) = FieldT(pr[s]);
  }
  if (!is_p_factor) {
    for (std::size_t k = 0; k < kCtSize; ++k) {
      const std::uint64_t *dv = md_divround + (k * Lq + fi) * kN;
      const std::uint64_t *ci = c_in + (k * Lq + fi) * kN;
      const std::uint64_t *ri = result + (k * Lq + fi) * kN;
      const std::uint64_t *ki = ks + (k * Lq + fi) * kN;
      #pragma omp parallel for schedule(static)
      for (std::size_t s = 0; s < kN; ++s) {
        pb.val(bd.divr_arr[k][s]) = FieldT(dv[s]);
        pb.val(bd.cin_arr[k][s]) = FieldT(ci[s]);
        pb.val(bd.res_arr[k][s]) = FieldT(ri[s]);
        pb.val(bd.ks_arr[k][s]) = FieldT(ki[s]);
      }
      // Shared bits from the canonical P-limb integer c_P (= md_advice mod P),
      // identical to the P-factor producing proof; recompose − P·wrap pins
      // md_divround to [c_P]_{q_i}.
      bd.md_bind[k]->assign_bits_from_shared(cP_canon(k).data());
    }
  }
  // NTT gadget witnesses (fill operands + stages); padding digits get zero stages.
  _t_gad0 = _now();
  for (std::size_t J = 0; J < Lq_pad; ++J)
    if (needs_ntt(J))
      bd.modup_g[J]->generate_r1cs_witness_from_trace(
          J < Lq ? stage_vec(modup_ntt + (fi * Lq + J) * st * kN) : zeroStages);
  // MAC witnesses (fill evk + intermediate products); padding evk digits are zero.
  for (std::size_t k = 0; k < kCtSize; ++k) {
    std::vector<std::vector<std::uint64_t>> host_evk(Lq_pad,
                                                     std::vector<std::uint64_t>(kN, 0));
    for (std::size_t J = 0; J < Lq; ++J) {
      const std::uint64_t *e = evk + ((J * kCtSize + k) * F + fi) * kN;
      host_evk[J].assign(e, e + kN);
    }
    bd.mac_g[k]->generate_r1cs_witness(host_evk);
  }
  if (!is_p_factor) {
    for (std::size_t k = 0; k < kCtSize; ++k)
      bd.md_g[k]->generate_r1cs_witness_from_trace(stage_vec(md_ntt + (k * Lq + fi) * st * kN));
    // inv_p = P^-1 mod q_i, recovered from any invertible (prod - ntt_back).
    FieldT inv = FieldT::zero();
    bool found = false;
    for (std::size_t k = 0; k < kCtSize && !found; ++k)
      for (std::size_t s = 0; s < kN && !found; ++s) {
        FieldT d = pb.val(bd.prod_arr[k][s]) - pb.val(bd.ntt_back[k][s]);
        if (d != FieldT::zero()) { inv = pb.val(bd.ks_arr[k][s]) * d.inverse(); found = true; }
      }
    pb.val(bd.inv_p) = inv;
  } else {
    // Producing-side mod-down witness: GS_INTT(prod[P]) → c_P computed IN-WITNESS
    // (md_intt is not dumped), then bind c_P to the SHARED canonical bits (=
    // md_advice mod P) — the same bits the base factors consume. is_satisfied
    // self-checks that the computed iNTT equals c_P (psi_inv / N^{-1}).
    for (std::size_t k = 0; k < kCtSize; ++k) {
      bd.md_gs[k]->generate_r1cs_witness();  // prod[P] already assigned above
      bd.md_bind[k]->assign_bits_from_shared(cP_canon(k).data());
    }
  }
  // Mod-up witness: consuming digits get the shared c2_J bits (modup_coeff
  // diagonal); the base diagonal computes c2_diag = iNTT(target[fi]) in-witness
  // and binds it to the SAME bits — tying digit fi to the bound target limb.
  for (std::size_t J = 0; J < Lq_pad; ++J)
    if (needs_ntt(J))
      bd.mu_bind[J]->assign_bits_from_shared(J < Lq ? c2diag_ptr(J)
                                                    : zeroN.data());
  if (!is_p_factor) {
    bd.mu_gs_diag->generate_r1cs_witness();  // operands[fi] (target) assigned above
    bd.mu_bind_diag->assign_bits_from_shared(c2diag_ptr(fi));
  }
  // Cross-prime tie probe: every factor of ONE key-switch decomposes the SAME
  // shared integers (the mod-up digit diagonals c2_J and the mod-down c_P), so
  // slot 0 of each must print identically across fi and the P factor. A run where
  // they do not is the cross-prime CONFLICT the independent verifier reports,
  // caught here at the source instead of two hours later in the artifacts.
  if (std::getenv("HECATE_VFHE_KS_DEBUG")) {
    std::cerr << "[ks-probe] op=" << g_current_op_index << " crs=" << g_current_crs_id
              << " fi=" << fi << " is_p=" << is_p_factor << " Lq=" << Lq
              << " Lq_pad=" << Lq_pad << " P=" << P_prime << " c2diag[0]=";
    for (std::size_t J = 0; J < Lq; ++J) std::cerr << c2diag_ptr(J)[0] << ",";
    std::cerr << " cP[0]=";
    for (std::size_t k = 0; k < kCtSize; ++k) std::cerr << cP_canon(k)[0] << ",";
    std::cerr << " mdadv[0]=";
    for (std::size_t k = 0; k < kCtSize; ++k) std::cerr << md_advice_ptr(k)[0] << ",";
    std::cerr << "\n";
  }
  if (bd.do_perm) {  // pre-rotate input limb fi from the appended rot region
    const std::uint64_t *rot = U(L.total_bytes);  // [meta | in_c0[Lq] | in_c1[Lq]]
    const std::uint64_t *ic0 = rot + (1 + fi) * kN;
    const std::uint64_t *ic1 = rot + (1 + Lq + fi) * kN;
    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < kN; ++i) {
      pb.val(bd.in_c0[i]) = FieldT(ic0[i]);
      pb.val(bd.in_c1[i]) = FieldT(ic1[i]);
    }
  }

  _t_hand0 = _now();
  if (_pt) {
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::fprintf(stderr,
                 "[ks-phases] %s setup=%.0fms board=%.0fms fill=%.0fms gadgets=%.0fms\n",
                 ::vfhe::g_current_crs_id.c_str(), ms(_t_setup0, _t_board0),
                 ms(_t_board0, _t_fill0), ms(_t_fill0, _t_gad0), ms(_t_gad0, _t_hand0));
  }
  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] relin R1CS not satisfied (factor " << fi
              << (is_p_factor ? " P" : " base") << ")\n";
    // "not satisfied" names no constraint, which makes it nearly useless: the
    // board is one flat list and the failure could be any gadget. libsnark only
    // annotates constraints under -DDEBUG, so locate the first failure by INDEX
    // and print its three terms -- the index against the order gen_board_relin
    // constrains in (modup NTT, MAC, mod-down, bindings, permutation) identifies
    // the gadget, and the terms usually identify the relation.
    if (std::getenv("HECATE_VFHE_SAT_DEBUG")) report_first_unsatisfied<FieldT>(pb);
    return false;
  }
  // HECATE_CHAIN_ONLY: the witness is built and (with HECATE_PROVER_SELFCHECK)
  // checked; stop before the CRS load and the SNARK. That is what lets a whole
  // manifest be swept for UNSATISFIABLE boards in minutes rather than GPU-hours
  // -- worth doing before a benchmark run, since a board that cannot be
  // satisfied is a defect no amount of proving time will fix.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), static_cast<std::uint32_t>(fi));
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  // HECATE_SATISFIED_ONLY: the witness satisfies the (blueprint) R1CS — the
  // soundness-critical gate for the zero-padded low-level proof — so stop before
  // the heavy CRS gen/prove. A valid CRS ⇒ the proof verifies, given is_satisfied.
  if (std::getenv("HECATE_SATISFIED_ONLY")) {
    std::cout << "[LatticeZKSink] relin factor " << fi
              << (is_p_factor ? " P" : " base") << " Lq=" << Lq
              << " Lq_bp=" << Lq_bp << " is_satisfied=1 (satisfied-only)\n";
    return true;
  }
  // BATCHABLE: relin AND rotate come through here (same key-switch circuit), so
  // both are covered by the batched tail.
  //
  // A key-switch factor's index IS its limb: factor fi is the proof over prime
  // q_fi, dispatched with limb_index == factor_index. So its ports land on the
  // same limb's nets as the mul/rescale proofs around it.
  return prove_or_defer<ppT, cpT, Params>(
      ctx, pb, _ports, static_cast<std::uint32_t>(fi),
      "[LatticeZKSink] factor " + std::to_string(fi) +
          " prime=" + std::to_string(Params::p_int) +
          // Name what this board actually is. "standalone ⇒ rotate" is the same
          // inference that made do_perm wrong above, and it printed ModUp's
          // non-permuting encapsulation switch as a rotate -- a label that sends
          // anyone reading the log looking for a Galois element there isn't one.
          " op=" +
          (fused ? "relin" : (lattigo_rotate || do_perm) ? "rotate" : "ks1") +
          (is_p_factor ? "(P)" : "(base)"));
}

}  // namespace

// --- Addressable, evictable CRS residency registry ---------------------------
// The prover server keeps every touched CRS resident in its magic-static
// ProverContext for the process lifetime. This process-wide map (crs_id -> a thunk
// that frees that ctx's CRS+VK) makes residency ADDRESSABLE so the runtime scheduler
// can EVICT a specific key. ensure_crs (CrsDiskCache.h) populates it via
// g_crs_residency_hook on every exit where a CRS is resident; evict_crs frees the
// key and drops the entry, after which the next ensure_crs on that ctx re-loads and
// re-registers. The server drives it single-threaded; the mutex is belt-and-braces.
namespace {
struct CrsResidency {
  std::mutex mtx;
  std::map<std::string, std::function<void()>> free_by_id;

  static CrsResidency &instance() {
    static CrsResidency r;
    return r;
  }
  void register_resident(const std::string &crs_id, std::function<void()> thunk) {
    std::lock_guard<std::mutex> lk(mtx);
    free_by_id[crs_id] = std::move(thunk);  // idempotent: same crs_id overwrites
  }
  bool evict(const std::string &crs_id) {
    std::function<void()> thunk;
    {
      std::lock_guard<std::mutex> lk(mtx);
      auto it = free_by_id.find(crs_id);
      if (it == free_by_id.end()) return false;
      thunk = std::move(it->second);
      free_by_id.erase(it);
    }
    if (thunk) thunk();  // reset the ctx's CRS+VK (frees the resident key)
    return true;
  }
  std::size_t size() {
    std::lock_guard<std::mutex> lk(mtx);
    return free_by_id.size();
  }
};

// Install the residency hook once. Called from every sink ctor; idempotent.
void install_crs_residency_hook() {
  if (g_crs_residency_hook) return;
  g_crs_residency_hook = [](const std::string &crs_id,
                            std::function<void()> thunk) {
    CrsResidency::instance().register_resident(crs_id, std::move(thunk));
  };
}
}  // namespace

LatticeZKSink::LatticeZKSink(BackendKind backend)
    : backend_(resolve_backend(backend)) {
  install_crs_residency_hook();
  // psi derivation must follow the running backend's NTT-root convention.
  g_psi_backend = (backend_ == BackendKind::Lattigo) ? PsiBackend::LATTIGO
                                                     : PsiBackend::SEAL;
  std::cout << "[LatticeZKSink] active backend=" << backend_name(backend_);
  if (backend_ == BackendKind::SEAL) {
    std::cout << " (prover-bound for Q14_28..Q18_28; other slots logged as "
                 "skipped)";
  } else if (backend_ == BackendKind::Lattigo) {
    std::cout << " (add/mul/rescale/relin/rotate proved via shared canonical "
                 "gadgets; relin/rotate centered mod-up, rotate output-permuted)";
  }
  std::cout << "\n";
}

LatticeZKSink::~LatticeZKSink() {
  std::cout << "[LatticeZKSink] dispatches=" << dispatch_count_
            << " passed=" << proof_pass_count_
            << " failed=" << proof_fail_count_
            << " skipped=" << proof_skipped_count_;
  // Only non-zero during a gen-only pass, where it is the ONLY measure of
  // progress: nothing is proved, so passed/failed stay 0 and a healthy bake looks
  // identical to a dead one without this.
  if (crs_baked_count_) std::cout << " crs_baked=" << crs_baked_count_;
  std::cout << "\n";
  // High-level timing summary: total prover time and its CRS sub-costs. crs_total =
  // load (disk mmap) + gen (keygen); the remainder is prove+verify.
  const std::uint64_t ms_total = g_proof_ns / 1000000ull;
  const std::uint64_t ms_load = g_crs_load_ns / 1000000ull;
  const std::uint64_t ms_gen = g_crs_gen_ns / 1000000ull;
  const std::uint64_t ms_pv = ms_total > ms_load + ms_gen ? ms_total - ms_load - ms_gen : 0;
  std::cout << "[LatticeZKSink] timing: total=" << ms_total << "ms"
            << " (crs_load=" << ms_load << "ms + crs_gen=" << ms_gen << "ms + "
            << "prove+verify=" << ms_pv << "ms); crs_keys=" << g_crs_count << "\n";
  // Separated prove vs verify (direct wrappers around the SNARK calls).
  std::cout << "[LatticeZKSink] prove/verify split: prove="
            << (g_prove_ns / 1000000ull) << "ms verify="
            << (g_verify_ns / 1000000ull) << "ms\n";
  // Inter-proof binding: the per-proof verifications above each say "this op is
  // individually valid". This is the part that says they COMPOSE.
  chain_summary(std::cout);
}

std::uint64_t LatticeZKSink::proof_ns() { return g_proof_ns; }
std::uint64_t LatticeZKSink::crs_gen_ns() { return g_crs_gen_ns; }
std::uint64_t LatticeZKSink::crs_load_ns() { return g_crs_load_ns; }
std::uint64_t LatticeZKSink::take_last_resident_crs_bytes() {
  const std::uint64_t b = g_crs_last_resident_bytes;
  g_crs_last_resident_bytes = 0;
  return b;
}
std::size_t LatticeZKSink::crs_count() { return g_crs_count; }
std::size_t LatticeZKSink::crs_bytes() { return g_crs_bytes; }

// Free the resident CRS+VK for `crs_id` (frees its GPU/host memory) and drop it
// from the residency registry. Returns false if no such key is resident (already
// evicted, or never loaded in this process). The next proof for that crs_id will
// transparently re-load it from the disk cache and re-register.
void LatticeZKSink::batch_begin() {
  // Nothing should be pending -- but if a previous batch was abandoned (an
  // exception between begin and flush), drain it now rather than proving its
  // witnesses against whatever key this batch turns out to use.
  if (batch_state().open) batch_flush();
  batch_state().open = true;
}

namespace {
// Per-worker verdict tallies; see LatticeZKSink::job_counters_reset.
struct JobCounts { long pass = 0, fail = 0, skipped = 0; };
inline JobCounts &job_counts() {
  static thread_local JobCounts c;
  return c;
}
}  // namespace

void LatticeZKSink::job_counters_reset() { job_counts() = JobCounts{}; }
void LatticeZKSink::job_counters_get(long &pass, long &fail, long &skipped) {
  const JobCounts &c = job_counts();
  pass = c.pass; fail = c.fail; skipped = c.skipped;
}
void LatticeZKSink::job_count_pass() { ++job_counts().pass; }
void LatticeZKSink::job_count_fail(std::size_t n) {
  job_counts().fail += static_cast<long>(n);
}
void LatticeZKSink::job_count_skipped() { ++job_counts().skipped; }

void LatticeZKSink::batch_flush() {
  BatchState &bs = batch_state();
  if (!bs.open && bs.flushes.empty()) return;
  bs.open = false;  // proofs raised by the flush itself must not re-defer
  std::size_t late_fail = 0;
  auto flushes = std::move(bs.flushes);
  bs.flushes.clear();
  for (auto &f : flushes) {
    try {
      late_fail += f();
    } catch (const std::exception &e) {
      // A throw here loses the WHOLE batch -- up to batch_cap() witnesses, each of
      // which on_trace_complete_impl already counted as a provisional pass. Counting
      // nothing made the loss invisible: measured at per_gpu_servers=8, CUDA OOM in
      // the batched multi-exp dropped 19 of 114 proofs while the run still reported
      // "failed=0" and simply finished sooner. Coverage silently falling is worse
      // than a slow run, so charge the batch as failed and say so loudly.
      //
      // flush_deferred counts its own K on the paths it can see; this is the
      // backstop for a throw before it gets that far, where K is unknown -- charge
      // one and let the caller's proved+failed vs dispatched check catch the rest.
      std::cerr << "[LatticeZKSink] PROOFS LOST: exception in batch flush: "
                << e.what() << " -- this batch's proofs did NOT verify\n";
      ++late_fail;
    }
  }
  // Each deferral was optimistically counted as a pass by on_trace_complete_impl
  // (it counts on the return value, and the verdict did not exist yet). Move the
  // ones that actually failed across.
  if (late_fail) {
    proof_pass_count_ -= std::min(proof_pass_count_, late_fail);
    proof_fail_count_ += late_fail; job_count_fail(late_fail);
  }
}

bool LatticeZKSink::evict_crs(const std::string &crs_id) {
  // The resident a_vec matrix A belongs to whichever key proved last -- which is
  // usually NOT the key being evicted. Releasing unconditionally therefore threw
  // away a matrix another key was actively proving against: measured, evicting an
  // addcp key destroyed the A a relin proof was mid-flight on, and every observed
  // CUDA "illegal memory access" followed an eviction within a few log lines.
  // Release only when the evicted key is the one A was built for; the free itself
  // is synchronized inside release() for the case where that key IS in flight.
  //
  // Cost of getting this wrong is not just the fault: A regeneration is ~99% of
  // this prover's GPU compute (measured 507s of 511s with the cache off, against
  // 39.8s with it on), so a needless release re-pays ~13s per relin proof.
  if (crs_id == ::vfhe::g_current_crs_id)
    libsnark::release_a_matrix_cache();
  return CrsResidency::instance().evict(crs_id);
}
std::size_t LatticeZKSink::resident_crs_count() const {
  return CrsResidency::instance().size();
}

std::string LatticeZKSink::slot_id_from_topology_key(
    std::string_view topology_key) {
  // The slot token is everything after the trailing "_LIMB_<n>_" (mirrors
  // crs_field_slot_from_topology_key). Keying off _LIMB_ is robust to any number of
  // leading segments — e.g. the bootstrap DFT keys carry a STEP<step>_N<count>
  // segment (LINTRANS_STEP0_N3_LIMB_0_Q14_28) that the old fixed 3-underscore scan
  // would have mis-parsed as "LIMB_0_Q14_28".
  const std::size_t lpos = topology_key.rfind("_LIMB_");
  if (lpos != std::string_view::npos) {
    std::size_t scan = lpos + 6;  // past "_LIMB_"
    while (scan < topology_key.size() && topology_key[scan] != '_') ++scan;  // skip limb #
    if (scan < topology_key.size()) return std::string(topology_key.substr(scan + 1));
  }
  // Fallback: the legacy fixed "<PREFIX>_<mid>_<slot>" 3-underscore scan.
  std::size_t prefix_end = 0;
  for (int seen = 0; seen < 3 && prefix_end < topology_key.size();
       ++prefix_end) {
    if (topology_key[prefix_end] == '_') ++seen;
  }
  if (prefix_end > topology_key.size()) return std::string();
  return std::string(topology_key.substr(prefix_end));
}

// Prover field/ring selector — definition moved to include/vfhe/ProverField.h so
// the independent verifier resolves a slot to the SAME field this prover does. The
// aliases below keep the existing dispatch macros unchanged.
template <class Base, class Params>
using vfhe_Fp = ::vfhe::prover_Fp<Base, Params>;
template <class Base, class Params>
using vfhe_Ring = ::vfhe::prover_Ring<Base, Params>;

void LatticeZKSink::set_op_index(std::uint32_t op_index) {
  g_current_op_index = op_index;
}

void LatticeZKSink::load_chain_edges(const std::string &sidecar_path) {
  ::vfhe::SidecarPlan plan;
  if (!::vfhe::read_sidecar(sidecar_path, plan)) return;
  // load_plan, not load_edges: a region proof's ports are addressed by BOARD
  // POSITION, and only the sidecar entries say which op each position is.
  g_chain.load_plan(plan);
  std::cerr << "[chain] loaded " << plan.chain_edges.size()
            << " declared op-to-op edges from " << sidecar_path << "\n";
}

bool LatticeZKSink::chain_ok() const { return g_chain.check().ok(); }
void LatticeZKSink::chain_report(std::ostream &os) const { chain_summary(os); }


void LatticeZKSink::record_chain(const std::string &key,
                                 const std::vector<std::uint8_t> &bits) {
  if (bits.empty()) return;
  auto it = chain_xbits_.find(key);
  if (it == chain_xbits_.end()) {
    chain_xbits_[key] = bits;  // first proof commits the reference X bits
  } else if (it->second == bits) {
    ++chain_match_count_;
  } else {
    ++chain_mismatch_count_;
    std::cerr << "[LatticeZKSink] CHAIN MISMATCH for '" << key
              << "': a proof committed a DIFFERENT X than its peers (UNSOUND).\n";
  }
}

// Public entry: confine crs_genonly_done to THIS entry (see the header note).
// Without this the SEAL in-process path terminated on the first entry of a
// gen-only bake and could never make progress; the out-of-process prove tool has
// the equivalent per-entry catch at tools/vfhe_prove_tool.cpp:139.
void LatticeZKSink::on_trace_complete(std::string_view topology_key,
                                      std::uint32_t limb_index,
                                      std::uint32_t mod_count,
                                      const std::uint8_t *buf,
                                      std::size_t bytes,
                                      std::uint64_t aux_prime) {
  try {
    on_trace_complete_impl(topology_key, limb_index, mod_count, buf, bytes,
                           aux_prime);
  } catch (const vfhe::crs_genonly_done &) {
    // The key for this shape is now on disk (or already was). Nothing was proved
    // and nothing failed -- count it and move on to the next entry.
    ++crs_baked_count_;
  }
}

void LatticeZKSink::on_trace_complete_impl(std::string_view topology_key,
                                           std::uint32_t limb_index,
                                           std::uint32_t mod_count,
                                           const std::uint8_t *buf,
                                           std::size_t bytes,
                                           std::uint64_t aux_prime) {
  NsAccum _proof_timer(g_proof_ns);  // total prover time (CRS gen + prove + verify)
  ProofTimingLog _proof_timing(topology_key);  // per-proof breakdown (opt-in)
  ++dispatch_count_;
  (void)bytes;
  // ONE prover (lattice-zksnark) serves EVERY backend. The dispatch resolves the
  // op + prime once and calls the SHARED prove_* functions, carrying the backend
  // tag so each adapts to that library's trace semantics. add/mul are
  // backend-invariant (the same gadget proves both — modular add / pointwise
  // tensor in any consistent domain); rescale/relin/rotate read their backend's
  // own trace layout, so those provers will branch on `backend` once the Lattigo
  // layouts are written.
  const BackendKind backend = backend_;

  // Compiler emits sidecar entries based on max-level (maxLevel option in
  // MarkVFHETraces); the actual op may run at a lower level with fewer
  // limbs. Skip the over-emitted entries.
  if (limb_index >= mod_count) {
    // Say so. A silent skip is indistinguishable from "this op was proved", which
    // is the same absence-vs-omission trap that hid four unbound constants and an
    // unparsed region assignment: the run reports a healthy tally while the proof
    // it claims simply never happened. Cheap to log -- a skip is rare relative to
    // a proof, and when a whole op-kind vanishes this is the line that says why.
    if (std::getenv("HECATE_VFHE_SKIP_DEBUG"))
      std::cout << "[LatticeZKSink] SKIP " << topology_key << ": limb "
                << limb_index << " >= mod_count " << mod_count << "\n";
    ++proof_skipped_count_; job_count_skipped();
    return;
  }

  const std::string slot_id = slot_id_from_topology_key(topology_key);
  const PrimeSlot *slot = find_slot(slot_id);
  if (slot == nullptr) {
    std::cerr << "[LatticeZKSink] no catalog slot for topology_key='"
              << topology_key << "' (parsed slot_id='" << slot_id << "')\n";
    ++proof_fail_count_; job_count_fail();
    return;
  }

  // Per-dispatch context for the proof artifacts (emit_proof_artifact). Set here,
  // once the slot is known, so every prove_* reached from this dispatch stamps the
  // same routing metadata; sub-boards override only `part` (ScopedProofPart).
  g_emit.topology_key = std::string(topology_key);
  g_emit.slot_id = slot_id;
  g_emit.p_int = slot->value;
  g_emit.mod_count = mod_count;
  g_emit.region_id = -1;
  g_emit.member_count = 0;
  g_emit.part.clear();

  // Compile-time crs_id for the compiler-PLANNED ops (add/mul/rescale/relin/
  // rotate/plainops): lets ensure_crs address the CRS by crs_id under the
  // backend-namespaced plan subdir. Must match the crs_plan emitted by EmitHEVM
  // (same make_crs_id inputs). Non-planned ops (bootstrap MPKS/MODUP/CtS/...)
  // leave it empty so ensure_crs falls back to the FNV cache.
  // Rotation offset (public determinant of the output automorphism) parsed from a
  // ROTATE topology_key ("ROTATE_OFF<token>_LIMB_..."). Drives both the rotate
  // crs_id variant and the trace-free board build in prove_relin. 0 for non-rotate.
  std::int64_t rot_offset = 0;
  rotate_offset_from_topology_key(std::string(topology_key), rot_offset);

  g_crs_backend_name = backend_name(backend);
  // Compile-time crs_id, resolved by the ONE derivation in CrsPlan.h so the
  // prover and the CRS generator cannot disagree about which key a board wants.
  // This now covers the bootstrap families too (modup / lintrans / permaccum /
  // the multi-P key-switch + mod-down): they used to fall through to the runtime
  // FNV cache, which meant every bootstrap proof was written with an
  // `unplanned_` crs_id and rejected as uncheckable by the independent verifier.
  g_current_crs_id =
      crs_id_from_topology_key(std::string(topology_key), mod_count,
                               kCrsGadgetVersion);

  // CRS-ONLY FAST SKIP.
  //
  // The plan-addressed key is named by the COMPILE-TIME crs_id, which the line
  // above just derived from the topology key alone -- no board required. So in
  // crs-only mode a key already on disk can be recognised here, BEFORE the board
  // that would only have been used to derive that same id.
  //
  // Without this, generation re-runs the whole program and reconstructs EVERY
  // board to rediscover keys it already has. At N=2^14 that means rebuilding the
  // 29.6 GB rotate boards -- ~265 GB of host memory and tens of minutes -- so a
  // run whose actual work was "generate the 5 missing region keys" spent almost
  // all of its time on boards it then threw away. Measured on PEEV_Improved: 25
  // `[crs-plan] exists` hits, 19 of them rotate, before the first region board.
  //
  // Only in crs-only mode: a PROVING dispatch needs the board for its witness
  // whether or not the key exists.
  if (g_crs_only && ::vfhe::crs_plan_dir() && !g_current_crs_id.empty()) {
    std::ifstream probe(::vfhe::crs_plan_path(g_current_crs_id),
                        std::ios::binary);
    if (probe.good()) {
      // Announce it: the whole point of the skip is the board NOT built, which is
      // otherwise invisible -- the old behaviour logged "[crs-plan] exists" only
      // AFTER paying for the board. Counting these against the run's wall clock is
      // how you tell the skip is working.
      std::cout << "[crs-plan] SKIP " << g_current_crs_id
                << " (key present; board not built)" << std::endl;
      // A complete key (proving key and its vk) IS the outcome a generation would
      // have produced, so report it as ready. Otherwise a retry after a child that
      // wrote the key and then exited non-zero turns into a hard FAIL for a key
      // that is on disk. Without its .vk the key is not complete: leave it unready.
      struct ::stat vk_st;
      if (::stat(::vfhe::crs_vk_path(::vfhe::crs_plan_path(g_current_crs_id)).c_str(),
                 &vk_st) == 0)
        throw ::vfhe::crs_genonly_done{};
      return;
    }
  }

  // Plaintext ops use PMUL_/PADD_ prefixes (distinct 3-char prefix from MUL so
  // is_mul does not also match the pointwise-plaintext multiply).
  const bool is_lintrans = topology_key.substr(0, 8) == "LINTRANS";
  const bool is_permaccum = topology_key.substr(0, 7) == "PERMACC";
  // ONE BUFFER PER LOGICAL OP, ONE SECTION PER LIMB (kLimbSectionsMagic,
  // TraceLayout.h). The inner sum and the giant-step accumulate are built one field
  // at a time over a limb-independent layout; they used to be dumped one buffer per
  // prime and dispatched at limb 0, so each prime's board was its own sub-op filed
  // at the wrong limb and none of their ports met the key-switch boards on either
  // side. Now every limb's board reads its own section of the op's one buffer and
  // records its real factor limb. A legacy single-section buffer (no magic) is read
  // at offset 0, as before.
  if ((is_lintrans || is_permaccum) && !g_crs_only && buf != nullptr &&
      bytes >= ::vfhe::kLimbSectionsHeader &&
      reinterpret_cast<const std::uint64_t *>(buf)[0] == ::vfhe::kLimbSectionsMagic) {
    const std::uint64_t n_sec = reinterpret_cast<const std::uint64_t *>(buf)[1];
    const std::uint64_t sec = reinterpret_cast<const std::uint64_t *>(buf)[2];
    if (limb_index >= n_sec ||
        ::vfhe::kLimbSectionsHeader + (limb_index + 1) * sec > bytes) {
      std::cerr << "[LatticeZKSink] " << topology_key << ": limb " << limb_index
                << " has no section in the " << bytes << "-byte buffer (n=" << n_sec
                << ", section=" << sec << ")\n";
      ++proof_fail_count_; job_count_fail();
      return;
    }
    buf += ::vfhe::kLimbSectionsHeader + limb_index * sec;
    bytes = static_cast<std::size_t>(sec);
  }
  // Multi-P key-switch: per-factor (MPKS) + the big-field range closer (MPRANGE).
  // MPKSD = one DIGIT of the SPLIT key-switch (Option A): checked first since it
  // shares the "MPKS" prefix; aux_prime carries the digit index `di`.
  const bool is_mpks_digit = topology_key.substr(0, 5) == "MPKSD";
  const bool is_mpks_combine = topology_key.substr(0, 5) == "MPKSC";  // aux = component k
  // BABYC: the QP-basis combine of a hoisted baby rotation. Same buffer as the
  // key-switch it belongs to; aux carries the component.
  const bool is_baby_combine = topology_key.substr(0, 5) == "BABYC";
  // The GIANT-step form (_A1): the accumulate operand KS_lazy(tmp1) + tmp0, a unit
  // c_in coefficient on every factor, published unrotated. The baby form is
  // KS_lazy(c1) + P*c0 on the Q factors only, published through the rotation.
  //
  // A giant step's component 1 carries neither _A1 (it takes no c_in) nor _G (it
  // is published unrotated): its constraint system is the baby c1 board's, but
  // its out port is NOT permuted and it has no automorphism to load. A BABYC with
  // no Galois token is therefore the unrotated form whatever its component --
  // treating it as a baby compared the real rotation index against the identity
  // entry its Galois-free shape key names, and failed every honest giant c1.
  const bool babyc_giant =
      is_baby_combine &&
      (topology_key.find("_A1") != std::string_view::npos ||
       !mp_tokens_from_topology_key(std::string(topology_key)).has_gal);
  // The key-switch's big-field closers, ONE FAMILY PER BOARD SHAPE. MPRANGEX is the
  // mod-down's X<P bound (width bits(P), one shape for both components); MPRANGED is
  // one digit's bound (width bits(that digit's group product), which differs per
  // digit) and carries the digit in aux_prime as well as in its "_I" key token.
  // They were one "MPRANGE" family, i.e. d+1 constraint systems under one crs_id.
  const bool is_mprange_x = topology_key.substr(0, 8) == "MPRANGEX";
  const bool is_mprange_d = topology_key.substr(0, 8) == "MPRANGED";
  const bool is_mprange = is_mprange_x || is_mprange_d;
  const bool is_mpks = topology_key.substr(0, 4) == "MPKS" && !is_mpks_digit &&
                       !is_mpks_combine && !is_mprange;
  // Standalone ÷P mod-down (the CtS inner-sum / accumulate base reductions) +
  // its big-field X<P range closer (MDRANGE — distinct prefix from MDP).
  const bool is_moddown = topology_key.substr(0, 3) == "MDP";
  const bool is_moddown_range = topology_key.substr(0, 7) == "MDRANGE";
  // KS1: ModUp's dense->sparse encapsulation key-switch. ONE special prime, so the
  // engine takes its single-P path (with the diagonal target reuse) and the board is
  // the same key-switch circuit the circuit-family relins use -- not the grouped
  // multi-P one. It gets its own topology family for one reason: it runs at the
  // BOOTSTRAP's ring degree, and prove_relin is otherwise compiled against the
  // catalog's kPolyDegree. Dispatched as "RELIN_*" it read a 2^15 buffer at 2^13
  // offsets with a 2^13 twiddle, i.e. it could never verify.
  const bool is_ks1 = topology_key.rfind("KS1", 0) == 0;
  const bool is_modup = topology_key.substr(0, 5) == "MODUP";
  // ModUp component: "MODUP_C1_..." is V[1] (strict `>` centering), anything else
  // (incl. the legacy "MODUP_LIMB_..." spelling) is V[0]'s non-strict `>=`. The
  // two bake different comparison constants, so this also keys the CRS cache.
  const bool modup_strict =
      is_modup && topology_key.find("_C1_") != std::string_view::npos;
  // Producing vs consuming side, read from the key rather than inferred from
  // "is this field exactly q0?". The two are different boards (the consuming one
  // binds the centered lift and bakes the centering comparison), so which one to
  // build must not depend on a hardcoded prime — and V[1] does lift INTO q0's own
  // field, so the two are not even separable by field in general. Legacy keys
  // without the token keep the old inference.
  const bool modup_producing =
      is_modup && (topology_key.find("_PROD_") != std::string_view::npos ||
                   (topology_key.find("_CONS_") == std::string_view::npos &&
                    slot != nullptr && slot->value == active_q0_60_prime()));
  const bool is_pmul = topology_key.substr(0, 4) == "PMUL";
  const bool is_padd = topology_key.substr(0, 4) == "PADD";
  const bool is_mul = topology_key.substr(0, 3) == "MUL";
  const bool is_neg = topology_key.rfind("NEG_", 0) == 0;
  // Previously-untraced ops that now have boards of their own.
  const bool is_sub = topology_key.rfind("SUB_", 0) == 0;
  const bool is_intt = topology_key.rfind("INTT_", 0) == 0;
  const bool is_mswitch = topology_key.rfind("MODSWITCH_", 0) == 0;
  // RSDROP = the rescale producing/dropped-side CRS (generation-only topology,
  // synthesized into the crs_plan from each rescale's dropped prime). Checked
  // before is_rescale so its distinct "RSD" prefix doesn't fall into "RES".
  const bool is_rescale_dropped = topology_key.substr(0, 3) == "RSD";
  const bool is_rescale = !is_rescale_dropped && topology_key.substr(0, 3) == "RES";
  const bool is_relin = topology_key.substr(0, 3) == "REL";
  const bool is_rotate = topology_key.substr(0, 3) == "ROT";

  // The ciphertext COMPONENT count this board must be built at. Ordinary
  // ciphertexts have 2, but EvalMod adds on a DEGREE-2 (pre-relin) ciphertext
  // carry 3 and one add works on a single polynomial. The capture records the
  // count in the topology key (_C<n>, emitted only when it differs from 2), and
  // it has to reach the board: proving a 3-component add with a 2-component
  // board SATISFIES -- the two it reads do add up -- while the third polynomial
  // never enters the statement and is left unbound.
  const std::size_t linop_ct =
      ::vfhe::linop_ct_size_from_topology_key(std::string(topology_key), kCtSize);

  // SHORT-BUFFER GUARD for the fixed-layout boards.
  //
  // add/sub/negate/intt/modswitch read `regions * kCtSize * N * mod_count * 8`
  // bytes out of a HEADERLESS buffer, with kCtSize baked into the board. If the
  // capture wrote fewer polynomials than the board expects, the witness loop
  // walks off the end. Measured: evalmod_add_00001 is captured with ct_size=1
  // (3 * 1 * 8192 * 17 * 8 = 3342336 bytes) while gen_board_add is built for
  // kCtSize=2 -- SIGSEGV, every time.
  //
  // A prover crash can wedge the GPU it was running on; that is how this host
  // went from 8 usable devices to 7. So a capture/board disagreement has to end
  // as a REFUSED job, never as a fault. This does not repair the disagreement --
  // the board would need to be built at the captured ct_size, which is a
  // different R1CS and so a different key -- it stops it costing a device, and
  // it counts as a failure rather than a silent skip so the tally still shows it.
  if (!g_crs_only && buf != nullptr) {
    const std::size_t regions =
        (topology_key.rfind("ADD_", 0) == 0 || is_sub)        ? 3u
        : (is_neg || is_intt || is_mswitch)                   ? 2u
                                                              : 0u;
    if (regions != 0u) {
      const std::size_t need =
          regions * linop_ct * kN * static_cast<std::size_t>(mod_count) * 8u;
      if (bytes < need) {
        std::cerr << "[LatticeZKSink] " << topology_key << " limb " << limb_index
                  << ": REFUSED -- trace buffer is " << bytes
                  << " bytes but this board reads " << need << " (ct_size="
                  << linop_ct << ", mod_count=" << mod_count
                  << "). The capture and the board disagree on the ciphertext"
                     " size; reading past the end would fault and can wedge a"
                     " GPU.\n";
        ++proof_fail_count_; job_count_fail();
        return;
      }
    }
  }
  // relin and rotate are the SAME key-switch circuit (so they share prove_relin
  // and its CRS cache); `fused` distinguishes relin (prepended multiply trace)
  // from rotate (standalone). The special prime P is a distinct factor: its mark
  // resolves to a role-P catalog slot, proved with the P-factor circuit at factor
  // index mod_count; base limbs use factor index limb_index.
  const bool is_ks = is_relin || is_rotate;
  const bool fused = is_relin;
  const bool is_p = slot->role == PrimeRole::P;

  // Backend-localized difference, expressed at the prover layer (the dispatch
  // keeps the backend). add/mul fall through to the shared prove_* for any
  // backend. RESCALE is now proved for Lattigo too: at the canonical-residue
  // level we prove at, Lattigo's rescale (i)NTT schedule + twiddle convention
  // and its round-half-up are VERIFIED IDENTICAL to SEAL's (the Go runtime emits
  // a canonical RescaleTraceLayout; ntt_trace.go reproduces Lattigo's nttLazy /
  // inttLazy de-Montgomerised, validated against the library), so the shared
  // canonical prove_rescale / prove_rescale_dropped bind it faithfully. Montgomery
  // form / lazy reduction are representation, not FHE math, and are out of scope
  // by design. RELIN and ROTATE are also proved for Lattigo, reusing the shared
  // key-switch gadgets. Both CENTER the mod-up RNS decomposition (centered_modup,
  // wrap=q_J). ROTATE additionally mirrors Lattigo's execution: key-switch c1 then
  // permute the OUTPUT (result = gamma(c0+ks)) using Lattigo's automorphism index
  // appended to the trace — lattigo_rotate, NOT SEAL's input permutation.
  const bool centered_modup = (backend == BackendKind::Lattigo);
  const bool lattigo_rotate = (backend == BackendKind::Lattigo && is_rotate);
  // Rotate's R1CS differs from relin's (output permutation, no multiply prefix), so
  // it needs a SEPARATE CRS cache. The circuit is BLUEPRINTED (built at its bucket's
  // cap, not at this op's exact level), so the in-memory ctx is keyed by that CAP —
  // one resident key per (field, op, bucket), matching the crs_id, which carries the
  // same cap. With num_maintenance_keys == 1 this is the chain top, i.e. the single
  // resident key the blueprint always gave.
  const std::uint32_t ks_bp_level = maintenance_cap_for(mod_count);
  // Key the resident context by the CRS_ID, which is the complete set of board
  // determinants: op kind, field slot, blueprint bucket and -- for a rotate -- the
  // offset. Anything coarser lets two DIFFERENT boards share one ProverContext,
  // and that failure is silent: ensure_crs returns early on a populated context,
  // so the second board never reaches the fnv comparison that exists to catch
  // exactly this. It proves against the first board's CRS, and `verify` rejects
  // the proof with no explanation.
  //
  // The old key was `cap`, bumped by 0x10000 for a LATTIGO rotate. That separated
  // one pair and missed two others:
  //   * the SEAL rotate (do_perm) from relin -- same cap, same key, and since the
  //     rotate runs first every SEAL relin base factor proved against the rotate's
  //     CRS. (The P factor was unaffected: do_perm is false for a P factor either
  //     way, so the two P boards ARE the same circuit.)
  //   * two rotations by DIFFERENT offsets -- both boards bake their permutation,
  //     both hashed to cap + 0x10000. Latent on Lattigo too, and precisely why a
  //     second rotation offset has never worked.
  const std::uint32_t ks_ctx_key = [&] {
    if (::vfhe::g_current_crs_id.empty()) {  // unplanned: fall back to the old key
      // KS1 is the same op kind at a DIFFERENT ring degree, so the fallback key --
      // which is only the maintenance cap -- would hand it the resident context of a
      // circuit relin at the same cap. ensure_crs returns early on a populated
      // context, so that swap is silent: it proves against the wrong-N board and
      // `verify` rejects it with nothing to point at.
      if (is_ks1) return ks_bp_level + 0x20000u;
      return lattigo_rotate ? (ks_bp_level + 0x10000u) : ks_bp_level;
    }
    std::uint64_t h = 1469598103934665603ull;  // FNV-1a over the crs_id
    for (unsigned char c : ::vfhe::g_current_crs_id) {
      h ^= c;
      h *= 1099511628211ull;
    }
    return static_cast<std::uint32_t>(h ^ (h >> 32));
  }();

  // crs_only: the constraint shape needs the key-switch special prime P (the
  // trace path reads it from the buffer header as aux_prime; it sets the mod-down
  // RnsDigitBinding wrap width). Derive it from the catalog so the CRS can be
  // built with no trace. EVERY key-switch is crs_only-enabled now: each one's
  // remaining trace dependence is a permutation rebuilt from the compile-time
  // rotation offset baked into the topology_key/crs_id -- the output automorphism
  // for a Lattigo rotate (rot_offset above), and, since SEAL's input-permutation
  // rotate got its Galois element derived the same way (seal_galois_elt), that one
  // too. It used to exclude the SEAL rotate, which left the board built with
  // P_prime = 0: u_bits_P collapses to 1, the two mod-down bindings come out 1 bit
  // wide with no wrap variable, and the key misses the prove-path board by exactly
  // 2*(u_bits_P-1)*N + 2*N constraints -- reported as an fnv mismatch at load, i.e.
  // "constraint system drifted", several steps from the cause.
  if (g_crs_only && is_ks && aux_prime == 0) aux_prime = active_ks_p_prime();
  // rescale bakes q_last (the dropped prime) as the RnsDigitBinding wrap. In the
  // active chain the surviving limbs are chain positions 0..mod_count-1 and the
  // dropped prime is position mod_count, so q_last = active_q_chain_prime(mod_count).
  // This requires mod_count to be part of the rescale crs_id (CrsPlan.h).
  // CHAIN-AWARE, via chain_digit_prime. active_q_chain_prime(mod_count) indexes the
  // 28-bit Q slots directly, which is correct ONLY on a uniform chain. With a 60-bit
  // q0 prepended (HECATE_LATTIGO_Q0BITS=60) q0 occupies chain position 0 and every
  // 28-bit prime shifts up by one, so that call returns the prime one position PAST
  // the dropped one. The crs_id's __u<bits>__ token comes from the compiler's
  // topology key, which knows the real chain, so the key is NAMED for the right
  // prime and BUILT for the wrong one: same crs_id, different constraint system,
  // and the load aborts with "fnv mismatch / constraint system drifted". Measured
  // on the q0=60 + 7x28 chain: mod_count=4 gave u=32 where the plan said u=31.
  // This is the same off-by-one chain_digit_prime already exists to prevent for the
  // centered-mod-up bindings; rescale simply was not using it.
  //
  // The key's own _D<slot> token (CrsPlan.h) is now the source, and chain_digit_prime
  // only the legacy fallback: it knows the q0 + 28-bit chain and nothing else, so on
  // the BOOTSTRAP chain -- whose drops are 39/56/60-bit stage primes -- it named a
  // 28-bit prime for rescale__*__u56/u60 (bits arrays 28 wide where the trace path
  // builds 56/60): every such key was baked for a different R1CS than the one proved,
  // which is the "fnv mismatch ... constraint system drifted" on ctos_rs_*. With the
  // kept-limb board now baking q_last itself (constrained wrap + range), the width
  // is not even enough -- the exact prime is.
  const std::string rs_drop_slot =
      is_rescale ? ::vfhe::rescale_dropped_slot_from_topology_key(
                       std::string(topology_key))
                 : std::string();
  const std::uint64_t rs_drop_prime =
      rs_drop_slot.empty() ? 0 : ::vfhe::catalog_prime_for_slot(rs_drop_slot);
  if (g_crs_only && is_rescale && aux_prime == 0)
    aux_prime = rs_drop_prime != 0 ? rs_drop_prime
                                   : chain_digit_prime(mod_count, chain_has_q0_60());
  if (!g_crs_only && is_rescale && rs_drop_prime != 0 && aux_prime != rs_drop_prime) {
    std::cerr << "[LatticeZKSink] " << topology_key << " limb " << limb_index
              << ": REFUSED -- the trace drops prime " << aux_prime
              << " but the key names " << rs_drop_slot << " (" << rs_drop_prime
              << "); the board would be built for the wrong q_last\n";
    ++proof_fail_count_; job_count_fail();
    return;
  }
  // modup's CONSUMING side takes the source prime q0 as aux_prime (it sets the
  // RnsDigitBinding wrap + width, i.e. the constraint shape). It is the bootstrap
  // chain's 60-bit bottom prime, so the catalog supplies it with no trace.
  if (g_crs_only && is_modup && aux_prime == 0) aux_prime = active_q0_60_prime();

  // Multi-P bootstrap family (MPKS / MPKSD / MPKSC / MPRANGE / MDP / MDRANGE). The
  // shape [N, L, nP, k, Q[L], P[nP]] used to be read straight off the trace buffer
  // here, which is exactly what kept these ops trace-BOUND: with buf=nullptr the
  // dispatch could not even pick a CRS key. mp_shape_load resolves it from the trace
  // header on the prove path and from the public-constants manifest on crs_only
  // (addressed by the L/nP/k tokens the topology_key carries), so both paths build
  // the identical board. The factor index = limb_index; its role (Q/P) is fi < L.
  // KS1 joins them not for its board but for its HEADER: it is the same
  // [N, L, nP, k, Q[L], P[nP]] preamble, and it is the only way this dispatch learns
  // the ring degree its board must be built at.
  // is_baby_combine BELONGS HERE and was missing. Its board is a multi-P key-switch
  // board like the rest -- prove_baby_combine reads shape.prime(fi), shape.P and
  // shape.k -- but leaving it out of this predicate meant mp_shape_load was never
  // called for a BABYC topology key, so mp_shape stayed DEFAULT CONSTRUCTED
  // (L=0, nP=0, Q/P empty) and prime(fi) returned 0.
  //
  // The symptom was not a missing-shape error, because nothing looked for the shape:
  // prove_baby_combine divided by that 0 and took SIGFPE. Measured on one keygen:
  // 90 jobs killed with a bare "Floating point exception (core dumped)" (2 per
  // ctos_ks buffer x 45 buffers), every one of the plan's 158 baby_combine keys
  // missing, and -- because vfhe_crs_gen's progress counter is passed+failed -- the
  // run advanced through the failures looking healthy for ~14 hours.
  //
  // Every other multi-P family was in this list, which is precisely why baby_combine
  // was the only one that crashed.
  const bool is_mp_family = is_mpks || is_mpks_digit || is_mpks_combine ||
                            is_baby_combine ||
                            is_mprange || is_moddown || is_moddown_range || is_ks1;
  MpShape mp_shape;
  std::vector<std::uint64_t> mp_idx;
  const MpShapeTokens mp_tok = mp_tokens_from_topology_key(std::string(topology_key));
  std::uint32_t mpkey = 0;        // per-factor CRS key = k*2 + role
  std::uint32_t mpcombinekey = 0; // SPLIT combine CRS key = component*2 + role
  std::uint32_t mp_shape_tag = 0; // (L, nP, d, fused) -- see below
  // BABYC CRS key: (digit count, component, Q-or-P) -- its whole shape.
  std::uint32_t babykey = 0;
  if (is_mp_family) {
    const char *mp_op = (is_moddown || is_moddown_range) ? "moddown"
                        : is_ks1                        ? "ks1"
                                                        : "mpks";
    if (!mp_shape_load(mp_op, buf, mp_tok, mp_shape)) {
      ++proof_fail_count_; job_count_fail();
      return;
    }
    const bool isQ = limb_index < mp_shape.L;
    mpkey = static_cast<std::uint32_t>(mp_shape.k * 2 + (isQ ? 1 : 0));
    // The per-process CRS caches below hold ONE key each and never re-check which
    // (`if (crs) return;`), so their map key must carry everything that makes a
    // different board: the shape and, for a fused program relin, the port map. A
    // run proving both a bootstrap key-switch and a program relin in one process
    // would otherwise prove the second against the first's key.
    mp_shape_tag = static_cast<std::uint32_t>(
        (((mp_shape.L & 0xFFu) * 16u + (mp_shape.nP & 0xFu)) * 64u + (mp_shape.k & 0x3Fu)) *
            2u + (::vfhe::mp_fused_tensor(std::string(topology_key)) ? 1u : 0u));
    mpcombinekey = static_cast<std::uint32_t>(aux_prime * 2 + (isQ ? 1 : 0)) +
                   mp_shape_tag * 8u;
    babykey = static_cast<std::uint32_t>(
        ((mp_shape.k * 2 + aux_prime) * 2 + (isQ ? 1 : 0)) * 2 + (babyc_giant ? 1 : 0));
    // The key-switch output automorphism (baked into the board's variable
    // selection) is trace tail on the prove path, manifest on crs_only.
    // Not for the GIANT-step BabyCombine: its board publishes the unrotated lazy
    // value (the accumulate applies the rotation), so it reads no automorphism --
    // and loading one would compare the rotation's real index against the identity
    // entry its Galois-free shape key names, a mismatch on every honest run.
    if (is_mpks || is_mpks_combine || (is_baby_combine && !babyc_giant)) {
      auto g = ::vfhe::layout_relin_multip(mp_shape.N, mp_shape.L, mp_shape.nP,
                                           mp_shape.k, 2);
      const std::uint64_t *trace_idx =
          g_crs_only ? nullptr
                     : reinterpret_cast<const std::uint64_t *>(
                           buf + (4 + mp_shape.L + mp_shape.nP) * 8 +
                           g.total_bytes + (mp_shape.L + mp_shape.nP) * 8);
      if (!mp_rot_idx_load(buf, trace_idx, mp_tok, mp_shape, mp_idx)) {
        ++proof_fail_count_; job_count_fail();
        return;
      }
    }
  }

  // KS1's relin layout sits after the self-describing header, and its special prime
  // comes from that header rather than from aux_prime -- the P side of the
  // encapsulation key is part of the shape, so reading it from the same place as N
  // keeps one source of truth. Null stays null: crs_only has no trace to offset into.
  const std::size_t ks1_hdr_bytes = (4 + mp_shape.L + mp_shape.nP) * 8;
  const std::uint8_t *ks1_buf = buf ? buf + ks1_hdr_bytes : nullptr;
  const std::uint64_t ks1_P = (is_ks1 && !mp_shape.P.empty()) ? mp_shape.P[0] : 0;

  // Records this proof's PUBLIC bit commitments (base extensions): "X" = the
  // mod-down CRT integer, "D<i>" = the mod-up digit integers. Every per-factor
  // proof + the X<P / digit ranges must agree on each, so the run can confirm the
  // separate per-field proofs are about the SAME shared integers.
  std::map<std::string, std::vector<std::uint8_t>> xbits_rec;

  // The split combine's two components share one crs_id; the component is the
  // artifact's `part` ("c<k>", from the topology key's _K token), so the two proofs
  // are two files and two planned boards rather than one overwriting the other.
  ScopedProofPart _mpksc_part(
      is_mpks_combine ? ::vfhe::mpksc_part_from_topology_key(std::string(topology_key))
                      : g_emit.part);

  bool ok = false;
  try {
    // 60-bit q0 (the Lattigo bootstrap-chain bottom prime, catalog Q0_60): a
    // 60-bit limb exceeds the native 128-bit proof budget (B_limb+B_proof+log n),
    // so it is proved on the CPU big-int path — the 60-bit field Fp_b60 over the
    // 256-bit SNARK ring RingBig<uint256, q_log> (Ring_common_big_pp, is_big ⇒
    // r1cs_lattice_snark_prove runs the CPU response generator instead of the
    // uint128 GPU kernels).
    //
    // The same holds beyond add/mul, for ALL ciphertext-arithmetic ops
    // (rescale/relin/rotate): the gadgets are field-generic, psi is recovered from
    // the trace (prove_rescale/prove_relin, not the field setup), and the P-factor
    // of any key-switch stays 28-bit (P0_28), so a P-factor proof's slot is never
    // q0 ⇒ is_p never holds here, and the P side is proved by the 28-bit switch.
    // We dispatch here and FALL THROUGH (no early return) so that, for rescale, the
    // producing-side divide-and-round binding below still runs on limb 0.
    //
    // GEN-ONLY (HECATE_CRS_GENONLY): ensure_crs bakes the key then throws
    // crs_genonly_done to skip the (pointless during setup) prove+verify. That throw
    // is a bare struct, NOT a std::exception, so it unwinds straight past the
    // std::exception catch below and out of on_trace_complete. For rescale that would
    // skip the PRODUCING-SIDE (rescale_dropped) key entirely — a distinct R1CS in the
    // dropped prime's field that only the limb-0 fall-through bakes — leaving it
    // permanently missing at prove time. So in gen-only we catch the kept-side throw
    // locally, still run the producing-side (which bakes its own key), then re-raise
    // so main() still counts this entry as crs-ready. (Single-key ops just re-raise.)
    bool genonly_deferred = false;
    try {
    const bool q0_big = (slot->value == 576475045954584577ULL);
    if (q0_big) {
      using BigFp = Fp_b60_template_pp<LWE::B60FpParamsBase>;
      using BigRing = Ring_common_big_pp<LWE::B60Cbig::q_log>;
      ok = is_mpks_digit
               ? prove_relin_multip_digit(
                     limb_index, static_cast<std::uint32_t>(aux_prime), buf,
                     mp_shape,
                     get_relin_multip_digit_ctx<BigFp, BigRing, LWE::B60Cbig>(
                         static_cast<std::uint32_t>(aux_prime) + mp_shape_tag * 64u),
                     &xbits_rec)
           : is_mpks_combine
               ? prove_relin_multip_combine(
                     limb_index, static_cast<std::uint32_t>(aux_prime), buf,
                     mp_shape, mp_idx.data(),
                     get_relin_multip_combine_ctx<BigFp, BigRing, LWE::B60Cbig>(mpcombinekey),
                     &xbits_rec)
           : is_baby_combine
               ? prove_baby_combine(
                     limb_index, static_cast<std::uint32_t>(aux_prime), buf,
                     mp_shape, mp_idx.data(),
                     get_baby_combine_ctx<BigFp, BigRing, LWE::B60Cbig>(babykey),
                     &xbits_rec, babyc_giant, bytes)
           : is_mprange_x
               ? prove_relin_multip_range_x(
                     buf, mp_shape,
                     get_relin_multip_range_ctx<BigFp, BigRing, LWE::B60Cbig>(),
                     &xbits_rec)
           : is_mprange_d
               ? prove_relin_multip_range_digit(
                     static_cast<std::size_t>(aux_prime), buf, mp_shape,
                     get_relin_multip_range_ctx<BigFp, BigRing, LWE::B60Cbig>(),
                     &xbits_rec)
           : is_moddown_range
               ? prove_moddown_range(
                     buf, mp_shape,
                     get_relin_multip_range_ctx<BigFp, BigRing, LWE::B60Cbig>(),
                     &xbits_rec)
           : is_moddown
               ? prove_moddown(
                     limb_index, buf, mp_shape,
                     get_moddown_ctx<BigFp, BigRing, LWE::B60Cbig>(mpkey), &xbits_rec)
           : is_mpks
               ? prove_relin_multip(
                     limb_index, buf, mp_shape, mp_idx.data(),
                     get_relin_multip_ctx<BigFp, BigRing, LWE::B60Cbig>(mpkey),
                     &xbits_rec)
           : is_permaccum
               ? prove_permaccum(
                     limb_index, aux_prime, buf,
                     get_permaccum_ctx<BigFp, BigRing, LWE::B60Cbig>(
                         static_cast<std::uint32_t>(aux_prime >> 16)))
           : is_lintrans
               ? prove_lineartransform(
                     limb_index, aux_prime, buf,
                     get_lintrans_ctx<BigFp, BigRing, LWE::B60Cbig>(
                         static_cast<std::uint32_t>(aux_prime >> 16)))
           : is_modup
               // In q0's own field this is normally the PRODUCING proof (wrap=0,
               // binding the shared integer). V[1] also lifts INTO q0, so the side
               // comes from the topology key, not from the field.
               ? prove_modup(modup_producing,
                             modup_producing ? slot->value : aux_prime, buf,
                             get_modup_ctx<BigFp, BigRing, LWE::B60Cbig>(
                                 modup_ctx_key(modup_producing, modup_strict)),
                             slot->value, modup_strict, limb_index, bytes)
           : is_ks1
               ? (is_p
                      ? prove_relin(
                            static_cast<std::uint32_t>(mp_shape.L), true,
                            static_cast<std::uint32_t>(mp_shape.L), ks1_P, ks1_buf,
                            false,
                            get_relin_p_ctx<BigFp, BigRing, LWE::B60Cbig>(ks_ctx_key),
                            slot->value, centered_modup, false, 0, mp_shape.N)
                      : prove_relin(
                            limb_index, false,
                            static_cast<std::uint32_t>(mp_shape.L), ks1_P, ks1_buf,
                            false,
                            get_relin_base_ctx<BigFp, BigRing, LWE::B60Cbig>(ks_ctx_key),
                            slot->value, centered_modup, false, 0, mp_shape.N))
           : is_ks
               ? prove_relin(
                     limb_index, false, mod_count, aux_prime, buf, fused,
                     get_relin_base_ctx<BigFp, BigRing, LWE::B60Cbig>(ks_ctx_key),
                     slot->value, centered_modup, lattigo_rotate, rot_offset)
           : is_rescale
               ? prove_rescale(limb_index, mod_count, aux_prime, buf,
                               get_rescale_ctx<BigFp, BigRing, LWE::B60Cbig>(aux_prime),
                               slot->value)
           : is_sub
               ? prove_sub(limb_index, mod_count, linop_ct, buf,
                           get_sub_ctx<BigFp, BigRing, LWE::B60Cbig>())
           : is_intt
               ? prove_intt(limb_index, mod_count, buf,
                            get_intt_ctx<BigFp, BigRing, LWE::B60Cbig>(),
                            slot->value)
           : is_pmul
               ? prove_plainop(true, limb_index, mod_count, buf,
                               get_mulcp_ctx<BigFp, BigRing, LWE::B60Cbig>(linop_ct),
                               linop_ct)
           : is_padd
               ? prove_plainop(false, limb_index, mod_count, buf,
                               get_addcp_ctx<BigFp, BigRing, LWE::B60Cbig>(linop_ct),
                               linop_ct)
           : is_neg
               ? prove_negate(limb_index, mod_count, buf,
                              get_negate_ctx<BigFp, BigRing, LWE::B60Cbig>())
           : is_mswitch
               ? prove_modswitch(
                     limb_index, mod_count, buf,
                     get_modswitch_ctx<BigFp, BigRing, LWE::B60Cbig>())
           : is_mul
               ? prove_multiplication(
                     limb_index, mod_count, buf,
                     get_mul_ctx<BigFp, BigRing, LWE::B60Cbig>())
               : prove_addition(limb_index, mod_count, linop_ct, buf,
                                get_add_ctx<BigFp, BigRing, LWE::B60Cbig>());
    }

    // Dispatch table is auto-generated from the prime catalog's
    // `prover_binding` fields (tools/prime_catalog.spec.yaml). To add a new
    // prover-bound prime: edit the spec and re-run gen_prime_catalog.py.
#define VFHE_BIND(SLOT_ID, VAL, PROVER_BASE, PROVER_PARAMS)                   \
  case VAL:                                                                    \
    ok = is_mpks_digit                                                        \
             ? prove_relin_multip_digit(                                       \
                   limb_index, (std::uint32_t)aux_prime, buf, mp_shape,        \
                   get_relin_multip_digit_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                              vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                              LWE::PROVER_PARAMS>((std::uint32_t)aux_prime + mp_shape_tag * 64u), &xbits_rec) \
         : is_mpks_combine                                                    \
             ? prove_relin_multip_combine(                                     \
                   limb_index, (std::uint32_t)aux_prime, buf, mp_shape,        \
                   mp_idx.data(),                                              \
                   get_relin_multip_combine_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                                vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                                LWE::PROVER_PARAMS>(mpcombinekey), &xbits_rec) \
         : is_baby_combine                                                    \
             ? prove_baby_combine(                                             \
                   limb_index, (std::uint32_t)aux_prime, buf, mp_shape,        \
                   mp_idx.data(),                                              \
                   get_baby_combine_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                        vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                        LWE::PROVER_PARAMS>(babykey), &xbits_rec, \
                   babyc_giant, bytes)                                         \
         : is_moddown                                                         \
             ? prove_moddown(                                                  \
                   limb_index, buf, mp_shape,                                  \
                   get_moddown_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                   vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                   LWE::PROVER_PARAMS>(mpkey), &xbits_rec)      \
         : is_mpks                                                            \
             ? prove_relin_multip(                                             \
                   limb_index, buf, mp_shape, mp_idx.data(),                   \
                   get_relin_multip_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                        vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                        LWE::PROVER_PARAMS>(mpkey), &xbits_rec) \
         : is_permaccum                                                       \
             ? prove_permaccum(                                                \
                   limb_index, aux_prime, buf,                                 \
                   get_permaccum_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                     vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                     LWE::PROVER_PARAMS>(                        \
                       (std::uint32_t)(aux_prime >> 16)))                       \
         : is_lintrans                                                         \
             ? prove_lineartransform(                                          \
                   limb_index, aux_prime, buf,                                 \
                   get_lintrans_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                    vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                    LWE::PROVER_PARAMS>(                         \
                       (std::uint32_t)(aux_prime >> 16)))                       \
         : is_modup                                                           \
             ? prove_modup(modup_producing,                                    \
                           modup_producing ? slot->value : aux_prime, buf,     \
                           get_modup_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                         vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                         LWE::PROVER_PARAMS>(                   \
                               modup_ctx_key(modup_producing, modup_strict)),   \
                           slot->value, modup_strict, limb_index, bytes)       \
         : is_ks1                                                              \
             ? (is_p                                                           \
                    ? prove_relin(                                             \
                          (std::uint32_t)mp_shape.L, true,                     \
                          (std::uint32_t)mp_shape.L, ks1_P, ks1_buf, false,    \
                          get_relin_p_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,\
                                          vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                          LWE::PROVER_PARAMS>(ks_ctx_key),      \
                          slot->value, centered_modup, false, 0, mp_shape.N)   \
                    : prove_relin(                                            \
                          limb_index, false,                                   \
                          (std::uint32_t)mp_shape.L, ks1_P, ks1_buf, false,    \
                          get_relin_base_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                             vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                             LWE::PROVER_PARAMS>(ks_ctx_key),   \
                          slot->value, centered_modup, false, 0, mp_shape.N))  \
         : is_ks                                                               \
             ? (is_p                                                           \
                    ? prove_relin(                                             \
                          mod_count, true, mod_count, aux_prime, buf, fused,   \
                          get_relin_p_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,\
                                          vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                          LWE::PROVER_PARAMS>(ks_ctx_key),      \
                          slot->value, centered_modup, lattigo_rotate, rot_offset) \
                    : prove_relin(                                            \
                          limb_index, false, mod_count, aux_prime, buf, fused, \
                          get_relin_base_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                             vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                             LWE::PROVER_PARAMS>(ks_ctx_key),   \
                          slot->value, centered_modup, lattigo_rotate, rot_offset)) \
         : is_rescale_dropped                                                  \
             ? prove_rescale_dropped(                                          \
                   mod_count, slot->value, buf,                               \
                   get_rescale_drop_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                        vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                        LWE::PROVER_PARAMS>())                 \
         : is_rescale                                                          \
             ? prove_rescale(                                                  \
                   limb_index, mod_count, aux_prime, buf,                      \
                   get_rescale_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,       \
                                   vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,  \
                                   LWE::PROVER_PARAMS>(aux_prime),             \
                   slot->value)                                               \
         : is_sub                                                              \
             ? prove_sub(limb_index, mod_count, linop_ct, buf,                           \
                   get_sub_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,  \
                               vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                               LWE::PROVER_PARAMS>())                          \
         : is_intt                                                             \
             ? prove_intt(limb_index, mod_count, buf,                          \
                   get_intt_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                LWE::PROVER_PARAMS>(),                         \
                   slot->value)                                                \
         : is_pmul                                                             \
             ? prove_plainop(                                                  \
                   true, limb_index, mod_count, buf,                          \
                   get_mulcp_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,         \
                                 vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,    \
                                 LWE::PROVER_PARAMS>(linop_ct), linop_ct)      \
         : is_padd                                                             \
             ? prove_plainop(                                                  \
                   false, limb_index, mod_count, buf,                         \
                   get_addcp_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,         \
                                 vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,    \
                                 LWE::PROVER_PARAMS>(linop_ct), linop_ct)      \
         : is_neg                                                              \
             ? prove_negate(                                                   \
                   limb_index, mod_count, buf,                                 \
                   get_negate_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,        \
                                  vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,   \
                                  LWE::PROVER_PARAMS>())                       \
         : is_mswitch                                                          \
             ? prove_modswitch(                                                \
                   limb_index, mod_count, buf,                                 \
                   get_modswitch_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,     \
                                     vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>, \
                                     LWE::PROVER_PARAMS>())                    \
         : is_mul                                                              \
             ? prove_multiplication(                                           \
                   limb_index, mod_count, buf,                                 \
                   get_mul_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,           \
                               vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,      \
                               LWE::PROVER_PARAMS>())                          \
             : prove_addition(                                                 \
                   limb_index, mod_count, linop_ct, buf,                                 \
                   get_add_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,           \
                               vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,      \
                               LWE::PROVER_PARAMS>());                         \
    break;
    // q0 (60-bit) was already dispatched on the big-int path above; only the
    // 28-bit prover-bound slots go through this switch.
    if (!q0_big) switch (slot->value) {
      VFHE_FOREACH_PROVER_BOUND_SLOT(VFHE_BIND)
#undef VFHE_BIND
      default:
        if (proof_skipped_count_ < 2) {
          std::cout << "[LatticeZKSink] limb " << limb_index << " slot "
                    << slot->id << " (prime " << slot->value
                    << ") not yet bound -- need matching B28C15_<n> + "
                       "Fp_b28_template_pp<B28FpParamsBase<n>> in "
                       "lattice-zksnark. skipped.\n";
        }
        ++proof_skipped_count_; job_count_skipped();
        return;
    }
    } catch (const vfhe::crs_genonly_done &) {
      // Kept-side key baked (or already present). Fall through to the producing-side
      // so it bakes too, then re-raise at the end.
      genonly_deferred = true;
    }

    // PRODUCING-SIDE rescale binding: run ONCE per op (on the first surviving
    // limb) in the DROPPED prime's field, switching on aux_prime = q_last. This
    // ties the divide-and-round advice the kept-limb proofs consume to
    // iNTT(operand_last); without it those proofs are vacuous. If q_last is not
    // prover-bound, the producing proof can't run -> the op stays unbound (warn).
    // In gen-only the kept side threw (genonly_deferred), so `ok` was never set;
    // run the producing-side regardless so its key gets baked.
    if ((ok || genonly_deferred) && is_rescale && limb_index == 0 && aux_prime != 0) {
      // The dropped-side board is a DIFFERENT R1CS than the kept-side rescale and is
      // keyed by the DROPPED prime's field (crs_id rescale_dropped__<slot>), which
      // the crs_plan generated separately (RSDROP entries). Point g_current_crs_id
      // at that key for the duration (it is the kept-side rescale crs_id here);
      // restore after so the outer dispatch is unaffected.
      const std::string _saved_crs_id = g_current_crs_id;
      const std::string _drop_slot = slot_id_of_prime(aux_prime);
      g_current_crs_id =
          _drop_slot.empty()
              ? std::string()
              : make_crs_id("rescale_dropped", _drop_slot, 0, kCrsGadgetVersion);
      struct RestoreCrsId {
        const std::string &saved;
        ~RestoreCrsId() { g_current_crs_id = saved; }
      } _restore_crs_id{_saved_crs_id};
      // A different board than the kept-side rescale under the SAME (op, limb), so
      // it needs its own name on disk or the two artifacts collide.
      ScopedProofPart _drop_part("drop");
      bool drop_ok = false, drop_bound = true;
      switch (aux_prime) {
#define VFHE_BIND_DROP(SLOT_ID, VAL, PROVER_BASE, PROVER_PARAMS)              \
  case VAL:                                                                  \
    drop_ok = prove_rescale_dropped(                                         \
        mod_count, aux_prime, buf,                                           \
        get_rescale_drop_ctx<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,           \
                             vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,      \
                             LWE::PROVER_PARAMS>());                         \
    break;
        VFHE_FOREACH_PROVER_BOUND_SLOT(VFHE_BIND_DROP)
#undef VFHE_BIND_DROP
        default:
          drop_bound = false;
      }
      if (!drop_bound) {
        std::cerr << "[LatticeZKSink] rescale producing-side prime " << aux_prime
                  << " not prover-bound -- divide-and-round advice UNBOUND "
                     "(kept-limb proof not yet authentic)\n";
      } else {
        ok = ok && drop_ok;
      }
    }
    // Gen-only: the kept side deferred its crs_genonly_done so the producing-side
    // could bake. If the producing-side didn't itself throw (non-rescale, or its key
    // already existed), re-raise now so main() counts the entry as crs-ready.
    if (genonly_deferred) throw vfhe::crs_genonly_done{};
  } catch (const std::exception &e) {
    std::cerr << "[LatticeZKSink] exception while proving limb " << limb_index
              << ": " << e.what() << "\n";
    ++proof_fail_count_; job_count_fail();
    return;
  }

  // Cross-proof chaining: every base-extension proof (per factor + the ranges)
  // commits the same shared integers (X, digits) via PUBLIC bits; record + compare
  // each so the run confirms the separate per-field proofs agree (sound).
  for (auto &kv : xbits_rec) record_chain(kv.first, kv.second);

  if (ok) {
    ++proof_pass_count_; job_count_pass();
  } else {
    ++proof_fail_count_; job_count_fail();
    std::cerr << "[LatticeZKSink] proof FAILED for limb " << limb_index
              << " slot " << slot->id << "\n";
  }
}

// ===========================================================================
// REGION / UNIVERSAL crs_only keygen. A region key proves all pointwise ops of a
// region for one prime slot in ONE R1CS (pbgen::gen_board_region, a concatenation
// of per-member sub-boards); the universal key is the fixed {add,mul,mulcp,addcp}
// superset. These keys are ONLY generated on the crs_only path (no witness/prove
// path yet), so they are handled in a self-contained branch that never enters the
// big on_trace_complete dispatch. Topology-key format:
//   region:    REGION_<hash>_K_<k0-k1-..>_LIMB_<i>_<slot>   -> crs_id "region_<hash>"
//   universal: UNIVERSAL_LIMB_<i>_<slot>                    -> crs_id "universal"
// Field (native 28-bit vs big-int 60-bit) is selected per slot exactly as the
// single-op dispatch, via vfhe_Fp/vfhe_Ring over the prover-bound slot's params.
// ===========================================================================
template <typename ppT, typename cpT, typename Params>
static void gen_crs_region_impl(const std::vector<pbgen::RegionMember> &members,
                                const pbgen::RegionSrcMap &srcs) {
  using FieldT = libff::Fr<ppT>;

  // CRS-ONLY FAST SKIP, at the point the region board is actually constructed.
  //
  // This is the only place a region board is built for key generation, so the check
  // belongs here rather than at any of the dispatch sites above it -- guards placed
  // there missed because the caller that reaches this function varies (universal vs
  // scheduler-dispatched) and because g_crs_only is not set in every one of them.
  // Here the question is unconditional and local: the key this board would produce
  // is named by g_current_crs_id, and if that file already exists the board has no
  // purpose. This function only ever GENERATES a key (proving goes through
  // prove_region_impl), so skipping on a hit is always correct.
  //
  // The MISS/inactive branches print too: a silent fall-through is what made the
  // three previous attempts look like the guard "did nothing" when in fact it was
  // probing the wrong path (crs_plan_backend() defaults to "seal" when the backend
  // has not been stamped, so the probe looked under <plan_dir>/seal/).
  if (::vfhe::crs_plan_dir() && !g_current_crs_id.empty()) {
    const std::string ppath = ::vfhe::crs_plan_path(g_current_crs_id);
    std::ifstream probe(ppath, std::ios::binary);
    if (probe.good()) {
      std::cout << "[crs-plan] SKIP(region) " << g_current_crs_id
                << " (key present; board not built)" << std::endl;
      return;
    }
    std::cout << "[crs-plan] region MISS " << g_current_crs_id << " -> building ("
              << ppath << ")" << std::endl;
  } else {
    std::cout << "[crs-plan] region guard INACTIVE plan_dir="
              << (::vfhe::crs_plan_dir() ? ::vfhe::crs_plan_dir() : "unset")
              << " crs_id='" << g_current_crs_id << "'" << std::endl;
  }

  static ProverContext<ppT, cpT, Params> ctx;
  ctx.ensure_params();
  libsnark::protoboard<FieldT> pb;
  auto board = pbgen::gen_board_region<FieldT>(pb, kN, kCtSize, members, srcs);
  // Region ports are the region's EXTERNAL boundary only: internally-fed operands
  // were aliased onto their producer's result by gen_board_region and are not
  // boundary wires (see add_connect's RegionBoard overload).
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, board, kN);
  // GENONLY: ensure_crs bakes the key + throws crs_genonly_done (caught by the
  // prove tool). Otherwise it just LOADs (untrusted-prover policy).
  ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); }, &_ports);
}

// PROVE a region: fill each member sub-board from that member's trace buffer
// (the SAME per-op trace formats the single-op provers read), then one SNARK
// prove+verify over the whole concatenated board. `bufs[j]` is member j's trace
// for THIS limb; g_current_crs_id must already be set to the per-slot region key.
template <typename ppT, typename cpT, typename Params>
static bool prove_region_impl(const std::vector<pbgen::RegionMember> &members,
                              const pbgen::RegionSrcMap &srcs,
                              const std::vector<const std::uint8_t *> &bufs,
                              std::uint32_t limb_index, std::uint32_t mod_count,
                              const std::string &crs_id) {
  using FieldT = libff::Fr<ppT>;
  // One persistent ctx per prover field; reload the CRS only when the key changes
  // (ensure_crs short-circuits on a populated ctx, so a stale key would leak).
  static ProverContext<ppT, cpT, Params> ctx;
  static std::string last_crs_id;
  ctx.ensure_params();
  if (last_crs_id != g_current_crs_id) {
    ctx.crs.reset();
    ctx.vk.reset();
    last_crs_id = g_current_crs_id;
  }

  // CRS-ONLY FAST SKIP on the PROVE path.
  //
  // Counter-intuitively this is where region keygen actually runs: a
  // HECATE_CRS_GENONLY=1 pass dispatches regions through the ordinary prove flow,
  // and ensure_crs below either bakes the key or -- when it already exists --
  // refreshes its meta and throws crs_genonly_done. Either way the proof never
  // completes, which is why no region marker is ever logged and why guards placed
  // in gen_crs_region_impl never fired: that function is not on this path.
  //
  // So in genonly mode a board whose key is already on disk is pure waste. Gate on
  // the ENV, not g_crs_only: that flag is set only inside generate_crs_only, which
  // is a different call stack from this one.
  if (std::getenv("HECATE_CRS_GENONLY") && ::vfhe::crs_plan_dir() &&
      !g_current_crs_id.empty()) {
    const std::string ppath = ::vfhe::crs_plan_path(g_current_crs_id);
    std::ifstream probe(ppath, std::ios::binary);
    if (probe.good()) {
      std::cout << "[crs-plan] SKIP(region) " << g_current_crs_id
                << " (key present; board not built)" << std::endl;
      return true;
    }
    std::cout << "[crs-plan] region MISS " << g_current_crs_id << " -> building ("
              << ppath << ")" << std::endl;
  }

  // PHASE ACCOUNTING for region keygen. Five separate attempts to bake the last
  // region keys died with the host out of memory, and log-level evidence could not
  // separate the two candidate phases: board construction (gen_board_region) versus
  // key generation (ensure_crs). Print RSS either side of each so the next failure
  // names its own cause instead of inviting another guess.
  // Per-call counter: if RSS at ENTER climbs from one region key to the next, the
  // growth is retained across calls (a leak, or the static ProverContext/CRS below
  // being kept alive) rather than one board's working set. That is the single most
  // useful discriminator and it is invisible in any single key's log.
  static std::atomic<unsigned> _rgn_calls{0};
  const unsigned _call = ++_rgn_calls;
  const double _rss0 = proc_rss_bytes() / 1073741824.0;
  std::cout << "[region-mem] #" << _call << " " << g_current_crs_id
            << " ENTER rss=" << _rss0 << "GB members=" << members.size()
            << " threads=" << std::thread::hardware_concurrency() << std::endl;

  libsnark::protoboard<FieldT> pb;
  pbgen::RegionBoard<FieldT> board;
  {
    RssTicker _t("#" + std::to_string(_call) + " gen_board_region");
    board = pbgen::gen_board_region<FieldT>(pb, kN, kCtSize, members, srcs);
  }

  const double _rss1 = proc_rss_bytes() / 1073741824.0;
  std::cout << "[region-mem] #" << _call << " " << g_current_crs_id
            << " BOARD BUILT rss=" << _rss1 << "GB (+" << (_rss1 - _rss0)
            << "GB) constraints=" << pb.num_constraints()
            << " vars=" << pb.num_variables()
            << " inputs=" << pb.num_inputs() << std::endl;
  // Boundary port map (ConnectSpec.h) for the region's EXTERNAL wires. Derived
  // here on the PROVE path, not just at keygen: a region proof is where most of
  // this pipeline's ops actually get proved, so without observing these ports the
  // region path contributes nothing to the inter-proof binding at all. Ports are
  // named per member ("m<j>.out.0"); ChainVerifier maps the board position back to
  // the member's own op_index, since a region is dispatched under its region id.
  const ::vfhe::ConnectSpec _ports = pbgen::add_connect<FieldT>(pb, board, kN);

  const std::size_t bpp = kN * static_cast<std::size_t>(mod_count) * sizeof(std::uint64_t);
  const std::size_t limb_off =
      static_cast<std::size_t>(limb_index) * kN * sizeof(std::uint64_t);

  // Members are filled in board order, and an aliased operand's producer always
  // precedes it (gen_board_region rejects forward refs), so by the time member j is
  // reached its aliased inputs already HOLD the producer's result — writing them
  // again from j's own trace would be a redundant store of the same variable. Skip
  // those writes: the wire is now one variable, so an inconsistent trace shows up as
  // an is_satisfied() failure rather than being silently papered over.
  for (std::size_t j = 0; j < members.size(); ++j) {
    const std::uint8_t *buf = bufs[j];
    auto &sub = board.subs[j];
    auto u64 = [&](std::size_t off) {
      return reinterpret_cast<const std::uint64_t *>(buf + off);
    };
    if (members[j] == pbgen::RegionMember::Add) {
      const std::size_t per_operand = kCtSize * bpp;
      auto p = [&](std::size_t reg, std::size_t poly) {
        return u64(reg * per_operand + poly * bpp + limb_off);
      };
      for (std::size_t pp = 0; pp < kCtSize; ++pp) {
        const std::uint64_t *a = p(0, pp), *b = p(1, pp), *c = p(2, pp);
        for (std::size_t i = 0; i < kN; ++i) {
          if (sub.src[0] < 0) pb.val(sub.v[0][pp * kN + i]) = FieldT(a[i]);
          if (sub.src[1] < 0) pb.val(sub.v[1][pp * kN + i]) = FieldT(b[i]);
          pb.val(sub.v[2][pp * kN + i]) = FieldT(c[i]);
        }
      }
    } else if (members[j] == pbgen::RegionMember::Mul) {
      const std::size_t op0 = 0, op1 = kCtSize * bpp, res = 2 * kCtSize * bpp;
      auto p = [&](std::size_t base, std::size_t poly) {
        return u64(base + poly * bpp + limb_off);
      };
      const std::uint64_t *a0 = p(op0, 0), *a1 = p(op0, 1), *b0 = p(op1, 0),
                          *b1 = p(op1, 1), *c0 = p(res, 0), *c1 = p(res, 1),
                          *c2 = p(res, 2);
      for (std::size_t i = 0; i < kN; ++i) {
        if (sub.src[0] < 0) {
          pb.val(sub.v[0][i]) = FieldT(a0[i]);
          pb.val(sub.v[1][i]) = FieldT(a1[i]);
        }
        if (sub.src[1] < 0) {
          pb.val(sub.v[2][i]) = FieldT(b0[i]);
          pb.val(sub.v[3][i]) = FieldT(b1[i]);
        }
        pb.val(sub.v[4][i]) = FieldT(c0[i]);
        pb.val(sub.v[5][i]) = FieldT(c1[i]);
        pb.val(sub.v[6][i]) = FieldT(c2[i]);
        pb.val(sub.v[7][i]) = pb.val(sub.v[0][i]) * pb.val(sub.v[3][i]);  // t01=a0*b1
        pb.val(sub.v[8][i]) = pb.val(sub.v[1][i]) * pb.val(sub.v[2][i]);  // t10=a1*b0
      }
    } else if (members[j] == pbgen::RegionMember::Negate) {
      const ::vfhe::TraceParams tp{kN, static_cast<std::size_t>(mod_count), 0};
      const ::vfhe::NegateTraceLayout L = ::vfhe::layout_negate(tp, kCtSize);
      for (std::size_t pp = 0; pp < kCtSize; ++pp) {
        const std::uint64_t *a =
            u64(L.operand_byte_offset + pp * bpp + limb_off);
        const std::uint64_t *c =
            u64(L.result_byte_offset + pp * bpp + limb_off);
        for (std::size_t i = 0; i < kN; ++i) {
          if (sub.src[0] < 0) pb.val(sub.v[0][pp * kN + i]) = FieldT(a[i]);
          pb.val(sub.v[2][pp * kN + i]) = FieldT(c[i]);
        }
      }
    } else {  // Mulcp / Addcp
      const ::vfhe::TraceParams tp{kN, static_cast<std::size_t>(mod_count), 0};
      const ::vfhe::PlainOpTraceLayout L = ::vfhe::layout_plainop(tp, kCtSize);
      const std::uint64_t *pt = u64(L.plaintext_byte_offset + limb_off);
      for (std::size_t pp = 0; pp < kCtSize; ++pp) {
        const std::uint64_t *a =
            u64(L.operand_byte_offset + pp * L.bytes_per_poly + limb_off);
        const std::uint64_t *c =
            u64(L.result_byte_offset + pp * L.bytes_per_poly + limb_off);
        for (std::size_t i = 0; i < kN; ++i) {
          if (sub.src[0] < 0) pb.val(sub.v[0][pp * kN + i]) = FieldT(a[i]);
          pb.val(sub.v[2][pp * kN + i]) = FieldT(c[i]);
        }
      }
      for (std::size_t i = 0; i < kN; ++i) pb.val(sub.v[1][i]) = FieldT(pt[i]);
    }
  }

  if (prover_selfcheck() && !pb.is_satisfied()) {
    std::cerr << "[LatticeZKSink] region R1CS not satisfied (" << crs_id
              << ") limb " << limb_index << "\n";
    // DIAGNOSTIC: isolate which member's sub-board fails (member index + kind +
    // first failing coefficient), evaluated directly in FieldT.
    const std::size_t ctvd = kCtSize * kN;
    for (std::size_t jd = 0; jd < board.subs.size(); ++jd) {
      auto &sd = board.subs[jd];
      std::size_t bad = 0;
      std::string detail;
      auto flag = [&](bool cond, const char *what, std::size_t at) {
        if (!cond) { if (!bad) detail = std::string(what) + " @" + std::to_string(at); ++bad; }
      };
      if (sd.kind == pbgen::RegionMember::Add) {
        for (std::size_t i = 0; i < ctvd; ++i)
          flag(pb.val(sd.v[0][i]) + pb.val(sd.v[1][i]) == pb.val(sd.v[2][i]), "add a+b!=c", i);
      } else if (sd.kind == pbgen::RegionMember::Mul) {
        for (std::size_t i = 0; i < kN; ++i) {
          flag(pb.val(sd.v[0][i]) * pb.val(sd.v[2][i]) == pb.val(sd.v[4][i]), "mul a0*b0!=c0", i);
          flag(pb.val(sd.v[1][i]) * pb.val(sd.v[3][i]) == pb.val(sd.v[6][i]), "mul a1*b1!=c2", i);
          flag(pb.val(sd.v[7][i]) + pb.val(sd.v[8][i]) == pb.val(sd.v[5][i]), "mul t01+t10!=c1", i);
        }
      } else if (sd.kind == pbgen::RegionMember::Negate) {
        for (std::size_t i = 0; i < ctvd; ++i)
          flag(pb.val(sd.v[0][i]) + pb.val(sd.v[2][i]) == FieldT::zero(), "negate a+c!=0", i);
      } else if (sd.kind == pbgen::RegionMember::Mulcp) {
        for (std::size_t p = 0; p < kCtSize; ++p)
          for (std::size_t i = 0; i < kN; ++i)
            flag(pb.val(sd.v[0][p*kN+i]) * pb.val(sd.v[1][i]) == pb.val(sd.v[2][p*kN+i]), "mulcp a*pt!=c", p*kN+i);
      } else { // Addcp
        for (std::size_t i = 0; i < kN; ++i)
          flag(pb.val(sd.v[0][i]) + pb.val(sd.v[1][i]) == pb.val(sd.v[2][i]), "addcp a+pt!=c(poly0)", i);
        for (std::size_t p = 1; p < kCtSize; ++p)
          for (std::size_t i = 0; i < kN; ++i)
            flag(pb.val(sd.v[0][p*kN+i]) == pb.val(sd.v[2][p*kN+i]), "addcp a!=c(poly>0)", p*kN+i);
      }
      if (bad)
        std::cerr << "  [region-dbg] member " << jd << " kind=" << (int)sd.kind
                  << " FAILS: " << detail << " (" << bad << " bad coeffs)\n";
    }
    return false;
  }
  // HECATE_CHAIN_ONLY: witness built and (with HECATE_PROVER_SELFCHECK) checked;
  // write the statement for the keyless composition sweep and stop before the key.
  // Every other board already did this; a region board did not, so a keyless sweep
  // needed the region keys on disk and, without them, presented none of the
  // program's region-member ports at all.
  chain_only_statement<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index);
  if (std::getenv("HECATE_CHAIN_ONLY")) return true;
  // Second half of the region phase accounting. ensure_crs is the other candidate
  // for the blow-up, and in genonly mode it throws crs_genonly_done on success --
  // so without catching it, "the log stops here" is all we ever learn. Wrap it: the
  // ticker attributes any growth to THIS phase while it runs, and the catch reports
  // the size actually reached before the throw unwinds.
  {
    const double _rss2 = proc_rss_bytes() / 1073741824.0;
    std::cout << "[region-mem] " << g_current_crs_id
              << " PRE-ensure_crs rss=" << _rss2 << "GB cs_constraints="
              << pb.num_constraints()
              << " cs_vars=" << pb.num_variables()
              << " cs_inputs=" << pb.num_inputs()
              << std::endl;
    try {
      RssTicker _t("ensure_crs " + g_current_crs_id);
      ensure_crs<ppT, cpT, Params>(ctx.crs, ctx.vk, [&] { return pb.get_constraint_system(); },
                                   &_ports);
    } catch (...) {
      const double _rss3 = proc_rss_bytes() / 1073741824.0;
      std::cout << "[region-mem] " << g_current_crs_id
                << " POST-ensure_crs(threw: genonly done or error) rss=" << _rss3
                << "GB (+" << (_rss3 - _rss2) << "GB over the phase)"
                << std::endl;
      throw;
    }
    const double _rss3 = proc_rss_bytes() / 1073741824.0;
    std::cout << "[region-mem] " << g_current_crs_id
              << " POST-ensure_crs rss=" << _rss3 << "GB (+" << (_rss3 - _rss2)
              << "GB over the phase)" << std::endl;
  }
  auto proof = vfhe_timing::prove<ppT, cpT, Params>(
      *ctx.crs, pb.primary_input(), pb.auxiliary_input());
  std::cout << "[LatticeZKSink] region " << crs_id << " limb " << limb_index
            << " members=" << members.size()
            << " constraints=" << pb.num_constraints()
            << " proof=OK\n";
  record_proof<FieldT>(Params::p_int, _ports, pb.primary_input(), limb_index, proof);
  return true;
}

static const PrimeSlot *region_slot_of(const std::string &tk) {
  const std::size_t lp = tk.rfind("_LIMB_");
  if (lp == std::string::npos) return nullptr;
  std::size_t i = lp + 6;
  while (i < tk.size() && tk[i] >= '0' && tk[i] <= '9') ++i;
  if (i < tk.size() && tk[i] == '_') ++i;
  return find_slot(tk.substr(i));
}

static void gen_crs_region_universal(const std::string &tk) {
  const bool universal = tk.rfind("UNIVERSAL_", 0) == 0;
  std::vector<pbgen::RegionMember> members;
  pbgen::RegionSrcMap srcs;  // universal: members are independent, no internal wires
  std::string crs_id;
  if (universal) {
    members = {pbgen::RegionMember::Add, pbgen::RegionMember::Mul,
               pbgen::RegionMember::Mulcp, pbgen::RegionMember::Addcp,
               pbgen::RegionMember::Negate};
    crs_id = "universal";
  } else {
    pbgen::RegionSpec spec = pbgen::parse_region_spec(tk);
    members = std::move(spec.members);
    srcs = std::move(spec.srcs);
    const std::size_t kp = tk.find("_K_");
    crs_id = "region_" + (kp != std::string::npos ? tk.substr(7, kp - 7)
                                                  : std::string());
  }
  if (members.empty()) {
    std::cerr << "[region] no members parsed from " << tk << "\n";
    return;
  }
  const PrimeSlot *slot = region_slot_of(tk);
  if (!slot) {
    std::cerr << "[region] bad/absent slot in " << tk << "\n";
    return;
  }
  // Embed the slot in the crs_id so each per-slot board gets its own file
  // (mirrors the per-op convention add__Q14_28). The logical region key in
  // region_plan.json is slot-independent; the physical keys are per-slot.
  g_current_crs_id = crs_id + "__" + std::string(slot->id);

  // (The region fast-skip lives in gen_crs_region_impl, at the board construction
  // itself -- a guard here never fired because this function is not the only path
  // that reaches the board build.)

  // The 60-bit q0 (Q0_60) is NOT in the prover-bound switch below (that is only the
  // 28-bit native slots); it is proved on the big-int CPU path, exactly as the
  // per-op q0_big branch in on_trace_complete.
  if (slot->value == 576475045954584577ULL) {
    gen_crs_region_impl<Fp_b60_template_pp<LWE::B60FpParamsBase>,
                        Ring_common_big_pp<LWE::B60Cbig::q_log>, LWE::B60Cbig>(
        members, srcs);
    return;
  }
  switch (slot->value) {
#define VFHE_RGN(SLOT_ID, VAL, PROVER_BASE, PROVER_PARAMS)                      \
  case VAL:                                                                     \
    gen_crs_region_impl<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,          \
                        vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,        \
                        LWE::PROVER_PARAMS>(members, srcs);                     \
    break;
    VFHE_FOREACH_PROVER_BOUND_SLOT(VFHE_RGN)
#undef VFHE_RGN
  default:
    std::cerr << "[region] slot " << slot->id << " (prime " << slot->value
              << ") not prover-bound; skipped.\n";
    return;
  }
}

// PROVE path for region / universal keys (live runtime integration): given the
// member traces for one region instance at one limb, fill the concatenated board
// and produce ONE verifying proof. Parses members + slot + crs_id exactly like the
// keygen path so the same key file is addressed.
bool LatticeZKSink::prove_region(
    const std::string &topology_key,
    const std::vector<std::vector<std::uint8_t>> &member_bufs,
    std::uint32_t limb_index, std::uint32_t mod_count,
    std::uint32_t seg_offset) {
  const bool universal = topology_key.rfind("UNIVERSAL_", 0) == 0;
  std::vector<pbgen::RegionMember> members;
  pbgen::RegionSrcMap srcs;  // universal: independent sub-boards, no internal wires
  std::string crs_id;
  // The UNIVERSAL fallback (region-builder couldn't admit a dedicated region key)
  // proves ONE op against the fixed 4-member superset board {add,mul,mulcp,addcp},
  // ZERO-FILLING the three sub-boards this op does not use (0=0*0 / 0=0+0 satisfy
  // their constraints). The caller sends the single real op trace; its kind is
  // encoded as UNIVERSAL_<kind>_LIMB_<li>_<slot>. One shared key per slot serves
  // every op kind.
  std::vector<std::vector<std::uint8_t>> universal_bufs;
  if (universal) {
    members = {pbgen::RegionMember::Add, pbgen::RegionMember::Mul,
               pbgen::RegionMember::Mulcp, pbgen::RegionMember::Addcp,
               pbgen::RegionMember::Negate};
    crs_id = "universal";
    pbgen::RegionMember real_kind = pbgen::RegionMember::Add;
    const std::size_t lp = topology_key.find("_LIMB_");
    const std::string k = topology_key.substr(
        10, lp == std::string::npos ? std::string::npos : lp - 10);
    if (k == "mul") real_kind = pbgen::RegionMember::Mul;
    else if (k == "mulcp") real_kind = pbgen::RegionMember::Mulcp;
    else if (k == "addcp") real_kind = pbgen::RegionMember::Addcp;
    else if (k == "negate") real_kind = pbgen::RegionMember::Negate;
    else real_kind = pbgen::RegionMember::Add;
    const std::size_t bpp =
        kN * static_cast<std::size_t>(mod_count) * sizeof(std::uint64_t);
    const std::size_t zsize = (2 * kCtSize + 3) * bpp;  // >= any member's buffer
    universal_bufs.resize(members.size());
    for (std::size_t j = 0; j < members.size(); ++j) {
      if (members[j] == real_kind && !member_bufs.empty())
        universal_bufs[j] = member_bufs[0];      // the real op's trace
      else
        universal_bufs[j].assign(zsize, 0);       // zeros for the unused sub-board
    }
  } else {
    pbgen::RegionSpec spec = pbgen::parse_region_spec(topology_key);
    members = std::move(spec.members);
    srcs = std::move(spec.srcs);
    const std::size_t kp = topology_key.find("_K_");
    crs_id = "region_" + (kp != std::string::npos ? topology_key.substr(7, kp - 7)
                                                  : std::string());
  }
  // GROUPED BOARDS. The region-builder may concatenate several distinct shapes onto
  // one key; this instance is one contiguous SEGMENT of that board, and the other
  // shapes' positions are zero-filled. Zeros satisfy their own sub-boards (0=0+0,
  // 0*pt=0) and, having no `in` port bound to any op, assert nothing -- which is the
  // same argument the universal key above already rests on, generalized from
  // "one live member of five" to "one live segment of N".
  //
  // This is the ONLY place the padding is synthesized: the caller ships just its own
  // members, so nothing upstream has to know the board is shared.
  //
  // SHARP EDGE. The count check below catches a caller that sends the wrong NUMBER
  // of buffers, but nothing here catches a caller that sends the right number at the
  // WRONG OFFSET -- the buffers are placed, the counts agree, and the only symptom
  // is an unsatisfied R1CS with no indication of why. That is not hypothetical: the
  // PROVE_REGION server command (tools/vfhe_prove_tool.cpp) initially did not parse
  // the "--seg" token the scheduler forwards, so every segment landed at offset 0
  // and a grouped run failed exactly this way. If another caller is ever added, the
  // offset is the thing to check first.
  std::vector<std::vector<std::uint8_t>> grouped_bufs;
  if (!universal && members.size() > member_bufs.size()) {
    const std::size_t bpp =
        kN * static_cast<std::size_t>(mod_count) * sizeof(std::uint64_t);
    const std::size_t zsize = (2 * kCtSize + 3) * bpp;  // >= any member's buffer
    if (seg_offset + member_bufs.size() > members.size()) {
      std::cerr << "[region-prove] segment [" << seg_offset << ","
                << seg_offset + member_bufs.size() << ") does not fit a "
                << members.size() << "-member board (" << topology_key << ")\n";
      ++proof_fail_count_; job_count_fail();
      return false;
    }
    grouped_bufs.resize(members.size());
    for (std::size_t j = 0; j < members.size(); ++j) {
      if (j >= seg_offset && j - seg_offset < member_bufs.size())
        grouped_bufs[j] = member_bufs[j - seg_offset];
      else
        grouped_bufs[j].assign(zsize, 0);
    }
  }
  const std::vector<std::vector<std::uint8_t>> &eff_bufs =
      universal ? universal_bufs
                : (grouped_bufs.empty() ? member_bufs : grouped_bufs);
  if (members.empty() || members.size() != eff_bufs.size()) {
    std::cerr << "[region-prove] member/buffer count mismatch: " << members.size()
              << " members vs " << eff_bufs.size() << " buffers ("
              << topology_key << ")\n";
    ++proof_fail_count_; job_count_fail();
    return false;
  }
  const PrimeSlot *slot = region_slot_of(topology_key);
  if (!slot) {
    std::cerr << "[region-prove] bad/absent slot in " << topology_key << "\n";
    ++proof_fail_count_; job_count_fail();
    return false;
  }
  g_current_crs_id = crs_id + "__" + std::string(slot->id);
  // The region path bypasses on_trace_complete, which is what normally stamps the
  // backend namespace, so set it here too or the key resolves under no backend.
  g_crs_backend_name = backend_name(backend_);

  // CRS-ONLY FAST SKIP, region dispatch.
  //
  // This is the region path that actually runs: gen_crs_region_universal covers
  // UNIVERSAL regions only, and a program with num_ops_universal = 0 never reaches
  // it. Guarding only there left every region board still being rebuilt to
  // rediscover a key already on disk (visible as "[crs-plan] exists", which
  // ensure_crs logs only AFTER the board is paid for).
  //
  // Must come after g_crs_backend_name is set: crs_plan_path() namespaces the key
  // by backend, so probing before it would look under the wrong directory and miss.
  if (g_crs_only && ::vfhe::crs_plan_dir() && !g_current_crs_id.empty()) {
    std::ifstream probe(::vfhe::crs_plan_path(g_current_crs_id),
                        std::ios::binary);
    if (probe.good()) {
      std::cout << "[crs-plan] SKIP(region) " << g_current_crs_id
                << " (key present; board not built)" << std::endl;
      return true;
    }
  }

  // Artifact routing for a REGION board. A region is dispatched under its REGION
  // id, not an op index (vm.go's dispatchRegionProof), so region_id is set here to
  // mark the numeric field as a region id — which is what makes the filename take
  // the rg prefix and keeps it out of the op-index namespace. The member count
  // travels too: a verifier needs it to map board position -> op via the sidecar.
  g_emit.topology_key = topology_key;
  g_emit.slot_id = std::string(slot->id);
  g_emit.p_int = slot->value;
  g_emit.mod_count = mod_count;
  g_emit.region_id = static_cast<std::int32_t>(g_current_op_index);
  g_emit.member_count = static_cast<std::int32_t>(members.size());
  g_emit.part.clear();

  std::vector<const std::uint8_t *> bufs;
  bufs.reserve(eff_bufs.size());
  for (const auto &b : eff_bufs) bufs.push_back(b.data());

  bool ok = false;
  if (slot->value == 576475045954584577ULL) {
    ok = prove_region_impl<Fp_b60_template_pp<LWE::B60FpParamsBase>,
                           Ring_common_big_pp<LWE::B60Cbig::q_log>, LWE::B60Cbig>(
        members, srcs, bufs, limb_index, mod_count, g_current_crs_id);
  } else {
    switch (slot->value) {
#define VFHE_PRV_RGN(SLOT_ID, VAL, PROVER_BASE, PROVER_PARAMS)                  \
  case VAL:                                                                     \
    ok = prove_region_impl<vfhe_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,       \
                           vfhe_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>,     \
                           LWE::PROVER_PARAMS>(members, srcs, bufs, limb_index, \
                                               mod_count, g_current_crs_id);    \
    break;
      VFHE_FOREACH_PROVER_BOUND_SLOT(VFHE_PRV_RGN)
#undef VFHE_PRV_RGN
    default:
      std::cerr << "[region-prove] slot " << slot->id << " not prover-bound\n";
      ++proof_fail_count_; job_count_fail();
      return false;
    }
  }
  if (ok) {
    ++proof_pass_count_; job_count_pass();
  } else {
    ++proof_fail_count_; job_count_fail();
  }
  return ok;
}

void LatticeZKSink::generate_crs_only(std::string_view topology_key,
                                      std::uint32_t mod_count,
                                      std::uint64_t aux_prime) {
  // Enter crs_only for the duration of the dispatch; always reset (the throw
  // from ensure_crs unwinds through here). buf=nullptr/bytes=0: crs_only skips
  // all trace reads.
  g_crs_only = true;
  struct Reset {
    ~Reset() { g_crs_only = false; }
  } reset;
  // Stamp the backend BEFORE the region branch. gen_crs_region_universal never sets
  // it, and crs_plan_backend() falls back to "seal" when it is empty -- so anything
  // downstream that addresses a key by crs_id (the fast-skip probe below, and the
  // key path itself) would look under <plan_dir>/seal/ while the keys live under
  // <plan_dir>/Lattigo/. That miss is silent: the probe simply fails and the board
  // gets rebuilt.
  g_crs_backend_name = backend_name(backend_);

  // REGION / UNIVERSAL keys take a self-contained path (never the on_trace_complete
  // dispatch). ensure_crs throws crs_genonly_done on success, which the prove tool
  // catches -- so let it propagate.
  {
    const std::string rtk(topology_key);
    if (rtk.rfind("REGION_", 0) == 0 || rtk.rfind("UNIVERSAL_", 0) == 0) {
      gen_crs_region_universal(rtk);
      return;
    }
  }
  // Recover the factor index from the topology_key "..._LIMB_<n>_...". For the
  // symbolic ops the per-limb circuit is identical, but for a relin/rotate
  // Q-factor the circuit's diagonal digit IS the factor index, so it must match
  // the marked limb. The P-factor mark is "RELIN_LIMB_<modCount>_P0_..": its
  // limb (== mod_count) exceeds the surviving count and the P circuit is
  // limb-independent, so map it back to 0 (on_trace_complete would otherwise
  // skip limb_index >= mod_count).
  std::uint32_t limb_index = 0;
  const std::string tk(topology_key);
  const std::size_t lp = tk.find("_LIMB_");
  if (lp != std::string::npos)
    limb_index = static_cast<std::uint32_t>(
        std::strtoul(tk.c_str() + lp + 6, nullptr, 10));
  if (mod_count != 0 && limb_index >= mod_count) limb_index = 0;
  // Bootstrap DFT steps (LINTRANS/PERMACC) carry their step + shape count in the
  // topology_key (STEP<step>_N<count>) because aux is 0 on the trace-free path.
  // Reconstruct aux = (step<<16 | count) so prove_lineartransform/prove_permaccum
  // can size the board and address the public-constants manifest (Part B).
  std::uint64_t aux = aux_prime;
  if (tk.rfind("LINTRANS", 0) == 0 || tk.rfind("PERMACC", 0) == 0) {
    const std::size_t sp = tk.find("STEP");
    const std::size_t np = tk.find("_N", sp == std::string::npos ? 0 : sp);
    if (sp != std::string::npos && np != std::string::npos) {
      const std::uint64_t step = std::strtoull(tk.c_str() + sp + 4, nullptr, 10);
      const std::uint64_t cnt = std::strtoull(tk.c_str() + np + 2, nullptr, 10);
      aux = (step << 16) | cnt;
    }
  }
  // The IMPL, not the public entry. on_trace_complete CONFINES crs_genonly_done to a
  // single entry -- right for an in-process streaming bake, which must go on to the
  // next shape -- but here the throw IS the return value: the --crs-only driver
  // counts one "ready" per throw, so swallowing it made every key report as FAILED
  // while sitting correctly on disk. An ALREADY-PRESENT key throws down the same
  // path, so this turned every resumed bake into a wall of false failures, which is
  // worse than noise: it is exactly the noise a real failure would hide in.
  on_trace_complete_impl(topology_key, limb_index, mod_count,
                         /*buf=*/nullptr, /*bytes=*/0, aux);
}

}  // namespace vfhe
