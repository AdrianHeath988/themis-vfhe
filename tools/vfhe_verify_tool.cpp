// verify — the independent vFHE verifier.
//
//   verify <proof_dir> [<sidecar.json>] [<crs_plan.json>] [<program.mlir>]
//          [<crs_key_dir>] ...
//
// Reads a directory of proof artifacts (ProofArtifact.h), verifies each one
// against the verification key its statement names, and then checks that the
// proofs COMPOSE: that every wire crossing a proof boundary carries the same value
// in both proofs that touch it, and that every hand-off the compiler declared was
// actually proved.
//
// WHY THIS IS A SEPARATE BINARY. Until now prove and verify ran back-to-back
// inside the prover process, so the party being constrained was also the party
// running the check — a dishonest server could simply not run it, and the result
// demonstrated correctness (no miscompilation, no prover bug) rather than
// integrity. Splitting them is what makes the check mean something: this process
// holds the verification keys, reads only bytes the server produced, and reaches
// its own verdict.
//
// WHAT ACCEPT MEANS. Five independent things, all required:
//
//   1. Every proof VERIFIES against the key its statement names.
//   2. The artifact set matches the compiler's PLAN — nothing undeclared, nothing
//      relabelled, nothing missing. Without this an artifact's op_index, limb and
//      crs_id are the prover's own claim, and a valid proof of one op could stand
//      in for another and satisfy a hand-off it has no business satisfying.
//   3. Every port map is CONFIRMED against the key's .meta (ConnectSpec::
//      layout_fnv, written at keygen). A port map taken from the artifact instead
//      lets the prover choose how its own statement is carved up, so composition
//      would be checked over a carving of the prover's choosing. Keys baked before
//      ConnectSpec have no ports_fnv and land here — re-bake them.
//   4. The interior COMPOSES: every net's ports agree, every declared edge was
//      observed.
//   5. Every unconstrained port is PINNED by --expect: the program's inputs, its
//      outputs, and its plaintext constants (see below).
//
// PLAINTEXT CONSTANTS ARE PART OF THE STATEMENT BUT NOT OF THE KEY. A mulcp/addcp
// plaintext is a public input that is not baked into the constraint coefficients
// and not part of the crs_id, so one CRS serves every value and no proof says
// which constant was used. For a plaintext-weight workload those operands ARE the
// model: a server that substitutes its own weights computes honestly with them and
// passes every per-proof, composition and endpoint check while returning whatever
// it chose. They are therefore reported as CONSTANT endpoints and must be pinned
// against what the program declares, exactly like the ciphertext edges.
//
// LinearTransform_gadget used to be the contrast — its DFT diagonals were baked
// into the constraints, so the key itself bound them. THEY ARE NOT ANY MORE: they
// became a public input when the family collapsed from 804 keys to one blueprint
// per baby-step count, and the binding moved to the `g:w[...]` Global nets plus the
// --expect record that pins them. The board is REQUIRED to publish them
// (const_unpublished, below), because a board that quietly stopped would look
// exactly like a board with nothing to pin.
//
// STILL NOT DONE — read before quoting any result.
//
//   * UNPLANNED OPS ARE UNVERIFIABLE HERE. Boards that still resolve through the
//     runtime FNV cache rather than a compile-time crs_id (the bootstrap
//     MPKS/CtS/EvalMod family) are written with an `unplanned_` crs_id, which
//     names no key on disk. They are counted and REJECT, never silently ignored.
//   * THE BOOTSTRAP'S OWN BOUNDARY DEPENDS ON THE PROBE. A bootstrap's sub-proofs
//     are numbered in a synthetic band, and the compiler's edges into and out of
//     the `ckks.bootstrapc` are rewritten onto the band's entry/exit sub-proofs
//     (PubConstGen.h) using the entry/exit the setup probe identified. Where the
//     probe could not identify them, the bootstrap's input and output stay dangling
//     endpoints that no --expect record can pin, because both are server-side
//     intermediates the client never sees.
//
// CROSS-PRIME BINDING *IS* CHECKED HERE. The shared bit decompositions that stop a
// rescale / key-switch / base-extension proof being vacuous live in different prime
// fields, so same-field net agreement cannot see them -- they get limb-free `s`
// nets instead, and ACCEPT requires every one of them to be restated by at least
// two proofs and to agree. The big-field range closers publish onto those same
// nets, which is what ties "X < P" to the X the per-factor proofs actually used.
//
// PORTS ARE COMPARED BY VALUE, NOT BY HASH. This process holds every statement it
// verifies a proof against — the lattice SNARK's verify() reads the whole primary
// input, and the construction is succinct in the proof, never in the statement.
// So comparing two ports is a memcmp over data already in hand, and there is
// nothing for an adversary to collide. (The earlier FNV-64 digests could not carry
// that weight: FNV is invertible step by step, so a second preimage is constructed
// rather than searched for, and the adversary controls both ends of a net.)
//
// A non-zero exit means: a proof failed, a net conflicted, a declared edge went
// unobserved, an endpoint was unpinned or mismatched, or a proof could not be
// checked at all. "Nothing to report" is not success — an empty directory exits
// non-zero, and so does a run with no --expect.

#include "vfhe/BackendKind.h"
#include "vfhe/ChainVerifier.h"
#include "vfhe/EndpointPinning.h"
#include "vfhe/ExpectFile.h"
#include "vfhe/ProofArtifact.h"
#include "vfhe/PublicConstants.h"
#include "vfhe/SidecarPlan.h"
#include "vfhe/VerifierPlan.h"

#include <dirent.h>
#include <functional>
#include <sys/stat.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <cctype>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#include <atomic>
#include <condition_variable>
#include <chrono>
#endif

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include "vfhe/CrsDiskCache.h"  // AFTER r1cs_lattice_snark.hpp — load_vk_mmap
#include "vfhe/CrsPlan.h"
#include "vfhe/PrimeCatalogGenerated.h"
#include "vfhe/ProverField.h"  // AFTER common.hpp — prover_Fp / prover_Ring

namespace {

// ---------------------------------------------------------------------------
// Tallies
// ---------------------------------------------------------------------------
struct Tally {
  std::size_t seen = 0;
  std::size_t passed = 0;
  std::size_t failed = 0;
  std::size_t no_key = 0;         // key file missing / unreadable
  std::size_t unplanned = 0;      // artifact carries no compile-time crs_id
  std::size_t unbound_slot = 0;   // prime not in VFHE_FOREACH_PROVER_BOUND_SLOT
  std::size_t ports_unauth = 0;   // port map not confirmed against the key's .meta
  std::size_t ports_missing = 0;  // artifact carries no port map at all
  std::size_t undeclared = 0;     // artifact for an (op, limb) the compiler never planned
  std::size_t relabelled = 0;     // artifact whose topology_key is not the planned one
  std::size_t missing = 0;        // planned (op, limb) with no artifact at all
  std::size_t ports_partial = 0;  // port map does not tile the whole statement
  // A board whose key does NOT bind its public constants, and which failed to
  // publish them for --expect to pin. See require_published_constants below: this
  // is the one class of hole the totality check cannot see, because the wires are
  // claimed -- just not as something anybody pins.
  std::size_t const_unpublished = 0;
  // An Advice port whose stated pin names another port that is ITSELF Advice --
  // i.e. an unchecked wire vouched for by an unchecked wire. See
  // advice_justifications_ok.
  std::size_t advice_circular = 0;
  // A key used along a sharing axis its .meta does not declare -- i.e. one CRS
  // serving contexts nobody said it served. See axis_spread below.
  std::size_t axis_undeclared = 0;
  // Keys with no `shared_axes` line at all. Reported, not failed: the declaration
  // is per-board design knowledge, and inventing it would write a false claim into
  // the key's identity. This counter is what says how far that work has to go.
  std::size_t axis_unlabelled = 0;
  // Artifacts the reader could not parse. Deliberately NOT folded into `failed`:
  // that counter means "the verifier checked this proof and rejected it", and a
  // parse refusal is a different claim about a different party.
  std::size_t unreadable = 0;
  // Adds whose two operands reached them through DIFFERENT rescale histories, so
  // their true scales differ and the sum means something other than the sum.
  std::size_t scale_incommensurate = 0;
  // Adds one or both of whose operands have a drift the verifier could not resolve.
  // Kept SEPARATE from scale_incommensurate: "I could not decide" is a different
  // claim from "these disagree", and folding them would reject honest proofs.
  std::size_t scale_unresolved = 0;
  // A key whose vk sits inside the prover's .crs (pre-split layout): the prover held
  // the verifier's secret key, so nothing it proved under that key means anything.
  std::size_t combined_key = 0;
  // A statement element that is not the canonical residue (lo < p, hi == 0).
  std::size_t noncanonical = 0;
  // The sidecar disagrees with itself about which board a proof must be (two slots
  // for one limb, an undeterminable dropped prime, ...). See VerifierPlan.h.
  std::size_t plan_inconsistent = 0;
  // A split key-switch combine whose output automorphism could not be established,
  // or whose public-constants entry disagrees with the recomputed one.
  std::size_t perm_bad = 0;
};

Tally g_tally;
::vfhe::ChainVerifier g_chain;
static std::atomic<std::uint64_t> g_t_vkload_ns{0}, g_t_snarkonly_ns{0};
static inline std::uint64_t vt_now() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count());
}

// THE VERDICT LOCK.
//
// Per-proof verification is parallel (see the artifact loop in main), but every
// structure that decides or records the verdict is shared and stays serial behind
// this one mutex: g_tally, the failure list, used_keys, g_key_axes, g_axis_spread,
// the observed-flags on `planned`, check_derived_constants' counters, the chain's
// port observations, and stderr itself.
//
// One lock rather than several, deliberately. The protected regions are bookkeeping
// -- counter bumps, a push_back, an O(statement) memcpy into the chain -- against a
// verify that is query_num x |statement| x 3 field multiply-accumulates, so lock
// contention is not the thing to optimise here; being unable to reason about which
// structure a given field belongs to IS. A verifier that races on its own tally can
// report a different verdict on a rerun of identical inputs, which is worse than
// slow.
//
// Held ONLY through std::lock_guard scopes, never `#pragma omp critical`: several
// of these sites end in `continue`, and branching out of a critical construct is
// ill-formed OpenMP. Ending the guard's scope first keeps every existing early-out
// exactly as it was.
std::mutex g_verdict_mu;

// WHICH AXES EACH KEY WAS ACTUALLY USED ALONG.
//
// The declaration in a .meta says how a key is MEANT to be shared; this is how it
// was shared in the run being verified. A key used along an axis it never declared
// is one CRS silently serving two contexts -- §4b bug 3, where rotate and relin
// hashed to the same resident key and every relin base factor proved against the
// rotate's CRS, with `verify=FAIL` and no explanation, is exactly that shape.
//
// Only the axes an artifact carries are observable here (level, segment, part);
// "galois" and "constant" are declarable but not yet checkable, and are skipped
// rather than assumed satisfied.
struct AxisSpread {
  std::set<std::uint32_t> levels;
  std::set<std::int32_t> segments;
  std::set<std::string> parts;
};
std::map<std::string, AxisSpread> g_axis_spread;
// crs_id -> the axes its .meta declares (empty = undeclared).
std::map<std::string, std::vector<std::string>> g_key_axes;

// ---------------------------------------------------------------------------
// The planned proof set
// ---------------------------------------------------------------------------
// Everything about an artifact except its bytes is the PROVER's claim: which op it
// belongs to, which limb, which key it was proved against, which field. The proof
// is pinned to the key its own crs_id names, so a proof cannot be fabricated -- but
// it can be RELABELLED, and a valid proof under some other key the store holds (a
// different rescale width, rotation offset, blueprint bucket or prime) would
// otherwise satisfy a hand-off it has no business satisfying.
//
// So the artifact set is checked against the plan in both directions, keyed by
// (is_region, op|region, artifact limb, part), and each planned board names the
// crs_id, field and mod_count the proof must carry -- all derived from the
// SIDECAR, never from the artifact (vfhe/VerifierPlan.h has the rules, including
// which families record a limb other than their dispatch limb):
//
//   * every artifact must correspond to a planned board and carry exactly its
//     crs_id, p_int and mod_count (otherwise: undeclared, or relabelled);
//   * every planned board must have an artifact (otherwise: missing). The
//     key-switch P-factor and the rescale drop board are boards of their own, so
//     leaving either out is MISSING.
//
// The previous plan was keyed by (op, part) only and accepted any artifact whose
// topology kind prefix was planned for the op, with the key taken from the
// artifact's own crs_id. That is the gap this closes.
::vfhe::verifier::VerifierPlan g_plan;

// ---------------------------------------------------------------------------
// Key resolution
// ---------------------------------------------------------------------------
// A CRS key lives at <keydir>/<backend>/<crs_id>.crs (backend-namespaced because
// psi — and therefore the baked twiddle constants — differ per backend for the
// same prime). Older/flat layouts put it directly under <keydir>, so both are
// tried. Multiple key dirs may be supplied; first hit wins.
std::vector<std::string> g_key_dirs;

bool file_exists(const std::string &p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
bool dir_exists(const std::string &p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// Returns the key's .crs path, which also names its .crs.meta. The verifier reads
// only <id>.vk (and the .meta); the .crs itself need not be present on the
// verifying host, so either file locates the key.
std::string resolve_key_path(const ::vfhe::ProofMeta &m) {
  auto present = [](const std::string &p) {
    return file_exists(::vfhe::crs_vk_path(p)) || file_exists(p);
  };
  for (const std::string &d : g_key_dirs) {
    if (!m.backend.empty()) {
      const std::string p = d + "/" + m.backend + "/" + m.crs_id + ".crs";
      if (present(p)) return p;
    }
    const std::string p = d + "/" + m.crs_id + ".crs";
    if (present(p)) return p;
  }
  return std::string();
}

// The authoritative port-map fingerprint, from the key's .meta as written at
// keygen. 0 = absent (key predates ConnectSpec), which is reported, not accepted.
// The statement size recorded in the key's .meta, or 0 if absent (a key baked
// before it was recorded).
std::uint64_t key_stmt_size(const std::string &key_path) {
  std::ifstream in(key_path + ".meta");
  if (!in) return 0;
  std::string k;
  while (in >> k) {
    if (k == "stmt_size") {
      std::uint64_t v = 0;
      if (in >> v) return v;
      return 0;
    }
    std::string rest;
    std::getline(in, rest);
  }
  return 0;
}

// The key's own port map, parsed from its .meta and re-derived (connect_finalize
// recomputes coverage and layout_fnv, and enforces "Advice must justify itself").
// An old key with no port lines, or a .meta whose recorded fnv / count / totality
// disagrees with its own port lines, yields an invalid spec -- which the caller
// must treat as "this key cannot be chained", not as an empty-but-fine map.
::vfhe::ConnectSpec key_port_map(const std::string &key_path) {
  std::ifstream in(key_path + ".meta");
  if (!in) return ::vfhe::ConnectSpec{};
  return ::vfhe::connect_deserialize(in);
}

// ADVICE JUSTIFICATION HYGIENE.
//
// Advice is the one class ChainVerifier does not check: the wire is claimed to be
// pinned by constraints, so no net carries it and no agreement is required. What
// makes that safe is the `pinned_by` note, which connect_finalize forces every
// Advice port to carry -- but a note is prose, reviewed by a person, and prose
// does not fail a build.
//
// One part of it IS mechanical, and it is the part that matters most: many of
// these notes pin a wire by NAMING another port ("mubind.1 shared bits pin the
// digit across factors", "mdbind.0 binds it; shared with the Q factors"). If a
// named port is itself Advice, the justification is circular -- two unchecked
// wires vouching for each other -- and the chain of custody terminates nowhere.
// A dangling name is just as bad: it points at a port the board does not have.
//
// Prose tokens do not collide with port names, so this only fires on real
// references: a token counts as one iff some port is named exactly that, or is
// named `<token>.<something>` (the notes reference families like "mubind.1",
// whose actual ports are "mubind.1.bits.<j>").
bool advice_justifications_ok(const ::vfhe::ConnectSpec &s,
                              const std::string &crs_id) {
  bool ok = true;
  for (const auto &p : s.ports) {
    if (p.cls != ::vfhe::PortClass::Advice) continue;
    std::istringstream rs(p.pinned_by);
    std::string tok;
    while (rs >> tok) {
      // Trim trailing punctuation so "mdbind.0" is found in "mdbind.0 binds it;".
      while (!tok.empty() && (tok.back() == ';' || tok.back() == ',' ||
                              tok.back() == '.' || tok.back() == ')'))
        tok.pop_back();
      if (tok.empty()) continue;
      // A note NAMING ITS OWN PORT is describing it ("prod == sum_i partial_i",
      // "adv == iNTT(...)" on adv.<c>), not pinning it by another wire: a
      // self-mention is no justification and no circle either -- it reads like
      // any other prose, so it is skipped rather than resolved. Only the port
      // itself or a family prefix of its own name is skipped; a note on adv.0
      // that names adv.1 is still resolved (and flagged if adv.1 is advice).
      if (p.name == tok ||
          (p.name.size() > tok.size() && p.name.compare(0, tok.size(), tok) == 0 &&
           p.name[tok.size()] == '.'))
        continue;
      // A referenced FAMILY is a legitimate pin as long as it contains something
      // checked -- not only if every member is. A digit binding publishes both
      // `<fam>.bits.<j>` (Shared, the cross-prime tie that does the pinning) and
      // `<fam>.wrap` (Advice, justified separately on the same board), so
      // demanding that every member be non-Advice would flag every binding in the
      // tree. What is actually circular is a reference that resolves ONLY to
      // unchecked wires: then nothing downstream of the name is ever compared.
      bool referenced = false, any_checked = false;
      for (const auto &q : s.ports) {
        const bool exact = q.name == tok;
        const bool family = q.name.size() > tok.size() &&
                            q.name.compare(0, tok.size(), tok) == 0 &&
                            q.name[tok.size()] == '.';
        if (!exact && !family) continue;
        referenced = true;
        if (q.cls != ::vfhe::PortClass::Advice) any_checked = true;
      }
      if (referenced && !any_checked) {
        std::cerr << "  [ADVICE] " << crs_id << " port '" << p.name
                  << "' is pinned by '" << tok
                  << "', which is itself advice — circular justification\n";
        ok = false;
      }
    }
  }
  return ok;
}

std::uint64_t key_layout_fnv(const std::string &key_path) {
  std::ifstream in(key_path + ".meta");
  if (!in) return 0;
  std::string k;
  while (in >> k) {
    if (k == "ports_fnv") {
      std::uint64_t v = 0;
      if (in >> v) return v;
      return 0;
    }
    std::string rest;
    std::getline(in, rest);
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Field element reconstruction
// ---------------------------------------------------------------------------
// The artifact stores each statement element as {lo64, hi64} of its canonical
// residue — the exact bytes observe_ports digested on the prover side. Assign
// `.value` directly rather than going through Field's constructor: the ctor
// applies a modular reduction and a sign fix-up, which is right for a raw integer
// but wrong for a value that is ALREADY canonical, and any divergence here would
// silently change both the verification and the port digests.
template <class T>
inline T from_lohi(std::uint64_t lo, std::uint64_t hi) {
  if constexpr (sizeof(T) <= sizeof(std::uint64_t)) {
    (void)hi;  // a 64-bit field never sets the high word
    return static_cast<T>(lo);
  } else {
    T v = static_cast<T>(hi);
    v <<= 64;
    return static_cast<T>(v | static_cast<T>(lo));
  }
}

// LWE public params, once per field (mirrors ProverContext::ensure_params). Needed
// before any key object of that field is built: a VK's default constructor samples
// a secret key from these generators.
//
// std::call_once, not `if (!prg)`: this is a template, so there is one of these
// per bound field, and the artifact loop reaches it from many threads at once.
// The plain null check is a read-modify-write on a shared pointer -- two threads
// can both see null, both construct, and both call public_params_init, which
// installs process-wide generator state. A pointer-check guard is not a magic
// static and gets none of C++11's once-only guarantee.
template <typename ppT, typename cpT, typename Params>
void ensure_field_params() {
  static std::unique_ptr<LWERandomness::PseudoRandomGenerator> prg;
  static std::unique_ptr<LWERandomness::DiscreteGaussian> dg;
  static std::once_flag params_once;
  std::call_once(params_once, [] {
    prg = std::make_unique<LWERandomness::PseudoRandomGenerator>();
    dg = std::make_unique<LWERandomness::DiscreteGaussian>(Params::width,
                                                           LWE::expand, *prg);
    libsnark::public_params_init<ppT, cpT>(prg.get(), dg.get());
  });
}

// ---------------------------------------------------------------------------
// Per-slot verification
// ---------------------------------------------------------------------------
// Instantiated once per row of VFHE_FOREACH_PROVER_BOUND_SLOT. Everything that
// depends on the prime's field lives here; the caller routes on p_int alone.
template <typename ppT, typename cpT, typename Params>
bool verify_one(const ::vfhe::ProofMeta &m,
                const std::vector<std::uint64_t> &lohi,
                const std::vector<std::uint8_t> &proof_bytes,
                const std::string &key_path, bool release_after) {
  using FieldT = libff::Fr<ppT>;
  using VK = libsnark::r1cs_lattice_snark_verification_key<ppT, cpT, Params>;
  using CRS = libsnark::r1cs_lattice_snark_crs<ppT, cpT, Params>;
  using Proof = libsnark::r1cs_lattice_snark_proof<ppT, cpT, Params>;

  ensure_field_params<ppT, cpT, Params>();

  // Resident vk cache, keyed by crs_id. One entry per distinct key, per field —
  // a blueprint or region key is reused across many proofs and would otherwise be
  // re-read (and re-parsed) for each. Only the key's <id>.vk is read; a key made
  // before the .crs/.vk split has its vk at the tail of the .crs instead, and is
  // read from there with a warning, since that prover held the vk too.
  // Keyed by (crs_id, inner), not crs_id alone: `inner` is the prefix-row stride
  // the vk is PARSED with (there is no count in the file to recover it from), so a
  // cache hit under a different statement size would hand back a vk parsed at the
  // wrong stride -- which decrypts to garbage rather than failing cleanly.
  // The cache is SHARED across verifying threads, never per-thread. It is the
  // verifier's memory footprint almost entirely -- 162 GB resident on a 123-proof
  // run, because a vk carries A/B/C prefix rows of query_num x (statement+1) field
  // elements -- so a per-thread copy would multiply that by the thread count and
  // exhaust the host before it finished.
  //
  // Two levels of lock so that sharing does not re-serialise the run:
  //   vk_cache_mu  held only long enough to hand back the SLOT for a key. O(log n)
  //                on a map, never over I/O.
  //   slot->mu     held only while that one key is loaded, so two proofs wanting
  //                DIFFERENT keys load concurrently while two wanting the SAME key
  //                load it once. A GB-sized double load is worth a lock to avoid.
  //
  // The loaded vk is then taken by shared_ptr and the slot lock RELEASED before
  // verifying: holding it across the verify would serialise every proof that
  // shares a key, which for the rotate-heavy circuits is most of them. Entries are
  // never erased, so the reference stays valid for the run.
  struct VkSlot {
    std::mutex mu;
    std::shared_ptr<VK> vk;
    bool failed = false;
  };
  static std::map<std::pair<std::string, std::size_t>, std::shared_ptr<VkSlot>>
      vk_cache;
  static std::mutex vk_cache_mu;

  const std::size_t inner = static_cast<std::size_t>(m.statement_size) + 1u;
  std::shared_ptr<VkSlot> slot;
  {
    std::lock_guard<std::mutex> lk(vk_cache_mu);
    auto &s = vk_cache[{m.crs_id, inner}];
    if (!s) s = std::make_shared<VkSlot>();
    slot = s;
  }
  std::shared_ptr<VK> vkp;
  {
    std::lock_guard<std::mutex> lk(slot->mu);
    if (!slot->vk && !slot->failed) {
      auto loaded = std::make_shared<VK>();
      const std::string vk_path = ::vfhe::crs_vk_path(key_path);
      bool ok = false;
      if (file_exists(vk_path)) {
        const std::uint64_t vtl = vt_now();
        ok = ::vfhe::load_vk_mmap<CRS, VK>(vk_path, *loaded, inner, false);
        g_t_vkload_ns += vt_now() - vtl;
      } else if (file_exists(key_path)) {
        // A PRE-SPLIT KEY IS A REJECT, not a warning. Its vk sits at the tail of the
        // prover's .crs, i.e. the prover held the verifier's secret key and can
        // produce a verifying "proof" of anything under it. Verifying against it
        // would check nothing. Split the store (verify --split-keys) AND re-issue
        // the keys: splitting after the fact does not un-leak the vk.
        std::lock_guard<std::mutex> lk(g_verdict_mu);
        std::cerr << "  [verify] REJECT " << key_path
                  << " is a pre-split key: its vk sits inside the prover's .crs, so"
                     " the prover held the verifier's secret key. Not verified.\n";
        ++g_tally.combined_key;
      }
      if (ok)
        slot->vk = std::move(loaded);
      else
        slot->failed = true;  // sticky: do not re-attempt a key that will not load
    }
    vkp = slot->vk;
  }
  if (!vkp) {
    std::lock_guard<std::mutex> lk(g_verdict_mu);
    std::cerr << "  [verify] could not load vk from " << key_path << "\n";
    return false;
  }
  const VK &vk = *vkp;

  if (lohi.size() != m.statement_size * 2) {
    std::cerr << "  [verify] statement length mismatch\n";
    return false;
  }
  libsnark::r1cs_primary_input<FieldT> stmt(
      static_cast<std::size_t>(m.statement_size));
  for (std::size_t i = 0; i < stmt.size(); ++i)
    stmt[i].value = from_lohi<decltype(stmt[i].value)>(lohi[2 * i],
                                                       lohi[2 * i + 1]);

  if (proof_bytes.size() != sizeof(Proof)) {
    std::cerr << "  [verify] proof size " << proof_bytes.size() << " != "
              << sizeof(Proof) << " for this field\n";
    return false;
  }
  Proof proof;
  std::memcpy(&proof, proof_bytes.data(), sizeof(Proof));

  const std::uint64_t vts = vt_now();
  const bool verdict =
      libsnark::r1cs_lattice_snark_verify<ppT, cpT, Params>(vk, stmt, proof);
  g_t_snarkonly_ns += vt_now() - vts;

  // LAST PROOF UNDER THIS KEY -- let the vk go.
  //
  // The artifact loop is grouped by crs_id precisely so this is possible. Without
  // it the cache only ever grows: every distinct key stays resident for the whole
  // run, which is why verifying 123 proofs held 162 GB and spent a third of its
  // time in the kernel faulting vk pages in. Dropping the map's reference here
  // caps residency at roughly (threads x one vk) instead of (every key the program
  // touches).
  //
  // `vkp` still owns it until this frame returns, so the erase cannot pull the vk
  // out from under a verify in progress. A group whose last member is skipped
  // before it reaches this function simply keeps its key -- no correctness effect,
  // and normally there are no such members.
  if (release_after) {
    std::lock_guard<std::mutex> lk(vk_cache_mu);
    vk_cache.erase({m.crs_id, inner});
  }
  return verdict;
}

// ---------------------------------------------------------------------------
// Derived constants: recomputed, not pinned
// ---------------------------------------------------------------------------
// Some Constant ports are pure functions of the prime chain and the op's position
// in it, so the verifier can DERIVE them instead of being told. That is strictly
// stronger than pinning: there is no manifest to be wrong, and no chance the value
// was obtained from the server (the trap --dump-endpoints warns about).
//
// Three of them matter, and they are unpinned for two DIFFERENT reasons, which is
// worth keeping straight:
//
//   bind*.qlast  the rescale's dropped prime. Public BY DESIGN, so that one
//                blueprint key serves every level (paper 3.2,
//                protoboard_generator_SEAL.h gen_board_rescale). That optimisation
//                carries a stated obligation to re-establish the binding outside
//                the proof, and this is where it is discharged.
//   invq         the rescale's scaling multiplier, public simply because it is
//                derived data nobody committed.
//   invp         the key-switch's divide-by-P multiplier, likewise.
//
// The digit binding pins `delta` across primes, but nothing pins these scalars --
// and `res = (op - NTT(delta)) * invq` with a free invq scales the whole
// ciphertext, hence the plaintext, by an arbitrary field element; `ks =
// (prod - NTT(divround)) * invp` does the same to a key-switched one. A
// substituted q_last additionally inflates the sanctioned +/-1-prime slack, whose
// bound is stated as noise + d*wrap_modulus (RnsDigitBinding_gadget.h), so a large
// one makes the approximate-soundness bound vacuous while every proof still
// verifies.
//
// Cost is one modular inverse per rescale / key-switch proof -- against a per-proof
// SNARK verify measured in milliseconds, it does not register.

// The helpers these rules need (modular inverse, the special/dropped-prime maps,
// region-internal results, consumed limbs, the derived-constant recompute and the
// endpoint verdict itself) live in vfhe/EndpointPinning.h, shared with the keyless
// composition check (tools/chain_stmt_check.cpp) so the two cannot disagree.
using ::vfhe::verifier::build_region_internal;
using ::vfhe::verifier::build_special_primes;
using ::vfhe::verifier::mod_inv_u64;

std::map<std::uint32_t, std::uint64_t> g_dropped_prime;

// ---------------------------------------------------------------------------
// SCALE COMMENSURABILITY
// ---------------------------------------------------------------------------
// WHAT THE BOARDS DO NOT SAY. A board proves out[i] = lhs[i] + rhs[i] mod q_i over
// the RNS limbs. Limbs do not determine the PLAINTEXT: scale does, and scale is not
// in the statement. Two ciphertexts with identical limbs and different scales decode
// to different values, and the proof is bit-identical either way. So a server may add
// operands that are not commensurate -- or simply relabel a scale -- and every proof
// still verifies. Our own runtime did precisely that (vm.go addcc used to assign
// a.Scale = b.Scale) and emitted 346 valid proofs of an answer 21x wrong.
//
// WHY IT IS CHECKABLE ANYWAY. Scale is a pure function of PUBLIC data: the prime
// chain and the operation's position in the program. The compiler models a rescale as
// dropping a fixed 2^rescaling_factor, but the ring actually divides by a chain prime
// p_i in 2^30.04..2^31.43, so each rescale multiplies a value's true scale by
// (2^R / p_i) relative to its label. Call that product the value's DRIFT.
//
// Two values are commensurate exactly when their drifts agree, and drift is decided
// entirely by WHICH primes each rescale on the path divided by. So the test needs no
// floating point, no starting scale, and no rescaling_factor: carry the multiset of
// dropped primes along the dataflow and compare multisets at every add. Equal
// multisets, equal drift. Different, and the add is between values the client never
// asked to be added.
//
// This is the same discipline as check_derived_constants -- a quantity the verifier
// RECOMPUTES from the chain rather than accepting from the prover -- which is why it
// lives next to g_dropped_prime and reuses it as its authority.
//
// SCOPE -- ADVISORY, NOT PART OF THE VERDICT. This never fed all_ok, but it used to
// print "REJECT", which made the report claim a check the verdict does not make. It
// is a diagnostic: it cannot prove an alignment that is legitimately required (that
// needs a board of its own), and the scale the client decodes with is pinned
// separately, client-side, against the setup probe (clientPinIO's metadata check).
// So its findings are reported as ADVISORY and nothing else. (TODO.txt: "fix
// verifier scale checks (just remove it)" -- kept as a labelled diagnostic instead of
// deleted, because the 21x addcc bug it describes is exactly what it would flag.)
// Drift is a MULTISET of dropped primes, held as prime -> multiplicity.
//
// It used to be a sorted vector with one entry per drop, which is the same
// mathematical object but the wrong representation for this graph. A mul unions
// its operands' multisets, so squaring DOUBLES the element count, and a bootstrap's
// EvalMod is ~24 levels of that: ToyBoot reached drift vectors of 3.5e8 entries and
// the verifier held 290 GB just to store them. (The single-pass version hid this by
// leaving most producers unresolved, so the vectors never grew.) Counting instead
// makes the union an addition and the size O(distinct primes) -- at most the chain
// length -- while comparison stays exact, because two multisets are equal exactly
// when their per-prime counts are.
using Drift = std::map<std::uint64_t, std::uint64_t>;
inline std::uint64_t drift_total(const Drift &d) {
  std::uint64_t n = 0;
  for (const auto &kv : d) n += kv.second;
  return n;
}
std::map<std::uint32_t, Drift> g_drift;
std::set<std::uint32_t> g_drift_known;  // ops whose drift the fixpoint settled

void check_scale_commensurability(const ::vfhe::SidecarPlan &p) {
  // consumer -> operand slot -> producer
  std::map<std::uint32_t, std::map<std::uint32_t, std::uint32_t>> prod;
  for (const auto &e : p.chain_edges)
    prod[e.consumer_op_index][e.consumer_operand] = e.producer_op_index;

  std::map<std::uint32_t, std::string> kind;
  for (const auto &e : p.entries)
    if (!kind.count(e.op_index)) kind[e.op_index] = e.op_kind;

  // op_index is NOT dataflow order once the sidecar has been EXPANDED: the bootstrap
  // family's sub-ops are numbered in the order the manifest first names each trace
  // buffer, which is grouped by op KIND, not by the dataflow. ToyBoot has 84 edges
  // whose producer_op_index exceeds its consumer's. A single forward sweep left every
  // one of those producers unresolved, and the check below then read the absent entry
  // back as an EMPTY drift -- indistinguishable from "no rescale on this path" -- so
  // each such add was reported incommensurate with the tell-tale "0 vs N". Resolve to
  // a FIXPOINT instead, and carry known-ness explicitly so an operand that genuinely
  // cannot be resolved is reported as unresolved (this comment's original intent)
  // rather than silently assumed to be scale-1.
  for (bool changed = true; changed;) {
    changed = false;
    for (const auto &kv : kind) {
      const std::uint32_t op = kv.first;
      if (g_drift_known.count(op)) continue;
      const std::string &k = kv.second;
      const auto pit = prod.find(op);
      // add/sub take the FIRST operand (the rest are checked against it below); mul
      // multiplies scales, so its drift composes as the union over all operands.
      std::vector<std::uint32_t> need;
      if (pit != prod.end()) {
        if (k == "add" || k == "sub") need.push_back(pit->second.begin()->second);
        else for (const auto &e : pit->second) need.push_back(e.second);
      }
      bool ready = true;
      for (std::uint32_t q : need)
        if (!g_drift_known.count(q)) { ready = false; break; }
      if (!ready) continue;
      Drift d;
      for (std::uint32_t q : need)
        for (const auto &kv : g_drift[q]) d[kv.first] += kv.second;
      const auto rit = g_dropped_prime.find(op);
      if (rit != g_dropped_prime.end()) ++d[rit->second];
      g_drift[op] = std::move(d);
      g_drift_known.insert(op);
      changed = true;
    }
  }

  std::size_t checked = 0;
  for (const auto &kv : kind) {
    if (kv.second != "add" && kv.second != "sub") continue;
    const auto pit = prod.find(kv.first);
    if (pit == prod.end() || pit->second.size() < 2) continue;  // ct+plain: no peer
    const auto first = pit->second.begin();
    for (auto it = std::next(first); it != pit->second.end(); ++it) {
      // An unresolved operand is not evidence of disagreement. Reading g_drift with
      // operator[] here is what silently manufactured an empty reference.
      if (!g_drift_known.count(first->second) || !g_drift_known.count(it->second)) {
        ++g_tally.scale_unresolved;
        continue;
      }
      ++checked;
      const auto &ref = g_drift[first->second];
      const auto &other = g_drift[it->second];
      if (ref == other) continue;
      ++g_tally.scale_incommensurate;
      if (g_tally.scale_incommensurate <= 8)
        std::cerr << "  [scale advisory] op " << kv.first << " (" << kv.second
                  << "): operands op" << first->second << " and op" << it->second
                  << " reached it through different rescale histories ("
                  << drift_total(ref) << " vs " << drift_total(other)
                  << " dropped prime(s)) -- their true scales may differ (not part"
                     " of the verdict)\n";
    }
  }
  std::cout << "  scale (advisory, not in the verdict): " << checked
            << " ct+ct add(s) checked, " << g_tally.scale_incommensurate
            << " incommensurate";
  if (g_tally.scale_unresolved)
    std::cout << ", " << g_tally.scale_unresolved << " unresolved";
  std::cout << "\n";
}
std::map<std::uint32_t, std::uint64_t> g_special_prime;
std::set<std::uint32_t> g_region_internal;
// Producer op -> the limbs some declared consumer plans a proof for. A consumed
// value's limb outside that set is DISCARDED (a modswitch keeps only the low limbs):
// no proof reads it, so it carries nothing forward and needs no pin. Built from the
// sidecar, the compiler's output, so a prover cannot widen it.
std::map<std::uint32_t, std::set<std::uint32_t>> g_consumed_limbs;
std::size_t g_const_checked = 0, g_const_mismatch = 0, g_const_underived = 0;

// Check every derived Constant port of one artifact against the value the chain
// says it must have. A mismatch fails the artifact: the proof is internally
// consistent, but it is a proof of the wrong operation.
::vfhe::verifier::DerivedConstants g_derived;
bool check_derived_constants(const ::vfhe::ProofMeta &m,
                             const std::vector<std::uint64_t> &lohi) {
  const bool ok = ::vfhe::verifier::check_derived_constants(
      m, lohi, g_derived, std::cerr, std::getenv("HECATE_VFHE_CONST_NEGTEST") != nullptr);
  g_const_checked = g_derived.checked;
  g_const_mismatch = g_derived.mismatch;
  g_const_underived = g_derived.underived;
  return ok;
}

// ---------------------------------------------------------------------------
// The split key-switch's output automorphism: recomputed, not carried
// ---------------------------------------------------------------------------
// The combine board proves the UNPERMUTED key-switch (res = cin + ks) so that one
// CRS serves every rotation instead of one per Galois element. The rotation's
// automorphism gamma is applied to the `out` port's VALUES instead -- by the
// prover in LatticeZKSink::observe_ports, and here, independently.
//
// Two things decide whether that is sound, and both are about where gamma comes
// from:
//
//   * NOT the artifact. ProofMeta::topology_key travels with the proof and is not
//     authenticated (only the port map is, via layout_fnv). Since the combine
//     board's crs_id no longer carries the Galois element, a prover could claim any
//     rotation without changing which key its proof verifies against. So the
//     element is taken from the SIDECAR -- the plan, which the compiler and the
//     setup probe produced -- keyed by (op_index, limb).
//     The element comes from the planned board the artifact MATCHED (its sidecar
//     topology key), not from a (op, limb) lookup: one bootstrap buffer plans
//     several boards at one (op, limb) -- digits, combines, range closers -- and a
//     map keyed on (op, limb) kept whichever row was read last.
//   * NOT the prover's index map either, and not the public-constants store
//     alone. The map is RECOMPUTED here from (N, Galois element) exactly as
//     Lattigo's ring.AutomorphismNTTIndex does (VerifierPlan.h). When a store is
//     given (--pubconst, else $HECATE_CRS_PUBCONST) its MpRotIdx entry must be
//     present and agree; a disagreement or a missing entry is a REJECT.
//
// WHY THIS MUST FAIL CLOSED. The old code placed the out ports UNPERMUTED whenever
// the store entry was missing, unreadable, or of the wrong length. That is not
// "reject an honest run": a prover that proves the combine for the IDENTITY
// rotation and hands the consumer that unrotated value agrees on every net, so a
// skipped permutation means the rotation is simply not enforced. Every such case
// is now a REJECT (perm_bad).
std::string g_pubconst_dir;  // --pubconst, else $HECATE_CRS_PUBCONST

enum class PermStatus { NotPermuting, Ok, Bad };
struct PermResult {
  PermStatus st = PermStatus::NotPermuting;
  const std::vector<std::uint64_t> *idx = nullptr;
  std::string why;
};

// The automorphism a planned board applies to an N-element out port.
// Which boards and which ports: vfhe::verifier::port_is_rotated -- the split
// combine's `out` and the BSGS baby rotation's lazy-QP `qp` (BABYC), both proved
// unpermuted with the rotation riding on the port.
PermResult combine_perm(const std::string &planned_topo, const std::string &port,
                        std::uint64_t N, const std::string &backend) {
  PermResult r;
  std::uint64_t gal = 0;
  if (!::vfhe::verifier::port_is_rotated(planned_topo, port, gal)) return r;
  const ::vfhe::MpShapeTokens tok = ::vfhe::mp_tokens_from_topology_key(planned_topo);
  r.st = PermStatus::Bad;
  if (!tok.complete()) {
    r.why = "planned topology " + planned_topo + " lacks L/P/k shape tokens";
    return r;
  }
  // Reached from the PARALLEL half of the observation pass, so the memo locks.
  // std::map never invalidates references on insert, so the pointer handed back
  // stays valid after the guard is released.
  static std::mutex cache_mu;
  static std::map<std::string, std::pair<std::vector<std::uint64_t>, std::string>>
      cache;
  const std::string pkey = ::vfhe::pubconst_shape_key("mpksidx", tok.L, tok.nP,
                                                      tok.k, tok.variant());
  const std::string ck = backend + "/" + pkey + "/N" + std::to_string(N);
  std::lock_guard<std::mutex> lk(cache_mu);
  auto c = cache.find(ck);
  if (c == cache.end()) {
    std::vector<std::uint64_t> idx =
        ::vfhe::verifier::lattigo_automorphism_ntt_index(N, tok.gal);
    std::string why;
    if (idx.empty() || !::vfhe::verifier::is_permutation_of_n(idx)) {
      why = "cannot derive the automorphism for N=" + std::to_string(N) +
            " galEl=" + std::to_string(tok.gal);
      idx.clear();
    } else if (!g_pubconst_dir.empty()) {
      ::vfhe::PubConstEntry e;
      if (!::vfhe::pubconst_read(g_pubconst_dir, backend, pkey, e)) {
        why = "public-constants store " + g_pubconst_dir + " has no entry " + pkey;
        idx.clear();
      } else if (e.kind != ::vfhe::PubConstKind::MpRotIdx || e.N != N ||
                 e.data.size() != N) {
        why = "public-constants entry " + pkey + " has the wrong kind or length";
        idx.clear();
      } else {
        for (std::size_t i = 0; i < N; ++i)
          if (e.data[i] % N != idx[i]) {
            why = "public-constants entry " + pkey +
                  " disagrees with the automorphism recomputed from (N, galEl) at " +
                  std::to_string(i);
            idx.clear();
            break;
          }
      }
    }
    c = cache.emplace(ck, std::make_pair(std::move(idx), std::move(why))).first;
  }
  if (c->second.first.empty()) {
    r.why = c->second.second;
    return r;
  }
  r.st = PermStatus::Ok;
  r.idx = &c->second.first;
  return r;
}

// Hand the boundary ports of a VERIFIED statement to the chain checker, as
// VALUES. No hash: this process holds every statement it verified, so comparing
// two ports is a memcmp over data already in hand and there is nothing for an
// adversary to collide. Done on the type-erased (lo, hi) form, so it needs no
// template -- and the slices are the ones the key's port map names, addressing the
// very vector r1cs_lattice_snark_verify was just handed.
//
// Splitting the observation pass in two is what unblocks the parallel verifier.
// Copying a port's values out of `lohi` is O(statement) and moves into the
// parallel half; only the handoff to g_chain stays serial.
struct PendingObs {
  std::uint32_t owner = 0;
  std::uint32_t limb = 0;
  std::string name;
  ::vfhe::PortDir dir{};
  ::vfhe::PortValues vals;
  ::vfhe::PortClass cls{};
  std::uint32_t mod_count = 0;
  std::int32_t region_id = -1;
  std::string part;
  std::uint64_t p_int = 0;  // the field this restatement lives in (shared nets)
};

// PARALLEL HALF. No shared state but combine_perm's memo, which locks internally.
// Returns false -- and the caller REJECTS the artifact -- when an out port the
// plan says is permuted cannot be permuted. `planned_topo` is the matched plan
// board's topology key, never the artifact's.
bool collect_port_observations(const ::vfhe::ProofMeta &m,
                               const std::vector<std::uint64_t> &lohi,
                               const std::string &planned_topo,
                               std::vector<PendingObs> &out, std::string &why) {
  if (!m.ports.valid) return true;
  const std::uint32_t owner =
      m.region_id >= 0 ? static_cast<std::uint32_t>(m.region_id) : m.op_index;
  for (const auto &p : m.ports.ports) {
    if (p.offset + p.length > m.statement_size) continue;
    // Only the combine board's RESULT is permuted; its partials and its input
    // ciphertext are read as-is, exactly as the board writes them.
    const std::vector<std::uint64_t> *perm = nullptr;
    if (p.dir == ::vfhe::PortDir::Out) {
      const PermResult pr = combine_perm(planned_topo, p.name, p.length, m.backend);
      if (pr.st == PermStatus::Bad) {
        why = "port " + p.name + ": " + pr.why;
        return false;
      }
      perm = pr.idx;
    }
    PendingObs o;
    o.vals.reserve(p.length * 2);
    for (std::size_t i = 0; i < p.length; ++i) {
      const std::size_t src = perm ? static_cast<std::size_t>((*perm)[i]) : i;
      if (src >= p.length) {
        why = "port " + p.name + ": automorphism index out of range";
        return false;
      }
      o.vals.push_back(lohi[2 * (p.offset + src)]);
      o.vals.push_back(lohi[2 * (p.offset + src) + 1]);
    }
    o.owner = owner;
    o.limb = m.limb_index;
    o.name = p.name;
    o.dir = p.dir;
    o.cls = p.cls;
    o.mod_count = m.mod_count;
    o.region_id = m.region_id;
    o.part = m.part;
    o.p_int = m.p_int;
    out.push_back(std::move(o));
  }
  return true;
}

// SERIAL HALF, under the verdict lock. Order within a proof is preserved, and the
// dispatch coordinate still travels with each observation so a conflict can say
// WHICH axis its two members differ on -- a naming defect (one key shared across a
// context its net names do not distinguish) rather than a server changing its
// story. Both used to print identically.
void apply_port_observations(std::vector<PendingObs> &obs) {
  for (auto &o : obs)
    g_chain.observe(o.owner, o.limb, o.name, o.dir, std::move(o.vals), o.cls,
                    o.mod_count, o.region_id, o.part, o.p_int);
}

// ---------------------------------------------------------------------------
// Endpoint pinning
// ---------------------------------------------------------------------------
// The interior check binds each proof to its neighbours, but says nothing about
// where the chain starts and ends: a server can hand back a perfectly consistent
// chain computed on values the client never sent. The endpoints are the nets with
// a single member — an `in` port with no indexed producer is a program input, an
// `out` port nothing consumes is a program output — and they mean nothing until
// they are compared against the client's OWN ciphertexts.
//
// The expectation file is a flat text manifest, one record per line:
//
//     <net>  <n>  <v0> <v1> ... <v(2n-1)>
//
// where the values are the (lo, hi) pairs of each field element's canonical
// residue in statement order, in hex, and <net> is the net name as this tool
// reports it (`x<op>:<k>.<comp>@<limb>` for an input, `v<op>.<comp>@<limb>` for an
// output). A client that ran the same compiler derives those names itself.
//
// A CONSTANT endpoint (`k<op>:<role>@<limb>` -- a mulcp plaintext, an EvalMod
// Chebyshev coefficient, rescale's dropped prime) is pinned the same way, but its
// file comes from the program side rather than the client's ciphertexts: the
// bootstrap's are emitted by the plan probe at setup time, from the parameters and
// the public keys, before any server input exists (expect_gen.go). Those run to
// one record per ring coefficient per limb, which is what the BINARY form below
// exists for.
//
// The file MUST come from the client's own encryption and expected result. Note
// --dump-endpoints writes what the SERVER supplied: it exists so the format and
// the net names are discoverable, and feeding its output straight back in proves
// exactly nothing.
// Expectation / kExpectMagic / load_expectations_binary now live in
// vfhe/ExpectFile.h: the binary form is a CROSS-LANGUAGE contract with the
// Lattigo plan probe (expect_gen.go), and neither build can see the other, so it
// is asserted from both sides rather than trusted. Only the TEXT reader below is
// tool-local.
using ::vfhe::Expectation;

const char *kind_name(::vfhe::ChainVerifier::EndpointKind k) {
  switch (k) {
    case ::vfhe::ChainVerifier::EndpointKind::Input:    return "input to";
    case ::vfhe::ChainVerifier::EndpointKind::Output:   return "output of";
    case ::vfhe::ChainVerifier::EndpointKind::Constant: return "plaintext constant of";
  }
  return "?";
}

bool load_expectations(const std::string &path,
                       std::map<std::string, Expectation> &out) {
  // Binary first: a file that starts with the magic is unambiguously binary, and
  // the text reader would otherwise silently accept its header as a comment and
  // report an empty manifest -- i.e. "nothing pinned" instead of "wrong format".
  if (::vfhe::load_expectations_binary(path, out)) return true;
  out.clear();
  std::ifstream in(path);
  if (!in) return false;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    std::string net;
    std::size_t n = 0;
    if (!(is >> net >> n)) continue;
    Expectation e;
    e.vals.reserve(n * 2);
    std::string tok;
    while (is >> tok)
      e.vals.push_back(std::strtoull(tok.c_str(), nullptr, 16));
    if (e.vals.size() != n * 2) {
      std::cerr << "verify: malformed expectation for net " << net << " ("
                << e.vals.size() << " values, expected " << n * 2 << ")\n";
      return false;
    }
    out[net] = std::move(e);
  }
  return true;
}

bool dump_endpoints(const std::string &path,
                    const std::vector<::vfhe::ChainVerifier::Endpoint> &eps) {
  std::ofstream o(path);
  if (!o) return false;
  // Text form. For evk-sized constants use the binary manifest instead (see
  // load_expectations_binary); this dump stays text because it is for reading.
  o << "# vfhe endpoint dump -- THESE ARE THE SERVER'S VALUES.\n"
       "# Provided so the net names and the format are discoverable. Feeding this\n"
       "# file back to --expect compares the server against itself and proves\n"
       "# nothing; the real file must come from the client's own ciphertexts.\n"
       "# <net> <field-elements> <lo> <hi> <lo> <hi> ...   (hex)\n";
  o << std::hex;
  for (const auto &e : eps) {
    o << std::dec << "# " << kind_name(e.kind) << " of op" << e.op << "\n";
    o << e.net << " " << std::dec << (e.vals ? e.vals->size() / 2 : 0)
      << std::hex;
    if (e.vals)
      for (std::uint64_t v : *e.vals) o << " " << v;
    o << "\n";
  }
  return static_cast<bool>(o);
}

// Route one artifact to its field. The switch is over the SLOT PRIME, which is the
// same key the prover dispatches on (LatticeZKSink's VFHE_BIND), so prover and
// verifier cannot disagree about which field a proof lives in.
bool dispatch_verify(const ::vfhe::ProofMeta &m,
                     const std::vector<std::uint64_t> &lohi,
                     const std::vector<std::uint8_t> &proof_bytes,
                     const std::string &key_path, bool &slot_bound,
                     bool release_after) {
  slot_bound = true;
  switch (m.p_int) {
#define VFHE_VERIFY_BIND(SLOT_ID, VAL, PROVER_BASE, PROVER_PARAMS)      \
  case VAL:                                                             \
    return verify_one<::vfhe::prover_Fp<LWE::PROVER_BASE,               \
                                        LWE::PROVER_PARAMS>,            \
                      ::vfhe::prover_Ring<LWE::PROVER_BASE,             \
                                          LWE::PROVER_PARAMS>,          \
                      LWE::PROVER_PARAMS>(m, lohi, proof_bytes,         \
                                          key_path, release_after);
    VFHE_FOREACH_PROVER_BOUND_SLOT(VFHE_VERIFY_BIND)
#undef VFHE_VERIFY_BIND
    default:
      slot_bound = false;
      return false;
  }
}

// ---------------------------------------------------------------------------
// --split-keys: move the vk out of pre-split combined keys
// ---------------------------------------------------------------------------
// Keys baked before the .crs/.vk split carry the vk at the tail of the .crs. This
// walks a key store and splits each one in place (CrsDiskCache.h,
// split_combined_key), typed by the p_int and stmt_size in its .meta. It lives
// here because the verifier is the party that should end up holding the .vk
// files, and because it covers every key, including those the keygen pass skips
// as already present.
int split_one_key(const std::string &crs_path) {
  std::uint64_t p_int = 0, stmt = 0;
  {
    std::ifstream in(crs_path + ".meta");
    std::string k;
    while (in >> k) {
      if (k == "p_int") in >> p_int;
      else if (k == "stmt_size") in >> stmt;
      else { std::string rest; std::getline(in, rest); }
    }
  }
  if (!p_int || !stmt) return -2;
  const std::size_t inner = static_cast<std::size_t>(stmt) + 1u;
  switch (p_int) {
#define VFHE_SPLIT_BIND(SLOT_ID, VAL, PROVER_BASE, PROVER_PARAMS)                  \
  case VAL: {                                                                      \
    using ppT = ::vfhe::prover_Fp<LWE::PROVER_BASE, LWE::PROVER_PARAMS>;           \
    using cpT = ::vfhe::prover_Ring<LWE::PROVER_BASE, LWE::PROVER_PARAMS>;         \
    ensure_field_params<ppT, cpT, LWE::PROVER_PARAMS>();                           \
    return ::vfhe::split_combined_key<                                             \
        libsnark::r1cs_lattice_snark_crs<ppT, cpT, LWE::PROVER_PARAMS>,            \
        libsnark::r1cs_lattice_snark_verification_key<ppT, cpT,                    \
                                                      LWE::PROVER_PARAMS>>(        \
        crs_path, inner);                                                          \
  }
    VFHE_FOREACH_PROVER_BOUND_SLOT(VFHE_SPLIT_BIND)
#undef VFHE_SPLIT_BIND
    default:
      return -3;
  }
}

int split_keys_main(const std::string &root) {
  std::vector<std::string> keys;
  std::function<void(const std::string &)> walk = [&](const std::string &dir) {
    DIR *d = ::opendir(dir.c_str());
    if (!d) return;
    while (dirent *e = ::readdir(d)) {
      const std::string n = e->d_name;
      if (n == "." || n == "..") continue;
      const std::string p = dir + "/" + n;
      if (dir_exists(p)) walk(p);
      else if (n.size() > 4 && n.compare(n.size() - 4, 4, ".crs") == 0) keys.push_back(p);
    }
    ::closedir(d);
  };
  walk(root);
  std::sort(keys.begin(), keys.end());
  std::size_t split = 0, already = 0, no_vk = 0, bad = 0;
  for (const std::string &k : keys) {
    const int r = split_one_key(k);
    if (r == 1) {
      ++split;
      std::cout << "  split    " << k << "\n";
    } else if (r == 0) {
      ++already;
      if (!file_exists(::vfhe::crs_vk_path(k))) {
        ++no_vk;
        std::cout << "  NO VK    " << k << " (proving key only; proofs under it"
                                        " cannot be verified)\n";
      }
    } else {
      ++bad;
      std::cout << "  FAILED   " << k
                << (r == -2   ? " (.meta lacks p_int or stmt_size)"
                    : r == -3 ? " (prime not bound in this build)"
                              : " (tail is not exactly one vk; left untouched)")
                << "\n";
    }
  }
  std::cout << "split-keys: " << keys.size() << " key(s): " << split << " split, "
            << already << " already split (" << no_vk << " without a .vk), " << bad
            << " failed\n";
  return bad ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Directory scan
// ---------------------------------------------------------------------------
std::vector<std::string> list_artifacts(const std::string &dir) {
  std::vector<std::string> out;
  DIR *d = ::opendir(dir.c_str());
  if (!d) return out;
  const std::string ext = ::vfhe::kProofArtifactExt;
  while (dirent *e = ::readdir(d)) {
    const std::string n = e->d_name;
    if (n.size() <= ext.size()) continue;
    if (n.compare(n.size() - ext.size(), ext.size(), ext) != 0) continue;
    out.push_back(dir + "/" + n);
  }
  ::closedir(d);
  // Program order: filenames lead with the zero-padded op/region index and limb,
  // so a lexicographic sort IS the program order (that is what the padding is for).
  std::sort(out.begin(), out.end());
  return out;
}

void usage() {
  std::cerr
      << "usage: verify <proof_dir> [<sidecar.json>] [<crs_plan.json>] "
         "[<program.mlir>] [<crs_key_dir>] ...\n"
         "\n"
         "  <proof_dir>     directory of .vfp proof artifacts (from the prover's\n"
         "                  --proof-dir / HECATE_VFHE_PROOF_DIR)\n"
         "  <sidecar.json>  compiler sidecar: the plan every artifact is bound to,\n"
         "                  declared dataflow edges, region member map. REQUIRED\n"
         "                  for ACCEPT: without it per-proof verification still\n"
         "                  runs, but nothing binds a proof to an op and the\n"
         "                  verdict is REJECT.\n"
         "  <crs_plan.json> optional; cross-checks that every planned key was used\n"
         "  <program.mlir>  optional; recorded in the report for provenance\n"
         "  <crs_key_dir>   directory holding <backend>/<crs_id>.vk (+ .crs.meta).\n"
         "                  Defaults to $HECATE_CRS_PLAN_DIR.\n"
         "\n"
         "  --expect <file>          the ciphertexts YOU encrypted and expect\n"
         "                           back. Text (one net per line) or BINARY --\n"
         "                           use binary for evk-sized constants.\n"
         "                           back, one net per line. Required for ACCEPT:\n"
         "                           without it nothing ties the proofs to your\n"
         "                           own data and only the interior is checked.\n"
         "  --pubconst <dir>         the public-constants store (setup output).\n"
         "                           Defaults to $HECATE_CRS_PUBCONST. When given,\n"
         "                           every split key-switch's automorphism entry\n"
         "                           must be present and match the one recomputed\n"
         "                           from (N, Galois element).\n"
         "  --dump-endpoints <file>  write the server's endpoint values, to\n"
         "                           discover the net names and format. Feeding\n"
         "                           this back to --expect proves nothing.\n"
         "\n"
         "   or: verify --split-keys <crs_key_dir>\n"
         "  move the vk out of every pre-split key in the store into <id>.vk\n";
}

}  // namespace

// Phase timing (stderr, diagnostic only): where verification time goes.
static std::atomic<std::uint64_t> g_t_snark_ns{0}, g_t_lockwait_ns{0}, g_t_lockhold_ns{0};

// Per-site verdict-lock timing: wait and hold, keyed by source line.
static std::atomic<std::uint64_t> g_site_wait[4096], g_site_hold[4096], g_site_n[4096];
struct TimedVerdictLock {
  int line; std::uint64_t t_held;
  explicit TimedVerdictLock(int l) : line(l) {
    const std::uint64_t t0 = vt_now();
    g_verdict_mu.lock();
    t_held = vt_now();
    g_site_wait[line] += t_held - t0; g_t_lockwait_ns += t_held - t0; ++g_site_n[line];
  }
  ~TimedVerdictLock() {
    const std::uint64_t d = vt_now() - t_held;
    g_verdict_mu.unlock();
    g_site_hold[line] += d; g_t_lockhold_ns += d;
  }
};

int main(int argc, char **argv) {
  const std::uint64_t vt_main = vt_now();
  // LIBFF PROFILING IS NOT THREAD-SAFE, AND THE ARTIFACT LOOP IS PARALLEL.
  //
  // enter_block/leave_block write three GLOBAL containers -- block_names (a vector),
  // enter_times and enter_cpu_times (maps) -- before they reach their `#pragma omp
  // critical`, which guards only op_profiling_enter below. Every SNARK verify calls
  // them, so N threads emplace_back on one vector and operator[] on two maps with no
  // synchronisation. That is the heap corruption this tool kept dying on: three runs,
  // three different signatures (SIGSEGV, "malloc(): unaligned tcache chunk",
  // "free(): invalid size"), never at the same artifact, and never single-threaded --
  // OMP_NUM_THREADS=1 ran 12x further and exited cleanly with a REJECT verdict.
  //
  // inhibit_profiling_counters is the early-out that skips those writes entirely.
  // inhibit_profiling_info alone is NOT enough: it is checked AFTER them.
  libff::inhibit_profiling_counters = true;
  libff::inhibit_profiling_info = true;
  if (argc < 2) {
    usage();
    return 2;
  }
  if (std::string(argv[1]) == "--split-keys") {
    if (argc != 3 || !dir_exists(argv[2])) {
      std::cerr << "usage: verify --split-keys <crs_key_dir>\n";
      return 2;
    }
    return split_keys_main(argv[2]);
  }
  const std::string proof_dir = argv[1];
  if (!dir_exists(proof_dir)) {
    std::cerr << "verify: no such proof directory: " << proof_dir << "\n";
    return 2;
  }

  // Inputs after the proof dir are classified by what they ARE, not by position,
  // so the caller can pass them in any order. JSONs are distinguished by content
  // (a sidecar has entries; a crs plan has crs_ids) rather than by filename, which
  // is not a stable signal across the pipeline's stages.
  std::string mlir_path, sidecar_path, crs_plan_path_arg;
  ::vfhe::SidecarPlan sidecar;
  ::vfhe::CrsPlan crs_plan;
  bool have_sidecar = false, have_plan = false;

  std::string expect_path, dump_path;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--expect" && i + 1 < argc) { expect_path = argv[++i]; continue; }
    if (a == "--dump-endpoints" && i + 1 < argc) { dump_path = argv[++i]; continue; }
    if (a == "--pubconst" && i + 1 < argc) { g_pubconst_dir = argv[++i]; continue; }
    if (dir_exists(a)) {
      g_key_dirs.push_back(a);
      continue;
    }
    if (a.size() > 5 && a.compare(a.size() - 5, 5, ".mlir") == 0) {
      mlir_path = a;
      continue;
    }
    ::vfhe::SidecarPlan sp;
    if (::vfhe::read_sidecar(a, sp) && !sp.entries.empty()) {
      sidecar = std::move(sp);
      sidecar_path = a;
      have_sidecar = true;
      continue;
    }
    ::vfhe::CrsPlan cp;
    if (::vfhe::read_crs_plan(a, cp) && !cp.entries.empty()) {
      crs_plan = std::move(cp);
      crs_plan.rebuild_index();
      crs_plan_path_arg = a;
      have_plan = true;
      continue;
    }
    std::cerr << "verify: ignoring unrecognised input: " << a << "\n";
  }

  if (g_key_dirs.empty()) {
    if (const char *e = std::getenv("HECATE_CRS_PLAN_DIR"))
      if (*e) g_key_dirs.push_back(e);
  }
  if (g_key_dirs.empty()) {
    std::cerr << "verify: no CRS key directory (pass one, or set "
                 "HECATE_CRS_PLAN_DIR)\n";
    return 2;
  }
  if (g_pubconst_dir.empty())
    if (const char *e = std::getenv("HECATE_CRS_PUBCONST"))
      if (*e) g_pubconst_dir = e;
  if (!g_pubconst_dir.empty() && !dir_exists(g_pubconst_dir)) {
    std::cerr << "verify: public-constants store " << g_pubconst_dir
              << " is not a directory\n";
    return 2;
  }

  if (have_sidecar) {
    // load_plan, not load_edges: a region proof addresses its ports by BOARD
    // POSITION, and only the sidecar entries say which op each position is.
    g_chain.load_plan(sidecar);
    // The plan every artifact is bound to -- key, field, limb, mod_count -- and
    // where the split key-switch's Galois element comes from. See VerifierPlan.h.
    g_plan = ::vfhe::verifier::build_verifier_plan(sidecar);
    g_dropped_prime = g_plan.dropped_prime;
    g_tally.plan_inconsistent = g_plan.inconsistencies.size();
    for (const auto &msg : g_plan.inconsistencies)
      std::cerr << "  [PLAN] " << msg << "\n";
    check_scale_commensurability(sidecar);
    g_special_prime = build_special_primes(sidecar);
    g_derived.dropped_prime = g_dropped_prime;
    g_derived.special_prime = g_special_prime;
    g_region_internal = build_region_internal(sidecar);
    g_consumed_limbs = ::vfhe::verifier::build_consumed_limbs(sidecar);
  } else {
    std::cerr << "verify: no sidecar given — per-proof verification only; nothing "
                 "binds a proof to an op, composition is NOT checked, and the "
                 "verdict will be REJECT\n";
  }

  const std::vector<std::string> files = list_artifacts(proof_dir);
  if (files.empty()) {
    std::cerr << "verify: no " << ::vfhe::kProofArtifactExt
              << " artifacts in " << proof_dir << "\n";
    return 2;  // nothing proved is not the same as everything verified
  }

  std::cout << "verify: " << files.size() << " artifact(s) in " << proof_dir
            << "\n";
  if (!mlir_path.empty()) std::cout << "  program : " << mlir_path << "\n";
  if (have_sidecar)
    std::cout << "  sidecar : " << sidecar_path << " (" << sidecar.entries.size()
              << " entries, " << sidecar.chain_edges.size() << " edges)\n";
  if (have_plan)
    std::cout << "  crs plan: " << crs_plan_path_arg << " ("
              << crs_plan.entries.size() << " keys)\n";

  if (g_tally.scale_incommensurate)
    std::cerr << "  [scale advisory] " << g_tally.scale_incommensurate
              << " add(s) between values of possibly differing true scale"
                 " (diagnostic only; not part of the verdict)\n";
  std::vector<std::string> failures;
  std::map<std::string, std::size_t> used_keys;

  // GROUP BY KEY BEFORE VERIFYING, THEN VERIFY GROUPS IN PARALLEL.
  //
  // Two problems with walking artifacts in program order. Every distinct crs_id it
  // meets pins a vk in the cache for the rest of the run -- 162 GB resident for 123
  // proofs -- and a third of the wall clock went to the kernel faulting those pages
  // in. And a key's proofs are scattered through the order, so nothing can be
  // released early even in principle.
  //
  // This is the verifier's version of what the runtime already does for proving:
  // load a key once, drain every proof that needs it, then let it go. Grouping by
  // (crs_id, statement size -- the vk's parse stride) makes each key's proofs
  // contiguous, so the last one can drop it (see release_after in verify_one) and
  // residency is bounded by threads x one vk rather than by the whole program.
  //
  // The grouping key comes from a HEADER-ONLY pre-pass: read_proof_artifact_header
  // skips the statement and proof bodies, so this costs a seek and a few hundred
  // bytes per artifact rather than a second full read. An artifact whose header
  // will not parse gets an empty crs_id, groups with the other unreadable ones, and
  // still reaches the loop below to be reported exactly as before.
  std::vector<std::string> hdr_crs(files.size());
  std::vector<std::uint64_t> hdr_stmt(files.size(), 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 8)
#endif
  for (std::size_t i = 0; i < files.size(); ++i) {
    ::vfhe::ProofMeta hm;
    if (::vfhe::read_proof_artifact_header(files[i], hm)) {
      hdr_crs[i] = hm.crs_id;
      hdr_stmt[i] = hm.statement_size;
    }
  }
  std::map<std::pair<std::string, std::uint64_t>, std::vector<std::size_t>> by_key;
  for (std::size_t i = 0; i < files.size(); ++i)
    by_key[{hdr_crs[i], hdr_stmt[i]}].push_back(i);  // files[] is already sorted,
                                                     // so each group keeps program
                                                     // order within itself
  std::vector<std::vector<std::size_t>> groups;
  groups.reserve(by_key.size());
  for (auto &kv : by_key) groups.push_back(std::move(kv.second));
  const std::uint64_t vt_loop = vt_now();
  // Each passing artifact's port observations, PREPARED in the parallel loop (no
  // lock) and committed to g_chain after it, in file order (commit_all).
  std::vector<std::vector<::vfhe::ChainVerifier::Prepared>> prepared(files.size());
  std::cout << "verify: " << groups.size() << " distinct key(s) over "
            << files.size() << " artifact(s)\n";

  // PER-PROOF VERIFICATION IS PARALLEL; THE VERDICT IS NOT.
  //
  // Each iteration reads one artifact, resolves and parses its key's port map, and
  // runs the lattice-SNARK verify -- all of which touch only this iteration's data
  // plus caches that carry their own locks. Proofs do not chain during per-proof
  // verification: composition, cross-prime binding and endpoint pinning are all
  // decided AFTER this loop, over the observations it records.
  //
  // Measured before any of this: 236.7 s for 123 artifacts at 99% CPU -- one core
  // of 128.
  //
  // Parallel over GROUPS, serial within one: two proofs sharing a key would
  // otherwise race to load the same vk, and the whole point of the grouping is that
  // exactly one thread owns a key's lifetime.
  //
  // schedule(dynamic, 1) because groups are wildly uneven: a rotate statement is
  // millions of elements and an addcp is thousands, and verify cost is linear in
  // that. Static chunking hands one thread a block of rotates and leaves the rest
  // idle at the end.
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (std::size_t gi = 0; gi < groups.size(); ++gi) {
   for (std::size_t gk = 0; gk < groups[gi].size(); ++gk) {
    const std::size_t fi = groups[gi][gk];
    // The last proof under this key releases it. `continue` paths below skip the
    // release, which costs one retained vk and no correctness.
    const bool last_of_key = gk + 1 == groups[gi].size();
    const std::string &f = files[fi];
    ::vfhe::ProofMeta m;
    std::vector<std::uint64_t> lohi;
    std::vector<std::uint8_t> proof_bytes;
    {
      TimedVerdictLock lk(__LINE__);
      ++g_tally.seen;
    }

    if (!::vfhe::read_proof_artifact(f, m, &lohi, &proof_bytes)) {
      // NOT NECESSARILY A TORN FILE, and not a proof that failed to verify.
      //
      // This message used to say "unreadable/torn artifact" and increment
      // `verified FAIL`, which reads as "the verifier checked this proof and
      // rejected it". A parser that refuses a COMPLETE artifact reports the same
      // way -- and did: SEAL's key-switch boards exceeded a hard-coded 65536-port
      // cap by ~34 ports, so twelve intact proofs were counted as verification
      // failures and their ops also showed up as MISSING. Diagnosing a suspected
      // unsoundness took a while to come back to a length check.
      //
      // Counted separately now, because "the reader would not accept the bytes" and
      // "the proof does not verify" are different findings and only one of them is
      // about the prover. Still a REJECT either way: an artifact the verifier cannot
      // read is one it cannot check.
      {
        TimedVerdictLock lk(__LINE__);
        std::cerr << "  [unreadable] " << f
                  << "\n      the artifact could not be parsed — a truncated write,"
                     " a version skew, or a\n      well-formed map the reader refuses"
                     " (see read_proof_meta's bounds). This is NOT\n      a proof that"
                     " failed verification.\n";
        failures.push_back(f + ": unreadable");
        ++g_tally.unreadable;
      }
      continue;
    }

    if (m.crs_id.rfind("unplanned_", 0) == 0) {
      {
        TimedVerdictLock lk(__LINE__);
        std::cerr << "  [skip] " << m.crs_id
                  << " — no compile-time key; cannot verify\n";
        ++g_tally.unplanned;
        failures.push_back(f + ": unplanned op, no key");
      }
      continue;
    }

    // Does the compiler agree this proof should exist, under this name? Checked
    // BEFORE verification: a proof that verifies but is attached to the wrong op
    // is worse than one that does not verify, because it silently satisfies
    // somebody else's hand-off.
    //
    // The whole match runs under the verdict lock: it reads and sets `observed`,
    // and one planned board must not be satisfied by two artifacts racing for it.
    // It is a map lookup and a few string compares, never I/O.
    std::string planned_topo;  // the matched board's topology key (Galois element)
    const ::vfhe::verifier::PlannedBoard *planned_board = nullptr;
    if (have_sidecar) {
      TimedVerdictLock lk(__LINE__);
      const bool rgn = m.region_id >= 0;
      const ::vfhe::verifier::MatchResult mr = ::vfhe::verifier::match_artifact(g_plan, m);
      const std::string where = std::string(rgn ? "region " : "op ") +
                                std::to_string(m.op_index) + " limb " +
                                std::to_string(m.limb_index) +
                                (m.part.empty() ? "" : (" part=" + m.part));
      if (mr.kind == ::vfhe::verifier::MatchKind::Undeclared) {
        std::cerr << "  [UNDECLARED] " << where
                  << " — the compiler planned no proof at this (op, limb, part)\n";
        ++g_tally.undeclared;
        failures.push_back(f + ": undeclared (op, limb, part)");
        continue;
      }
      if (mr.kind == ::vfhe::verifier::MatchKind::Relabelled) {
        std::cerr << "  [RELABELLED] " << where << " claims '" << mr.got
                  << "', planned '" << mr.want << "'\n";
        ++g_tally.relabelled;
        failures.push_back(f + ": relabelled proof");
        continue;
      }
      mr.board->observed = true;
      planned_topo = mr.board->topology;
      planned_board = mr.board;
      // mod_count is the PLAN's from here on (it already equals the artifact's --
      // match_artifact refuses a disagreement -- but evk_pad_split and the axis
      // spread must never read a prover-chosen number).
      m.mod_count = mr.board->mod_count;
    }

    const std::string key_path = resolve_key_path(m);
    if (key_path.empty()) {
      {
        TimedVerdictLock lk(__LINE__);
        std::cerr << "  [skip] no key on disk for crs_id=" << m.crs_id
                  << " (backend=" << m.backend << ")\n";
        ++g_tally.no_key;
        failures.push_back(f + ": key not found");
      }
      continue;
    }

    // Port-map provenance, decided BEFORE the ports are used for anything.
    //
    // THE MAP COMES FROM THE KEY, NEVER FROM THE PROOF. It used to come out of
    // the artifact and be "authenticated" by comparing the artifact's own stored
    // ports_fnv against the key's -- but nothing ever recomputed that fnv over
    // the ports the artifact actually carried, so the check compared a number the
    // prover wrote to a number the client held and never to the prover's map. Any
    // map that kept the honest tiling (totality IS recomputed) authenticated
    // while carrying the honest number: permute two equal-length ports' names and
    // the verifier reads each net off the other's slice; relabel one port
    // `advice` and ChainVerifier drops it silently, since Advice is excluded from
    // the net check by design.
    //
    // The map is a property of the key, and the client has the key. So parse it
    // from the .meta -- where connect_deserialize RE-DERIVES layout_fnv from the
    // port lines rather than believing the recorded one -- and use that for every
    // downstream decision. The artifact's claim is then just a staleness check.
    ::vfhe::ConnectSpec key_ports = key_port_map(key_path);
    // ...instantiated for THIS planned board: the .meta names one sibling
    // instance of a shared key, and the instance coordinates (Global key identity,
    // combine component) come from the plan, not the artifact. See
    // VerifierPlan.h instantiate_key_ports.
    if (key_ports.valid && planned_board != nullptr)
      ::vfhe::verifier::instantiate_key_ports(key_ports, g_plan, *planned_board,
                                              m.part);
    if (!key_ports.valid || key_ports.ports.empty()) {
      TimedVerdictLock lk(__LINE__);
      ++g_tally.ports_missing;
      m.ports = ::vfhe::ConnectSpec{};  // nothing authoritative to observe with
    } else {
      // Serialised as one block: `advice_checked` is a once-per-key gate, so a race
      // on it would let two threads both take the "first sighting" branch (double
      // counting a circular advice finding) or both miss it.
      // The two checks are pure functions of (artifact, key map); only the tallies,
      // the axis record and the once-per-key gate need the verdict lock.
      const bool authentic = ::vfhe::verify_ports_authentic(m, key_ports.layout_fnv);
      // Once per KEY, not per artifact: the map is the key's, and several proofs
      // share it. The gate is claimed under the lock; the (pure) check runs outside.
      static std::set<std::string> advice_checked;
      bool first_sighting = false;
      {
        TimedVerdictLock lk(__LINE__);
        if (!authentic) ++g_tally.ports_unauth;
        g_key_axes[m.crs_id] = key_ports.shared_axes;
        first_sighting = advice_checked.insert(m.crs_id).second;
      }
      if (first_sighting && !advice_justifications_ok(key_ports, m.crs_id)) {
        TimedVerdictLock lk(__LINE__);
        ++g_tally.advice_circular;
      }
      // Used even when the artifact's claim disagreed: a mismatch is already a
      // reject, and of the two maps this is the one the client can vouch for.
      m.ports = std::move(key_ports);
    }
    // The statement must be the size the key was generated against, or the vk
    // parses at the wrong stride and every downstream answer is noise.
    if (const std::uint64_t ks = key_stmt_size(key_path)) {
      if (ks != m.statement_size) {
        {
          TimedVerdictLock lk(__LINE__);
          std::cerr << "  [FAIL] " << m.crs_id << " op=" << m.op_index
                    << " limb=" << m.limb_index << " — statement is "
                    << m.statement_size << " elements, key was generated for " << ks
                    << "\n";
          ++g_tally.failed;
          failures.push_back(f + ": statement size does not match the key");
        }
        continue;
      }
    }

    // TOTALITY. A port map that does not tile the statement leaves public wires
    // nobody is committed to -- not pinned by agreement, not declared a constant
    // for the caller to pin, not declared advice pinned elsewhere. Every unbound
    // value found in this codebase had exactly that shape, so a partial map is a
    // reject rather than a note.
    if (!m.ports.total) {
      TimedVerdictLock lk(__LINE__);
      ++g_tally.ports_partial;
    }

    // The board publishes the constants its KEY does not bind. Checked positively,
    // per family, because the negative checks above cannot see this hole.
    //
    // LINTRANS is the case that motivates it. Its DFT diagonals used to be baked
    // into the constraint coefficients, so the CRS was the commitment: a prover
    // applying a different decoding matrix could not produce a proof under that
    // key. Moving them into the statement is what collapsed 804 keys into one
    // blueprint per baby-step count -- and it moved the binding onto the `g:w[...]`
    // Global nets and the --expect record that pins them. Nothing else pins them,
    // and the DFT is the bootstrap's decoding matrix, so an unpinned one is total.
    //
    // A board that simply stops emitting those ports is still TOTAL (the diagonals
    // would be claimed as boundary or advice), still authentic, and still verifies.
    // The endpoint pass would just have fewer Global nets to pin, and "fewer things
    // to check" is exactly what an absent check looks like. So the requirement is
    // stated here rather than inferred from what happens to be present.
    if (m.topology_key.rfind("LINTRANS", 0) == 0 &&
        m.ports.count(::vfhe::PortClass::Global) == 0) {
      {
        TimedVerdictLock lk(__LINE__);
        std::cerr << "  [FAIL] " << m.crs_id << " op=" << m.op_index
                  << " limb=" << m.limb_index
                  << " — LINTRANS board published no Global port: its DFT diagonals"
                     " are a public input the key does not bind, so nothing pins"
                     " them\n";
        ++g_tally.const_unpublished;
        failures.push_back(f + ": lintrans diagonals not published for pinning");
      }
      continue;
    }

    // CANONICAL STATEMENT. Each element must be its canonical residue: lo < p_int,
    // hi == 0 (every catalog prime is < 2^64). from_lohi assigns `.value` raw, so a
    // non-canonical element means something different to the SNARK (which reduces,
    // or for a 64-bit field overflows, on it) than to every net comparison (a memcmp
    // over lo/hi). See VerifierPlan.h first_noncanonical.
    if (const long bad = ::vfhe::verifier::first_noncanonical(lohi, m.p_int); bad >= 0) {
      TimedVerdictLock lk(__LINE__);
      std::cerr << "  [FAIL] " << m.crs_id << " op=" << m.op_index
                << " limb=" << m.limb_index << " — statement element " << bad
                << " is not a canonical residue mod " << m.p_int << "\n";
      ++g_tally.noncanonical;
      ++g_tally.failed;
      failures.push_back(f + ": non-canonical statement element");
      continue;
    }

    // A verifier consumes bytes chosen by the party it is constraining, so it must
    // never abort on them. The lattice-SNARK decrypt throws on a proof it cannot
    // make sense of ("Decryption Corruption"); letting that escape turns a REJECT
    // into a crash -- no verdict at all, and a trivial denial of service. Any
    // exception here is the artifact's fault and is counted as a failure.
    bool slot_bound = true;
    bool ok = false;
    bool threw = false;  // set in the catches: `continue` cannot leave a lock scope
    try {
      const std::uint64_t vt0 = vt_now();
      ok = dispatch_verify(m, lohi, proof_bytes, key_path, slot_bound,
                           last_of_key);
      g_t_snark_ns += vt_now() - vt0;
    } catch (const std::exception &ex) {
      // An exception must not escape an OpenMP structured block, so it is caught
      // here exactly as before -- the catch is inside the loop body, which is what
      // makes the parallel region legal as well as safe.
      TimedVerdictLock lk(__LINE__);
      std::cerr << "  [FAIL] " << m.crs_id << " op=" << m.op_index
                << " limb=" << m.limb_index << " — verification threw: "
                << ex.what() << "\n";
      ++g_tally.failed;
      failures.push_back(f + std::string(": verification threw: ") + ex.what());
      ok = false;
      threw = true;
    } catch (...) {
      TimedVerdictLock lk(__LINE__);
      std::cerr << "  [FAIL] " << m.crs_id << " op=" << m.op_index
                << " — verification threw an unknown exception\n";
      ++g_tally.failed;
      failures.push_back(f + ": verification threw");
      ok = false;
      threw = true;
    }
    if (threw) continue;
    if (!slot_bound) {
      {
        TimedVerdictLock lk(__LINE__);
        std::cerr << "  [skip] prime " << m.p_int << " (slot " << m.slot_id
                  << ") is not prover-bound in this build\n";
        ++g_tally.unbound_slot;
        failures.push_back(f + ": unbound slot");
      }
      continue;
    }

    // The expensive half of the observation pass runs HERE, unlocked: lifting this
    // proof's port values out of its statement touches nothing shared.
    std::vector<PendingObs> obs;
    std::string perm_why;
    bool perm_ok = true;
    if (ok) perm_ok = collect_port_observations(m, lohi, planned_topo, obs, perm_why);

    // ...and only the verdict itself is serialised. What remains under the lock is
    // map operations proportional to the port count, not the statement.
    bool commit_obs = false;
    {
      const std::uint64_t vtw = vt_now();
      TimedVerdictLock lk(__LINE__);
      const std::uint64_t vth = vt_now();
      g_t_lockwait_ns += vth - vtw;
      struct HoldTimer { std::uint64_t t; ~HoldTimer() { g_t_lockhold_ns += vt_now() - t; } } _hold{vth};
      ++used_keys[m.crs_id];
      {
        AxisSpread &sp = g_axis_spread[m.crs_id];
        sp.levels.insert(m.mod_count);
        sp.segments.insert(m.region_id);
        sp.parts.insert(m.part);
      }
      if (ok && !check_derived_constants(m, lohi)) {
        ok = false;
        failures.push_back(f + ": derived constant mismatch");
      }
      if (ok && !perm_ok) {
        // The proof verified, but its result cannot be placed on the nets: the
        // rotation it claims to implement is not established, so it binds nothing.
        ok = false;
        ++g_tally.perm_bad;
        std::cerr << "  [PERM] " << m.crs_id << " op=" << m.op_index
                  << " limb=" << m.limb_index << " — " << perm_why << "\n";
        failures.push_back(f + ": split key-switch automorphism not established");
      }
      if (ok) {
        ++g_tally.passed;
        commit_obs = true;
      } else {
        ++g_tally.failed;
        std::cerr << "  [FAIL] " << m.crs_id << " op=" << m.op_index
                  << " limb=" << m.limb_index
                  << (m.part.empty() ? "" : (" part=" + m.part)) << "\n";
        failures.push_back(f + ": verification failed");
      }
    }
    if (commit_obs) {
      auto &dst = prepared[fi];
      dst.reserve(obs.size());
      for (auto &o : obs)
        dst.push_back(g_chain.prepare(o.owner, o.limb, o.name, o.dir,
                                      std::move(o.vals), o.cls, o.mod_count,
                                      o.region_id, o.part, o.p_int));
    }
   }
  }

  // Thread completion order is not artifact order, so the failure list is sorted
  // back into the deterministic order a reader (and a diff between runs) expects.
  // Filenames lead with the zero-padded op/region index, so this is program order.
  const std::uint64_t vt_commit = vt_now();
  {
    std::size_t n = 0;
    for (const auto &v : prepared) n += v.size();
    std::vector<::vfhe::ChainVerifier::Prepared> flat;
    flat.reserve(n);
    for (auto &v : prepared)
      for (auto &o : v) flat.push_back(std::move(o));
    prepared.clear();
#if defined(_OPENMP)
    const unsigned shards = static_cast<unsigned>(std::max(1, omp_get_max_threads()));
#else
    const unsigned shards = 1;
#endif
    std::fprintf(stderr, "[verify-timing] commit: flatten %.1fs, %zu observations\n",
                 (vt_now() - vt_commit) / 1e9, n);
    g_chain.commit_all(std::move(flat), shards);
  }
  const std::uint64_t vt_post = vt_now();
  std::sort(failures.begin(), failures.end());

  // ---- report --------------------------------------------------------------
  // The other direction: a planned proof nobody supplied. An op with no declared
  // edges is invisible to the chain walk's `unobserved`, so this is not redundant
  // with it.
  if (have_sidecar) {
    for (const auto &kv : g_plan.boards) {
      for (const auto &b : kv.second) {
        if (b.observed) continue;
        ++g_tally.missing;
        if (g_tally.missing <= 20)
          std::cout << "  [MISSING] " << (std::get<0>(kv.first) ? "region " : "op ")
                    << std::get<1>(kv.first) << " limb " << std::get<2>(kv.first)
                    << (std::get<3>(kv.first).empty()
                            ? std::string()
                            : (" part=" + std::get<3>(kv.first)))
                    << " " << (b.crs_id.empty() ? "<no derivable key>" : b.crs_id)
                    << " (" << b.desc << ") — planned, never proved\n";
      }
    }
    if (g_tally.missing > 20)
      std::cout << "  ... " << (g_tally.missing - 20) << " more missing\n";
  }

  std::cout << "\n== per-proof ==\n"
            << "  seen            : " << g_tally.seen << "\n"
            << "  verified PASS   : " << g_tally.passed << "\n"
            << "  verified FAIL   : " << g_tally.failed << "\n"
            << "  UNREADABLE      : " << g_tally.unreadable
            << "   (artifact the reader could not parse — not a failed proof)\n"
            << "  no key on disk  : " << g_tally.no_key << "\n"
            << "  unplanned op    : " << g_tally.unplanned << "\n"
            << "  unbound slot    : " << g_tally.unbound_slot << "\n"
            << "  COMBINED KEY    : " << g_tally.combined_key
            << "   (vk inside the prover's .crs — not verified)\n"
            << "  NON-CANONICAL   : " << g_tally.noncanonical
            << "   (statement element not reduced mod its prime)\n"
            << "  AUTOMORPHISM    : " << g_tally.perm_bad
            << "   (split key-switch rotation not established)\n";

  if (have_sidecar)
    std::cout << "\n== vs the compiler's plan ==\n"
              << "  planned proofs  : " << g_plan.count() << "\n"
              << "  UNDECLARED      : " << g_tally.undeclared
              << "   (artifact for an (op, limb, part) never planned)\n"
              << "  RELABELLED      : " << g_tally.relabelled
              << "   (artifact under the wrong key, field or mod_count)\n"
              << "  PLAN INCONSISTENT: " << g_tally.plan_inconsistent
              << "   (the sidecar disagrees with itself)\n"
              << "  MISSING         : " << g_tally.missing
              << "   (planned, no artifact)\n"
              << "\n";

  std::cout << "\n== port-map provenance ==\n"
            << "  unauthenticated : " << g_tally.ports_unauth
            << "   (port map not confirmed against the key's .meta)\n"
            << "  absent          : " << g_tally.ports_missing << "\n"
            << "  advice circular : " << g_tally.advice_circular
            << "   (an unchecked wire pinned by another unchecked wire)\n"
            << "  NOT TOTAL       : " << g_tally.ports_partial
            << "   (statement has wires no port claims)\n"
            << "  const unpublished: " << g_tally.const_unpublished
            << "   (a public constant the key does not bind, not offered for "
               "pinning)\n";
  if (g_tally.ports_unauth || g_tally.ports_missing)
    std::cout << "  These proofs' ports were taken from the artifact, i.e. the "
                 "prover chose how\n  its own statement is carved up — so "
                 "composition below does not cover them.\n  Re-bake the keys so "
                 "their .meta carries ports_fnv.\n";

  // ---- endpoints ------------------------------------------------------------
  // Where the chain starts and ends. Checked BEFORE the interior report, because
  // an interior that holds over values the client never sent is not a result.
  bool endpoints_ok = false;
  const auto eps = g_chain.endpoints();
  if (!dump_path.empty()) {
    if (dump_endpoints(dump_path, eps))
      std::cout << "\nwrote " << eps.size() << " endpoint(s) to " << dump_path
                << " (SERVER-supplied values; see the file header)\n";
    else
      std::cerr << "verify: could not write " << dump_path << "\n";
  }

  std::cout << "\n== derived constants ==\n"
            << "  recomputed OK   : " << g_const_checked
            << "   (invq / qlast / invp, checked against the prime chain)\n"
            << "  MISMATCHED      : " << g_const_mismatch
            << "   (proof names a different dropped or special prime)\n"
            << "  underivable     : " << g_const_underived
            << "   (left unpinned; must come from --expect)\n";

  std::cout << "\n== endpoints ==\n";
  if (expect_path.empty()) {
    std::cout << "  " << (eps.size() - g_derived.recomputed_nets.size())
              << " of " << eps.size()
              << " endpoint(s) UNPINNED — no --expect given.\n"
                 "  Nothing ties this computation to ciphertexts you encrypted "
                 "or expect back;\n  the composition result below covers the "
                 "interior only.\n";
  } else {
    std::map<std::string, Expectation> expect;
    if (!load_expectations(expect_path, expect)) {
      std::cerr << "verify: could not read expectations from " << expect_path
                << "\n";
      return 2;
    }
    // The verdict itself lives in vfhe/EndpointPinning.h, shared with the keyless
    // composition check so the two tools cannot reach different answers.
    const ::vfhe::verifier::EndpointPinReport pr = ::vfhe::verifier::pin_endpoints(
        g_chain, eps, expect, g_derived.recomputed_nets, g_region_internal,
        g_consumed_limbs, std::cout, expect_path);
    ::vfhe::verifier::print_endpoint_report(std::cout, pr);
    endpoints_ok = pr.ok();
  }

  // No sidecar means no plan and no composition: nothing checked binds any proof
  // to an op, so there is nothing to ACCEPT. (It used to default to true.)
  bool chain_ok = false;
  if (have_sidecar) {
    // HECATE_VFHE_NET_MULT=1 -- what the self-contained artifact costs.
    //
    // Reported from the chain rather than recomputed, because net identity is not a
    // property of a port name: net_of() resolves region members to their own op,
    // splits evk padding, and applies limb overrides. A second implementation that
    // drifted from this one would price a duplication the verifier does not actually
    // have, which is the one way this number could mislead.
    if (const char *nm = std::getenv("HECATE_VFHE_NET_MULT")) {
      if (*nm && *nm != '0') {
        struct Agg {
          std::size_t nets = 0, occ = 0;
          double elems = 0, redundant = 0;  // element-occurrences, and the (n-1) part
        };
        // BY CLASS, NOT BY KIND. Boundary arrives as several kinds ('o' output,
        // 't' tuple, 'i' input, '' plain operand) because parse_port classifies the
        // wire's role; only Constant/Shared/Global are forced to a single kind. A map
        // keyed on the raw char therefore splits boundary across four rows, each with
        // its own mean, and no row is the class's actual multiplicity.
        auto kname = [](char k) {
          return k == 'k'   ? "constant"
                 : k == 's' ? "shared"
                 : k == 'g' ? "global"
                            : "boundary";
        };
        std::map<std::string, Agg> by_class;
        std::map<std::size_t, std::size_t> hist;  // multiplicity -> net count
        for (const auto &u : g_chain.net_uses()) {
          Agg &a = by_class[kname(u.kind)];
          a.nets++;
          a.occ += u.members;
          a.elems += double(u.elems) * double(u.members);
          a.redundant += double(u.elems) * double(u.members ? u.members - 1 : 0);
          hist[u.members]++;
        }
        std::printf("\n=== net multiplicity ===\n");
        {
          const std::size_t seen = g_tally.seen;
          const std::size_t nomap = g_tally.ports_missing;
          const std::size_t covered = seen > nomap ? seen - nomap : 0;
          std::printf("COVERAGE: %zu of %zu artifact(s) contributed observations\n",
                      covered, seen);
          if (nomap)
            std::printf("  %zu artifact(s) carry no port map, so their wires appear"
                        " in NO net below -- the multiplicities describe that"
                        " subset, not the corpus\n",
                        nomap);
        }
        std::printf("%-10s %8s %10s %8s %18s %18s\n", "class", "nets", "occurr.",
                    "mean n", "elem-occurrences", "redundant (n-1)");
        Agg tot;
        for (const auto &kv : by_class) {
          const Agg &a = kv.second;
          std::printf("%-10s %8zu %10zu %8.2f %18.0f %18.0f\n", kv.first.c_str(),
                      a.nets, a.occ, a.nets ? double(a.occ) / double(a.nets) : 0.0,
                      a.elems, a.redundant);
          tot.nets += a.nets; tot.occ += a.occ;
          tot.elems += a.elems; tot.redundant += a.redundant;
        }
        std::printf("%-10s %8zu %10zu %8.2f %18.0f %18.0f\n", "TOTAL", tot.nets,
                    tot.occ, tot.nets ? double(tot.occ) / double(tot.nets) : 0.0,
                    tot.elems, tot.redundant);
        std::printf("redundant share of observed elements: %.1f%%\n",
                    tot.elems > 0 ? 100.0 * tot.redundant / tot.elems : 0.0);
        std::printf("multiplicity histogram (n: nets):");
        std::size_t shown = 0;
        for (const auto &kv : hist) {
          if (shown++ == 12) { std::printf("  ..."); break; }
          std::printf("  %zu:%zu", kv.first, kv.second);
        }
        std::printf("\n");
        // ADVICE IS NOT HERE AND THAT IS NOT AN OMISSION: observe() drops it, since
        // no net compares an advice wire. Its bytes cannot be recovered by sending a
        // net once, so a dedup estimate must not count them.
        std::printf("(advice excluded: it is pinned by constraints, not compared,"
                    " so none of it is redundant under this measure)\n");
      }
    }
    const auto r = g_chain.check();
    // An untied shared value is not cosmetic: the cross-prime agreement is what
    // stops a maintenance proof being vacuous (NTT is a bijection, so any claimed
    // result admits some delta). A value only one proof restated has no such tie,
    // so it belongs in the verdict, not in a footnote.
    //
    // UNRESOLVED IS A REJECT, and this is the guard that was missing.
    //
    // Work out what can even land there. Advice returns before the counter (it is
    // pinned by constraints, not by agreement). Constant, Shared and Global all force
    // pr.ok, so they cannot. What remains is a BOUNDARY port whose role name the port
    // grammar failed to parse -- that is, a wire the design says crosses a proof
    // boundary and must be bound by agreement, which instead got silently dropped and
    // compared against nothing.
    //
    // This has happened. When PortClass::Shared was added, every shared-bit port
    // decoded as Boundary with a name outside the grammar and 16384 ports per rescale
    // proof vanished into `unresolved` -- the cross-prime tie never ran, and the run
    // still passed (see ConnectSpec::port_class_from_u8, which fixed the decoder). The
    // decoder was the bug; the missing VERDICT is why nothing said so.
    //
    // Note what totality does and does not give: connect_finalize proves every element
    // of the statement is CLAIMED by some port, at keygen. It says nothing about
    // whether a claimed port is ever COMPARED, at verify. This closes that gap, and
    // without it the composition argument (Atapoor et al. §3.2: the wire is in both
    // statements and the verifier requires them equal) is asserted rather than checked.
    //
    // PADDING is counted apart from unresolved on purpose and is NOT included here: a
    // grouped region board's unoccupied segments map to no op BY CONSTRUCTION, so they
    // are not a claim about anything. They are still constrained by the board's own
    // R1CS. That is an assumption about the generator, not something this tool checks;
    // it is called out in ChainVerifier::observe rather than silently relied on.
    chain_ok = r.ok() && r.unobserved == 0 && r.shared == r.shared_bound &&
               r.unresolved == 0;
    std::cout << "\n== composition ==\n"
              << "  declared edges  : " << r.edges << "\n"
              << "    checked       : " << r.checked << "\n"
              << "    matched       : " << r.matched << "\n"
              << "      of which    : " << r.aliased
              << " aliased inside one region board (no in-port to compare)\n"
              << "    MISMATCHED    : " << r.mismatched << "\n"
              << "    unobserved    : " << r.unobserved
              << "   (declared, but one/both ends never proved)\n"
              << "  nets            : " << r.nets << "\n"
              << "    bound (>=2)   : " << r.bound << "\n"
              << "    agreed        : " << r.agreed << "\n"
              << "    CONFLICTED    : " << r.conflicted << "\n"
              << "    dangling      : " << r.dangling
              << "   (singleton — includes every program input/output, which "
                 "this\n                     tool does not yet pin to client "
                 "ciphertexts)\n"
              << "    UNRESOLVED    : " << r.unresolved
              << "   (boundary port whose name the grammar could not parse —\n"
                 "                     a crossing wire nothing compared)\n"
              << "  cross-prime     : " << r.shared_agreed << "/"
              << r.shared_bound << " shared value(s) agree (" << r.shared
              << " seen)\n";
    if (r.shared > r.shared_bound) {
      std::cout << "    NOTE " << (r.shared - r.shared_bound)
                << " shared value(s) not restated in two distinct fields — the "
                   "cross-prime tie\n         that makes a maintenance proof "
                   "non-vacuous never happened for those.\n         op(s):";
      for (std::uint32_t op : r.shared_untied_ops) std::cout << " " << op;
      std::cout << "\n";
    }
    for (const auto &fl : r.failures)
      std::cout << "    [net] " << fl.net << ": " << fl.reason << " (producer op "
                << fl.producer_op << " -> consumer op " << fl.consumer_op
                << " operand " << fl.operand << ", limb " << fl.limb << ")\n";
  }

  // ---- sharing axes: declared vs used ---------------------------------------
  // Each key's .meta may declare the axes it is meant to be reused along. Compare
  // that against how it was ACTUALLY reused in this run. A key used along an axis
  // it never declared is one CRS quietly serving two contexts; a key with no
  // declaration at all is counted separately, because silence is not a claim.
  {
    std::size_t multi = 0;
    for (const auto &kv : g_axis_spread) {
      const AxisSpread &sp = kv.second;
      std::vector<std::string> used;
      if (sp.levels.size() > 1) used.push_back("level");
      if (sp.segments.size() > 1) used.push_back("segment");
      if (sp.parts.size() > 1) used.push_back("part");
      if (used.empty()) continue;
      ++multi;
      const auto kp = g_key_axes.find(kv.first);
      if (kp == g_key_axes.end() || kp->second.empty()) {
        ++g_tally.axis_unlabelled;
        continue;
      }
      for (const auto &a : used)
        if (std::find(kp->second.begin(), kp->second.end(), a) ==
            kp->second.end()) {
          std::cerr << "  [AXIS] " << kv.first << " was used across '" << a
                    << "' but its .meta does not declare that axis — one CRS "
                       "serving a context nobody said it served\n";
          ++g_tally.axis_undeclared;
        }
    }
    std::cout << "\n== sharing axes ==\n"
              << "  keys reused     : " << multi
              << "   (used at more than one coordinate on some axis)\n"
              << "  UNDECLARED      : " << g_tally.axis_undeclared
              << "   (reused along an axis the key's .meta does not name)\n"
              << "  unlabelled      : " << g_tally.axis_unlabelled
              << "   (reused, but the key declares no axes at all)\n";
  }

  // A planned key that no proof used means an op the compiler expected to be
  // proved was not — the same class of gap as an unobserved edge, visible only
  // from the plan side.
  std::size_t unused_keys = 0;
  if (have_plan) {
    for (const auto &e : crs_plan.entries)
      if (!used_keys.count(e.crs_id)) ++unused_keys;
    std::cout << "\n== coverage vs crs plan ==\n"
              << "  planned keys    : " << crs_plan.entries.size() << "\n"
              << "  keys exercised  : " << used_keys.size() << "\n"
              << "  never used      : " << unused_keys << "\n";
  }

  // ACCEPT requires every one of these, because each closes a different way for a
  // server to be simultaneously "all proofs verified" and wrong:
  //   have_sidecar                     without the plan nothing below is checked
  //   combined_key/noncanonical        a key the prover could forge under, or a
  //                                    statement whose verified and compared
  //                                    meanings differ
  //   plan_inconsistent/perm_bad       a plan that cannot say which board is right,
  //                                    or a rotation whose automorphism is unproved
  //   failed/no_key/unbound/unplanned  a proof that did not, or could not, verify
  //   undeclared/relabelled/missing    the right proofs, attached to the wrong ops
  //   ports_unauth/ports_missing       composition checked over a carving the
  //                                    prover chose
  //   chain_ok                         interior hand-offs actually hold, every
  //                                    cross-prime tie ran, and every boundary port
  //                                    RESOLVED to a net somebody compared
  //   endpoints_ok                     the chain is about the client's own data
  const bool all_ok = have_sidecar &&
                      g_tally.failed == 0 && g_tally.unreadable == 0 &&
                      g_tally.combined_key == 0 && g_tally.noncanonical == 0 &&
                      g_tally.plan_inconsistent == 0 && g_tally.perm_bad == 0 &&
                      g_tally.no_key == 0 &&
                      g_tally.unplanned == 0 && g_tally.unbound_slot == 0 &&
                      g_tally.undeclared == 0 && g_tally.relabelled == 0 &&
                      g_tally.missing == 0 && g_tally.ports_unauth == 0 &&
                      g_tally.ports_missing == 0 &&
                      g_tally.ports_partial == 0 &&
                      g_tally.const_unpublished == 0 &&
                      g_tally.advice_circular == 0 &&
                      g_tally.axis_undeclared == 0 && g_tally.passed > 0 &&
                      chain_ok && endpoints_ok;

  {
    const std::uint64_t vt_end = vt_now();
    auto s_ = [](std::uint64_t ns) { return ns / 1e9; };
    std::fprintf(stderr,
                 "[verify-timing] setup=%.1fs loop=%.1fs commit=%.1fs post=%.1fs total=%.1fs | in loop, summed over threads:"
                 " snark+vk=%.1fs lock_wait=%.1fs lock_hold=%.1fs\n",
                 s_(vt_loop - vt_main), s_(vt_commit - vt_loop), s_(vt_post - vt_commit), s_(vt_end - vt_post), s_(vt_end - vt_main),
                 s_(g_t_snark_ns), s_(g_t_lockwait_ns), s_(g_t_lockhold_ns));
    std::fprintf(stderr, "[verify-timing] of which: vk load=%.1fs snark check=%.1fs (summed over threads)\n",
                 s_(g_t_vkload_ns), s_(g_t_snarkonly_ns));
    for (int l = 0; l < 4096; ++l)
      if (g_site_hold[l] > 50000000ull || g_site_wait[l] > 1000000000ull)
        std::fprintf(stderr, "[verify-timing]   lock site line %d: n=%llu hold=%.2fs wait=%.1fs\n", l,
                     (unsigned long long)g_site_n[l].load(), s_(g_site_hold[l]), s_(g_site_wait[l]));
  }
  std::cout << "\nverify: " << (all_ok ? "ACCEPT" : "REJECT") << "\n";
  if (!all_ok && expect_path.empty())
    std::cout << "  (endpoints were never pinned — pass --expect <file> with the "
                 "ciphertexts you\n   encrypted and expect back; --dump-endpoints "
                 "<file> shows the format)\n";
  if (!all_ok && !failures.empty()) {
    std::cout << "reasons (" << failures.size() << "):\n";
    for (std::size_t i = 0; i < failures.size() && i < 40; ++i)
      std::cout << "  - " << failures[i] << "\n";
    if (failures.size() > 40)
      std::cout << "  ... " << (failures.size() - 40) << " more\n";
  }
  return all_ok ? 0 : 1;
}
