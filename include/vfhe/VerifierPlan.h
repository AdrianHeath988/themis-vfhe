// VerifierPlan -- what the independent verifier requires of an artifact set,
// derived from the COMPILER's sidecar and nothing the prover wrote.
//
// Everything in a ProofMeta is the prover's claim: which op, which limb, which key,
// which field. The proof itself only pins the statement to the key it was verified
// against, and that key is found by the artifact's own crs_id. So unless the
// verifier independently knows which key, field and limb each planned proof must
// use, a valid proof under ANY key the store holds can be filed under any op:
//
//   * a proof under a different blueprint of the right kind (another rescale
//     width, another rotation offset, another mod-count bucket),
//   * a proof in a different prime's field, relabelled onto this limb's nets,
//   * a key-switch with its P-factor simply left out (the old plan did not name it),
//   * a rescale drop board proved in some field other than the dropped prime's.
//
// This header turns the sidecar into the exact set of boards that must exist:
//
//     (is_region, op|region id, artifact limb, part)  ->  { crs_id, p_int, mod_count }
//
// and matches an artifact against it. Header-only so the rules are unit-testable
// without the SNARK stack (tools/verifier_binding_test.cpp).
//
// THE LIMB AN ARTIFACT CARRIES is not always the sidecar entry's limb_index. It is
// whatever the prover passes to record_proof, and for three families that is fixed
// by the board rather than by the dispatch:
//
//   RELIN_/ROTATE_ P-factor   prove_relin(mod_count, is_p=true, ...): the special
//                             prime sits one past the last surviving limb, at
//                             index mod_count. (The compiler's P mark carries
//                             limb_index 0 and LIMB_<mod_count> in its key.)
//   KS1 P-factor              prove_relin(L, is_p=true, ...): the shape's L.
//   rescale drop board        prove_rescale_dropped records `dropped` == mod_count,
//                             in the DROPPED prime's field, part "drop".
//   wide range (MPRANGE*,     prove_wide_range records limb 0. (MODUP used to be
//   MDRANGE)                  here too; it records its factor limb now.)
//
// Everything else records the dispatch limb, which is the entry's limb_index.
//
// A STATIC MODEL, STATED. The sidecar's limb set and mod_count come from the
// compiler's forward limb-count model. An honest run whose runtime limb count
// disagrees with it now REJECTS (as MISSING / RELABELLED) instead of passing a
// coarser (op, kind) check. That is deliberate: the coarse check is what let a
// proof under the wrong key, field or limb be filed as planned.

#ifndef VFHE_VERIFIER_PLAN_H
#define VFHE_VERIFIER_PLAN_H

#include <cstdint>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "vfhe/CrsPlan.h"
#include "vfhe/LayerPartition.h"
#include "vfhe/PrimeCatalogGenerated.h"
#include "vfhe/ProofArtifact.h"
#include "vfhe/SidecarPlan.h"

namespace vfhe {
namespace verifier {

// One board the plan requires.
struct PlannedBoard {
  std::string crs_id;         // the key the prover must have used
  std::string alt_crs_id;     // the compiler's own spelling (mnt_crs_id), if any
  std::string want_topology;  // universal only: the kind lives in the topology key
  std::string topology;       // the sidecar's topology key (Galois element, shape)
  std::uint64_t p_int = 0;    // the field the proof must live in
  std::uint32_t mod_count = 0;
  std::uint32_t op_index = 0;  // the sidecar op this board came from (reporting)
  std::string desc;            // human-readable origin, for [MISSING]
  bool region = false;         // a region board: `topology` is just one member's
  bool observed = false;
};

// (is_region, op-or-region id, artifact limb, part).
using PlanKey = std::tuple<bool, std::uint32_t, std::uint32_t, std::string>;

struct VerifierPlan {
  std::map<PlanKey, std::vector<PlannedBoard>> boards;
  // op_index -> the prime its rescale drops (also the invq/qlast authority).
  std::map<std::uint32_t, std::uint64_t> dropped_prime;
  // Sidecar self-inconsistencies found while planning. Each is a REJECT: a plan that
  // disagrees with itself cannot say which board is the right one.
  std::vector<std::string> inconsistencies;
  // crs_id -> every topology key the plan serves with that key. One key routinely
  // serves several instances (one digit board per Galois element, one blueprint per
  // LINTRANS step); see instantiate_key_ports for why the verifier needs the set.
  std::map<std::string, std::set<std::string>> topologies_of_key;

  std::size_t count() const {
    std::size_t n = 0;
    for (const auto &kv : boards) n += kv.second.size();
    return n;
  }
};

inline std::uint64_t catalog_prime(const std::string &slot) {
  if (slot.empty()) return 0;
  return catalog_prime_for_slot(slot);
}

// First catalog slot holding `p` -- the same rule LatticeZKSink's slot_id_of_prime
// uses to name the drop board's key.
inline std::string catalog_slot_of_prime(std::uint64_t p) {
  for (std::size_t i = 0; i < kPrimeCatalogSize; ++i)
    if (kPrimeCatalog[i].value == p) return std::string(kPrimeCatalog[i].id);
  return std::string();
}

inline bool starts_with(const std::string &s, const char *p) {
  return s.rfind(p, 0) == 0;
}

// The number after "_LIMB_", or -1.
inline long topo_limb_token(const std::string &tk) {
  const std::size_t p = tk.rfind("_LIMB_");
  if (p == std::string::npos) return -1;
  const char *s = tk.c_str() + p + 6;
  if (*s < '0' || *s > '9') return -1;
  return std::strtol(s, nullptr, 10);
}

// Bootstrap sub-ops are numbered in a band above anything the compiler emits; their
// rows come from the setup probe, which records exactly what is dispatched, so none
// of the compiler's over-emission rules apply to them.
inline bool is_bootstrap_sub_op(std::uint32_t op) { return op >= kBootstrapSubOpBase; }

// The limb the artifact for this entry will carry. See the header comment.
inline std::uint32_t planned_artifact_limb(const TraceEntry &e) {
  const std::string &tk = e.topology_key;
  // MODUP is NOT here any more: its boards record the factor limb the lift lands
  // in (0 for the producing board), which is the entry's own limb_index, so that
  // the consuming boards' out.<comp> ports are the lifted ciphertext's limbs.
  if (starts_with(tk, "MPRANGE") || starts_with(tk, "MDRANGE"))
    return 0;
  const std::string slot = crs_field_slot_from_topology_key(tk);
  if (!slot.empty() && slot[0] == 'P') {
    if (starts_with(tk, "RELIN_") || starts_with(tk, "ROTATE_")) return e.mod_count;
    if (starts_with(tk, "KS1")) return mp_tokens_from_topology_key(tk).L;
  }
  return e.limb_index;
}

// op_index -> the prime its rescale drops. ONE derivation, shared with the key
// plan (CrsPlan.h rescale_dropped_slot): the key's own _D token, else the chain's
// limb -> slot table read off the sidecar itself -- which is what makes this right
// on a HYBRID chain (a 60-bit q0 under 28-bit limbs), where "limb-0 slot index +
// mod_count" names a slot that does not exist -- else that arithmetic, kept only
// for a uniform chain whose upper limbs no entry names. The two sides used to
// derive it separately, and on ToyBoot the plan baked a drop key for Q2_60 while
// the verifier (rightly) demanded Q15_28.
inline std::map<std::uint32_t, std::uint64_t>
build_dropped_primes(const SidecarPlan &p, std::vector<std::string> *conflicts = nullptr) {
  const auto table = ::vfhe::chain_slot_table(p, conflicts, false);
  const auto btable = ::vfhe::chain_slot_table(p, nullptr, true);
  std::map<std::uint32_t, std::uint64_t> out;
  for (const auto &e : p.entries) {
    if (e.limb_index != 0 || !starts_with(e.topology_key, "RESCALE_")) continue;
    const std::uint64_t q = catalog_prime(::vfhe::rescale_dropped_slot(
        e, is_bootstrap_sub_op(e.op_index) ? btable : table));
    if (q) out[e.op_index] = q;
  }
  return out;
}

// The `part` an artifact of this entry carries. Empty for every board but one: the
// split key-switch's COMBINE is one board per ciphertext component (manifest aux
// k), both under ONE crs_id (the component is not a shape determinant). Filed at
// the same (op, limb) with the same key, the two components' artifacts used to be
// the same FILE -- the second overwrote the first -- and the plan, deduplicating by
// crs_id, planned only one of them, so a whole component's key-switch result could
// go unproved with nothing reporting it. The topology key carries the component as
// `_K<k>`; the prover records part "c<k>" from the same token.
inline std::string planned_artifact_part(const std::string &tk) {
  return mpksc_part_from_topology_key(tk);
}

// WHETHER A PLANNED BOARD'S PORT IS PUBLISHED THROUGH AN AUTOMORPHISM, and which.
//
// Two boards prove a key-switch UNPERMUTED so that one CRS serves every Galois
// element, and leave the rotation to the port: the split combine (MPKSC, its `out`
// ports) and the BSGS baby rotation's lazy QP result (BABYC, its `qp` ports). The
// element is read off the PLANNED topology key (its _G token), never the artifact's.
// A BABYC with no _G is a giant-step one: the giant-step accumulate applies that
// rotation itself, so its operand is the unrotated value.
inline bool port_is_rotated(const std::string &planned_topo, const std::string &port,
                            std::uint64_t &gal) {
  const bool combine = starts_with(planned_topo, "MPKSC") && port.rfind("out.", 0) == 0;
  const bool baby = starts_with(planned_topo, "BABYC") && port.rfind("qp.", 0) == 0;
  if (!combine && !baby) return false;
  const MpShapeTokens tok = mp_tokens_from_topology_key(planned_topo);
  if (!tok.has_gal) return false;
  gal = tok.gal;
  return true;
}

// Add one required board under `key`, deduplicated by crs_id: several sidecar rows
// can name the same board (every member of a region at one limb, a bootstrap
// buffer's repeated lines), and they are one artifact on disk -- the artifact
// filename is (op, limb, part, crs_id).
inline void add_board(VerifierPlan &vp, const PlanKey &key, PlannedBoard b) {
  if (!b.crs_id.empty()) vp.topologies_of_key[b.crs_id].insert(b.topology);
  if (!b.alt_crs_id.empty()) vp.topologies_of_key[b.alt_crs_id].insert(b.topology);
  auto &v = vp.boards[key];
  for (auto &x : v) {
    if (x.crs_id != b.crs_id) continue;
    if (x.p_int != b.p_int || x.mod_count != b.mod_count ||
        x.want_topology != b.want_topology)
      vp.inconsistencies.push_back(
          "sidecar plans board " + b.crs_id + " at " +
          (std::get<0>(key) ? "region " : "op ") + std::to_string(std::get<1>(key)) +
          " limb " + std::to_string(std::get<2>(key)) +
          " twice with different field/mod_count/topology");
    // Two rows naming one split-combine key must name one rotation: the combine's
    // crs_id no longer carries the Galois element, so the topology key is the only
    // place it is planned, and one artifact cannot satisfy two permutations.
    if (starts_with(x.topology, "MPKSC") && starts_with(b.topology, "MPKSC") &&
        mp_tokens_from_topology_key(x.topology).gal !=
            mp_tokens_from_topology_key(b.topology).gal)
      vp.inconsistencies.push_back("sidecar plans combine board " + b.crs_id +
                                   " with two different Galois elements");
    if (x.alt_crs_id.empty()) x.alt_crs_id = b.alt_crs_id;
    return;
  }
  v.push_back(std::move(b));
}

inline VerifierPlan build_verifier_plan(const SidecarPlan &p) {
  VerifierPlan vp;
  vp.dropped_prime = build_dropped_primes(p, &vp.inconsistencies);
  for (const auto &e : p.entries) {
    const std::string &tk = e.topology_key;
    const std::string slot = crs_field_slot_from_topology_key(tk);
    const bool p_slot = !slot.empty() && slot[0] == 'P';
    // Over-emitted marks: the compiler names limbs up to the chain bound; the
    // runtime proves only limb < mod_count (the prover's own guard). A P-factor
    // mark sits at mod_count by construction and is always reached.
    if (!is_bootstrap_sub_op(e.op_index) && !p_slot && e.limb_index >= e.mod_count)
      continue;

    const bool universal = e.region_crs_id == "universal";
    const bool rgn = e.region_id >= 0 && !e.region_crs_id.empty() &&
                     op_is_region_member_kind(e.op_kind);
    const std::uint32_t id = (rgn && !universal)
                                 ? static_cast<std::uint32_t>(e.region_id)
                                 : e.op_index;
    PlannedBoard b;
    b.op_index = e.op_index;
    b.mod_count = e.mod_count;
    b.topology = tk;
    b.p_int = catalog_prime(slot);
    b.region = rgn;
    if (universal && rgn) {
      b.crs_id = "universal__" + slot;
      b.want_topology = "UNIVERSAL_" + e.op_kind + "_LIMB_" +
                        std::to_string(e.limb_index) + "_" + slot;
      b.desc = "universal " + e.op_kind;
      add_board(vp, PlanKey{true, id, e.limb_index, std::string()}, std::move(b));
      continue;
    }
    if (rgn) {
      b.crs_id = slot.empty() ? std::string() : e.region_crs_id + "__" + slot;
      b.desc = "region board " + e.region_crs_id;
      add_board(vp, PlanKey{true, id, e.limb_index, std::string()}, std::move(b));
      continue;
    }
    // An entry with no derivable key (an unexpanded BOOTSTRAP_FAMILY mark, say)
    // still names a proof that must exist; its empty crs_id matches nothing, so it
    // surfaces as MISSING rather than vanishing from the plan.
    b.crs_id = crs_id_from_topology_key(tk, e.mod_count);
    b.alt_crs_id = e.maint_crs_id;
    b.desc = e.op_kind + " " + tk;
    add_board(vp, PlanKey{false, id, planned_artifact_limb(e), planned_artifact_part(tk)},
              std::move(b));

    // The rescale PRODUCING-SIDE board: one per op, in the dropped prime's field,
    // at limb mod_count. Plan-only (CrsPlan synthesizes its key, no sidecar entry),
    // so it has to be planned explicitly or its absence marks nothing.
    if (e.limb_index == 0 && starts_with(tk, "RESCALE_")) {
      PlannedBoard d;
      d.op_index = e.op_index;
      d.mod_count = e.mod_count;
      const auto it = vp.dropped_prime.find(e.op_index);
      d.p_int = it == vp.dropped_prime.end() ? 0 : it->second;
      const std::string ds = catalog_slot_of_prime(d.p_int);
      d.crs_id = ds.empty() ? std::string()
                            : make_crs_id("rescale_dropped", ds, 0, kCrsGadgetVersion);
      d.desc = "rescale drop board";
      if (d.crs_id.empty())
        vp.inconsistencies.push_back("rescale op " + std::to_string(e.op_index) +
                                     ": the sidecar does not determine the dropped"
                                     " prime, so its drop board cannot be bound");
      add_board(vp, PlanKey{false, e.op_index, e.mod_count, std::string("drop")},
                std::move(d));
    }
  }
  return vp;
}

// ---------------------------------------------------------------------------
// The key's port map, instantiated for ONE planned board
// ---------------------------------------------------------------------------
// A key's .meta records the port map of whichever dispatch last wrote it (keygen
// refreshes it on every board that reaches an existing key). For most keys every
// dispatch names its ports identically, but two axes a key is deliberately shared
// along put the INSTANCE into the port name:
//
//   * Global key identity. A multi-P digit board names its evk slice
//     `evk[<topology>]...` and a LINTRANS board its diagonals `w[<topology>]...`,
//     the topology carrying the Galois element / the step. One R1CS serves all of
//     them (the evk and the diagonals are public inputs), so the .meta names one
//     instance and every other instance of the key used to be read through that
//     name: the relin digit's evk compared against the conjugation's expectation,
//     every LINTRANS step's diagonal published under step 1282's.
//   * Component. The split combine is one board per ciphertext component under one
//     crs_id (planned_artifact_part); its t/in/out/xbits ports carry the component.
//
// Both coordinates are the PLAN's, never the prover's: the topology is the matched
// board's sidecar row, the component is the part that board was planned under. So
// the map used downstream is still "the key's layout, classes and notes" plus "the
// client's own statement of which instance this is" -- nothing the prover chose.
// The artifact's claimed layout_fnv must then equal the INSTANTIATED map's, which
// is a stronger check than comparing it with an arbitrary sibling instance's.
//
// A Global's bracketed identity is rewritten only when it names another topology
// the plan serves WITH THIS SAME KEY -- i.e. the .meta was demonstrably written by
// a sibling instance. A Global keyed by anything else (a crs_id, a shared constant)
// is left alone. A component is rewritten only when the key's map names exactly one
// component; anything ambiguous is left as recorded and fails authentication.
inline bool split_component_port(const std::string &n, std::string &pre,
                                 std::uint32_t &comp, std::string &post) {
  auto digits = [](const std::string &s) {
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
  };
  std::vector<std::string> tok;
  {
    std::size_t b = 0;
    for (;;) {
      const std::size_t e = n.find('.', b);
      tok.push_back(n.substr(b, e == std::string::npos ? std::string::npos : e - b));
      if (e == std::string::npos) break;
      b = e + 1;
    }
  }
  std::size_t ci = 0;
  if (tok.size() == 2 && digits(tok[1]) &&
      (tok[0] == "out" || tok[0] == "t" ||
       (tok[0].size() > 2 && tok[0].compare(0, 2, "in") == 0 &&
        digits(tok[0].substr(2)))))
    ci = 1;                          // out.<c>, in<j>.<c>, t.<c> (fused tensor)
  else if (tok.size() == 3 && tok[0] == "t" && digits(tok[1]) && digits(tok[2]))
    ci = 2;                                           // t.<i>.<c>
  else if (tok.size() == 3 && tok[0] == "xbits" && digits(tok[1]) && digits(tok[2]))
    ci = 1;                                           // xbits.<c>.<coeff>
  else
    return false;
  pre.clear();
  post.clear();
  for (std::size_t i = 0; i < ci; ++i) pre += tok[i] + ".";
  for (std::size_t i = ci + 1; i < tok.size(); ++i) post += "." + tok[i];
  comp = static_cast<std::uint32_t>(std::strtoul(tok[ci].c_str(), nullptr, 10));
  return true;
}

inline void instantiate_key_ports(ConnectSpec &s, const VerifierPlan &vp,
                                  const PlannedBoard &b, const std::string &part) {
  bool changed = false;
  // Global key identity.
  // Only for a single-instance board whose Globals name ONE identity: a region
  // board's `topology` is merely one member's, and a board with several distinct
  // Global identities has no single coordinate to substitute.
  const auto kt = vp.topologies_of_key.find(b.crs_id);
  std::set<std::string> gids;
  for (const auto &p : s.ports) {
    if (p.cls != PortClass::Global) continue;
    const std::size_t lb = p.name.find('['), rb = p.name.find(']');
    if (lb != std::string::npos && rb != std::string::npos && rb > lb)
      gids.insert(p.name.substr(lb + 1, rb - lb - 1));
  }
  if (!b.region && gids.size() == 1 && kt != vp.topologies_of_key.end() &&
      !b.topology.empty()) {
    for (auto &p : s.ports) {
      if (p.cls != PortClass::Global) continue;
      const std::size_t lb = p.name.find('[');
      const std::size_t rb = p.name.find(']');
      if (lb == std::string::npos || rb == std::string::npos || rb < lb) continue;
      const std::string id = p.name.substr(lb + 1, rb - lb - 1);
      if (id == b.topology || !kt->second.count(id)) continue;
      p.name = p.name.substr(0, lb + 1) + b.topology + p.name.substr(rb);
      changed = true;
    }
  }
  // Component (split combine only: the one family whose part is a component).
  if (part.size() > 1 && part[0] == 'c' && starts_with(b.topology, "MPKSC")) {
    const std::uint32_t want =
        static_cast<std::uint32_t>(std::strtoul(part.c_str() + 1, nullptr, 10));
    std::set<std::uint32_t> have;
    std::string pre, post;
    std::uint32_t c = 0;
    for (const auto &p : s.ports)
      if ((p.cls == PortClass::Boundary || p.cls == PortClass::Shared) &&
          split_component_port(p.name, pre, c, post))
        have.insert(c);
    if (have.size() == 1 && *have.begin() != want) {
      for (auto &p : s.ports)
        if ((p.cls == PortClass::Boundary || p.cls == PortClass::Shared) &&
            split_component_port(p.name, pre, c, post)) {
          p.name = pre + std::to_string(want) + post;
          changed = true;
        }
    }
  }
  // Re-derive coverage and layout_fnv (and the duplicate-name check) over the
  // instantiated names.
  if (changed) connect_finalize(s, s.primary_input_size);
}

enum class MatchKind { Ok, Undeclared, Relabelled };

struct MatchResult {
  MatchKind kind = MatchKind::Undeclared;
  PlannedBoard *board = nullptr;
  std::string want, got;  // for the report
};

// Match one artifact against the plan. Does NOT set `observed` -- the caller does,
// under its own lock -- but does refuse a board that is already observed, so the
// same planned board cannot be satisfied twice.
inline MatchResult match_artifact(VerifierPlan &vp, const ProofMeta &m) {
  MatchResult r;
  const bool rgn = m.region_id >= 0;
  const auto it = vp.boards.find(PlanKey{rgn, m.op_index, m.limb_index, m.part});
  if (it == vp.boards.end()) {
    r.kind = MatchKind::Undeclared;
    return r;
  }
  r.kind = MatchKind::Relabelled;
  r.got = m.crs_id;
  for (auto &b : it->second) {
    if (!r.want.empty()) r.want += "|";
    r.want += b.crs_id.empty() ? std::string("<no derivable key>") : b.crs_id;
  }
  for (auto &b : it->second) {
    if (b.crs_id.empty()) continue;
    if (m.crs_id != b.crs_id && (b.alt_crs_id.empty() || m.crs_id != b.alt_crs_id))
      continue;
    if (b.observed) {
      r.got = m.crs_id + " (already satisfied by another artifact)";
      return r;
    }
    if (b.p_int == 0 || m.p_int != b.p_int) {
      r.want = b.crs_id + " in field " + std::to_string(b.p_int);
      r.got = m.crs_id + " in field " + std::to_string(m.p_int);
      return r;
    }
    if (m.mod_count != b.mod_count) {
      r.want = b.crs_id + " at mod_count " + std::to_string(b.mod_count);
      r.got = m.crs_id + " at mod_count " + std::to_string(m.mod_count);
      return r;
    }
    if (!b.want_topology.empty() && m.topology_key != b.want_topology) {
      r.want = b.want_topology;
      r.got = m.topology_key;
      return r;
    }
    r.kind = MatchKind::Ok;
    r.board = &b;
    return r;
  }
  return r;
}

// ---------------------------------------------------------------------------
// The split key-switch's output automorphism, recomputed
// ---------------------------------------------------------------------------
// Lattigo's ring.AutomorphismNTTIndex (external/v-lattigo/ring/automorphism.go),
// which is what the runtime appends to the trace (relin_multip_trace.go
// captureRotateMultiP, rotate_trace.go) and hence what the pubconst MpRotIdx entry
// holds:
//
//     logNthRoot = bits.Len64(NthRoot-1) - 1
//     tmp1       = 2*BitReverse64(i, logNthRoot) + 1
//     tmp2       = ((GalEl*tmp1 & (NthRoot-1)) - 1) >> 1
//     index[i]   = BitReverse64(tmp2, logNthRoot)
//
// with NthRoot = 2N for the standard (non-conjugate-invariant) CKKS ring. Returns
// empty for an N that is not a power of two or an even Galois element (which is not
// an automorphism of Z[X]/(X^N+1)).
inline std::uint64_t bit_reverse(std::uint64_t v, unsigned bits) {
  std::uint64_t r = 0;
  for (unsigned i = 0; i < bits; ++i) {
    r = (r << 1) | (v & 1u);
    v >>= 1;
  }
  return r;
}

inline std::vector<std::uint64_t> lattigo_automorphism_ntt_index(std::uint64_t N,
                                                                 std::uint64_t gal) {
  std::vector<std::uint64_t> idx;
  if (N < 2 || (N & (N - 1)) != 0 || (gal & 1u) == 0) return idx;
  const std::uint64_t nth = 2 * N;
  const std::uint64_t mask = nth - 1;
  unsigned log_nth = 0;  // bits.Len64(nth-1) - 1 == log2(N)
  for (std::uint64_t t = nth - 1; t; t >>= 1) ++log_nth;
  log_nth -= 1;
  idx.resize(N);
  for (std::uint64_t i = 0; i < N; ++i) {
    const std::uint64_t t1 = 2 * bit_reverse(i, log_nth) + 1;
    const std::uint64_t t2 = (((gal * t1) & mask) - 1) >> 1;
    idx[i] = bit_reverse(t2, log_nth);
  }
  return idx;
}

inline bool is_permutation_of_n(const std::vector<std::uint64_t> &v) {
  std::vector<bool> seen(v.size(), false);
  for (std::uint64_t x : v) {
    if (x >= v.size() || seen[x]) return false;
    seen[x] = true;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Statement canonicity
// ---------------------------------------------------------------------------
// Every catalog prime is < 2^64, so a canonical element is (lo < p, hi == 0). A
// non-canonical encoding is not a different number to the SNARK -- the verifier's
// field arithmetic reduces it (or, for a 64-bit field, overflows on it) -- but it IS
// a different number to every net comparison, which is a memcmp over (lo, hi). A
// statement whose verified meaning and compared meaning can differ is exactly the
// gap composition must not have. Returns the first offending element index, or -1.
inline long first_noncanonical(const std::vector<std::uint64_t> &lohi,
                               std::uint64_t p_int) {
  if (p_int == 0) return lohi.empty() ? -1 : 0;
  for (std::size_t i = 0; i + 1 < lohi.size(); i += 2)
    if (lohi[i + 1] != 0 || lohi[i] >= p_int) return static_cast<long>(i / 2);
  return -1;
}

}  // namespace verifier
}  // namespace vfhe

#endif
