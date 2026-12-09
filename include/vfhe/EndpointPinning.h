// EndpointPinning -- the verifier's ENDPOINT half, shared by every tool that renders
// a composition verdict.
//
// `verify` (tools/vfhe_verify_tool.cpp) and the keyless composition check
// (tools/chain_stmt_check.cpp) must reach the same answer about the same statements:
// which nets are endpoints, which of those are settled by derivation from the prime
// chain, which are region-internal or discarded limbs, and which the client's
// expectation file pins. Two copies of that logic drift, and a drift here is the worst
// kind -- a check the composition tool reports as clean that `verify` would reject, or
// the reverse. So the rules live here, once, and both tools call them.
//
// Nothing in here trusts the prover: every map is built from the SIDECAR (the
// compiler's and the setup probe's output) or recomputed from the prime chain, and the
// only prover-supplied input is the statement being checked.

#ifndef VFHE_ENDPOINT_PINNING_H
#define VFHE_ENDPOINT_PINNING_H

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include <vector>

#include "vfhe/ChainVerifier.h"
#include "vfhe/ExpectFile.h"
#include "vfhe/PrimeCatalogGenerated.h"
#include "vfhe/ProofArtifact.h"
#include "vfhe/SidecarPlan.h"

namespace vfhe {
namespace verifier {

// Modular inverse via extended Euclid. Returns 0 when `a` is not invertible mod `m`
// (for a prime modulus: a == 0), so callers treat 0 as "no answer".
inline std::uint64_t mod_inv_u64(std::uint64_t a, std::uint64_t m) {
  if (m <= 1) return 0;
  a %= m;
  if (a == 0) return 0;
  std::int64_t t = 0, newt = 1;
  std::int64_t r = static_cast<std::int64_t>(m), newr = static_cast<std::int64_t>(a);
  while (newr != 0) {
    const std::int64_t q = r / newr;
    std::int64_t tmp = t - q * newt;
    t = newt; newt = tmp;
    tmp = r - q * newr;
    r = newr; newr = tmp;
  }
  if (r > 1) return 0;
  if (t < 0) t += static_cast<std::int64_t>(m);
  return static_cast<std::uint64_t>(t);
}

// "RESCALE_LIMB_0_Q14_28" -> "Q14_28"
inline std::string slot_of_topology_key(const std::string &k) {
  static const std::string tok = "_LIMB_";
  std::size_t i = k.find(tok);
  if (i == std::string::npos) return {};
  i += tok.size();
  const std::size_t j = k.find('_', i);  // skip the limb number
  if (j == std::string::npos) return {};
  return k.substr(j + 1);
}

inline std::uint64_t prime_of_slot(const std::string &id) {
  for (const auto &sl : ::vfhe::kPrimeCatalog)
    if (sl.id == id) return sl.value;
  return 0;
}

// op_index -> the special prime P its key-switch divides by, from the sidecar's
// P-FACTOR mark: the program's RELIN_/ROTATE_ ("..._LIMB_<mod_count>_P0_28") and the
// bootstrap's single-special-prime KS1 ("KS1_..._LIMB_<L>_P1_61"). KS1 used to be
// missing here, so its `invp` could not be recomputed and stayed an UNDERIVED --
// i.e. unpinned -- constant: a free divide-by-P multiplier on ModUp's own
// dense->sparse key-switch.
inline std::map<std::uint32_t, std::uint64_t>
build_special_primes(const ::vfhe::SidecarPlan &p) {
  std::map<std::uint32_t, std::uint64_t> out;
  for (const auto &e : p.entries) {
    if (e.op_kind != "relin" && e.op_kind != "rotate" && e.op_kind != "ks1") continue;
    const std::string slot = slot_of_topology_key(e.topology_key);
    if (slot.empty() || slot[0] != 'P') continue;
    if (const std::uint64_t q = prime_of_slot(slot)) out[e.op_index] = q;
  }
  return out;
}

// Region-internal results: a region member's result that a sibling member of the
// same board consumes is aliased onto that operand INSIDE the board (see
// vfhe_verify_tool.cpp for the full argument), so it is bound by the R1CS, not by
// agreement, and is not an endpoint the client could or should pin.
inline std::set<std::uint32_t>
build_region_internal(const ::vfhe::SidecarPlan &p) {
  std::map<std::pair<std::int64_t, std::int32_t>, std::uint32_t> member_op;
  for (const auto &e : p.entries)
    if (e.region_id >= 0 && e.region_member_index >= 0)
      member_op[{e.region_id, e.region_member_index}] = e.op_index;

  std::set<std::uint32_t> out;
  for (const auto &e : p.entries) {
    if (e.region_id < 0 || e.region_member_src.empty()) continue;
    const std::string &s = e.region_member_src;
    for (std::size_t i = 0; i < s.size();) {
      const std::size_t d = s.find('.', i);
      const std::string tok = s.substr(i, d == std::string::npos ? d : d - i);
      i = d == std::string::npos ? s.size() : d + 1;
      if (tok.empty() || !std::isdigit(static_cast<unsigned char>(tok[0])))
        continue;  // "x" = the operand enters the region from outside
      const auto it = member_op.find(
          {e.region_id, static_cast<std::int32_t>(std::stol(tok))});
      if (it != member_op.end()) out.insert(it->second);
    }
  }
  return out;
}

// Producer op -> the limbs some declared consumer plans a proof for. A consumed
// value's limb outside that set is DISCARDED (a modswitch keeps only the low limbs):
// no proof reads it, so it carries nothing forward and needs no pin. Built from the
// sidecar, so a prover cannot widen it.
inline std::map<std::uint32_t, std::set<std::uint32_t>>
build_consumed_limbs(const ::vfhe::SidecarPlan &p) {
  std::map<std::uint32_t, std::set<std::uint32_t>> planned, out;
  for (const auto &e : p.entries) planned[e.op_index].insert(e.limb_index);
  for (const auto &c : p.chain_edges) {
    auto &dst = out[c.producer_op_index];
    const auto it = planned.find(c.consumer_op_index);
    if (it == planned.end()) continue;
    for (std::uint32_t l : it->second)
      if (c.limb_count == 0 || l < c.limb_count) dst.insert(l);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Derived constants: recomputed from the prime chain, not pinned
// ---------------------------------------------------------------------------
// invq / qlast (a rescale's dropped prime) and invp (a key-switch's special prime)
// are pure functions of the chain and the op's position in it. See
// vfhe_verify_tool.cpp for why each is a total break when left free.
struct DerivedConstants {
  std::map<std::uint32_t, std::uint64_t> dropped_prime;  // op -> q_last
  std::map<std::uint32_t, std::uint64_t> special_prime;  // op -> P
  std::size_t checked = 0, mismatch = 0, underived = 0;
  std::set<std::string> recomputed_nets;  // endpoint nets settled by derivation
};

// Check every derived Constant port of one artifact. Returns false on a mismatch
// (the proof is of the wrong operation). `negtest` claims a different prime, the
// substitution this exists to catch (HECATE_VFHE_CONST_NEGTEST).
inline bool check_derived_constants(const ::vfhe::ProofMeta &m,
                                    const std::vector<std::uint64_t> &lohi,
                                    DerivedConstants &dc, std::ostream &err,
                                    bool negtest = false) {
  if (!m.ports.valid) return true;
  bool ok = true;
  for (const auto &port : m.ports.ports) {
    const bool is_invq = port.name == "invq";
    const bool is_qlast = port.name.size() >= 5 &&
                          port.name.compare(port.name.size() - 5, 5, "qlast") == 0;
    const bool is_invp = port.name == "invp";
    if (!is_invq && !is_qlast && !is_invp) continue;
    if (port.cls != ::vfhe::PortClass::Constant || port.length != 1) continue;
    if (port.offset + 1 > m.statement_size) continue;
    const std::uint32_t owner =
        m.region_id >= 0 ? static_cast<std::uint32_t>(m.region_id) : m.op_index;
    const std::string net = "k" + std::to_string(owner) + ":" + port.name + "@" +
                            std::to_string(m.limb_index);
    const auto &src = is_invp ? dc.special_prime : dc.dropped_prime;
    const auto dit = src.find(m.op_index);
    if (dit == src.end() || m.p_int == 0) {
      ++dc.underived;
      err << "  [UNDERIVED] " << net << " -- no "
          << (is_invp ? "special" : "dropped") << " prime for op " << m.op_index
          << "; this constant stays unpinned\n";
      continue;
    }
    const std::uint64_t chain_prime = negtest ? dit->second + 2u : dit->second;
    const std::uint64_t resid = chain_prime % m.p_int;
    const std::uint64_t want =
        (is_invq || is_invp) ? mod_inv_u64(resid, m.p_int) : resid;
    const std::uint64_t got = lohi[2 * port.offset];
    if (want != 0 && got == want && lohi[2 * port.offset + 1] == 0) {
      ++dc.checked;
      dc.recomputed_nets.insert(net);
      continue;
    }
    ++dc.mismatch;
    ok = false;
    err << "  [CONSTANT] " << net << " -- proof says " << got
        << ", the prime chain says " << want << " ("
        << (is_invp ? "special" : "dropped") << " prime " << chain_prime << " mod "
        << m.p_int << ")\n";
  }
  return ok;
}

// ---------------------------------------------------------------------------
// Endpoint pinning against the client's expectation file
// ---------------------------------------------------------------------------
struct EndpointPinReport {
  std::size_t endpoints = 0;
  std::size_t matched = 0, mismatched = 0, unpinned = 0, recomputed = 0,
              internal = 0, discarded = 0, bound_pinned = 0, unknown = 0;
  // Counts by endpoint kind of the UNPINNED set, for a quick read.
  std::size_t unpinned_inputs = 0, unpinned_outputs = 0, unpinned_constants = 0;
  // The nets themselves, for a caller that wants to attribute them.
  std::vector<std::string> unpinned_nets, mismatched_nets, unknown_nets;
  bool ok() const {
    return mismatched == 0 && unpinned == 0 && unknown == 0 && endpoints != 0;
  }
};

inline const char *endpoint_kind_name(::vfhe::ChainVerifier::EndpointKind k) {
  switch (k) {
    case ::vfhe::ChainVerifier::EndpointKind::Input:    return "input to";
    case ::vfhe::ChainVerifier::EndpointKind::Output:   return "output of";
    case ::vfhe::ChainVerifier::EndpointKind::Constant: return "plaintext constant of";
  }
  return "?";
}

// THE ENDPOINT VERDICT. Every endpoint must be settled by exactly one of:
//   recomputed      derived from the prime chain (DerivedConstants)
//   region-internal aliased onto a sibling member's operand inside its board
//   discarded       a limb of a consumed value no consumer reads
//   pinned          equal to the client's record for that net
// and every record in the file must name a net some proof presents (an endpoint,
// or a bound net whose members all equal it). `max_list` caps the per-net lines.
inline EndpointPinReport pin_endpoints(
    const ::vfhe::ChainVerifier &chain,
    const std::vector<::vfhe::ChainVerifier::Endpoint> &eps,
    const std::map<std::string, ::vfhe::Expectation> &expect,
    const std::set<std::string> &recomputed_nets,
    const std::set<std::uint32_t> &region_internal,
    const std::map<std::uint32_t, std::set<std::uint32_t>> &consumed_limbs,
    std::ostream &out, const std::string &expect_path, std::size_t max_list = ~0ull) {
  EndpointPinReport r;
  r.endpoints = eps.size();
  std::size_t listed = 0;
  auto note = [&](const std::string &s) {
    if (listed++ < max_list) out << s;
    else if (listed == max_list + 1) out << "  ... further lines suppressed\n";
  };
  for (const auto &e : eps) {
    if (recomputed_nets.count(e.net)) { ++r.recomputed; continue; }
    const auto it = expect.find(e.net);
    if (it == expect.end() &&
        e.kind == ::vfhe::ChainVerifier::EndpointKind::Output &&
        e.net.rfind("v" + std::to_string(e.op) + ".", 0) == 0 &&
        region_internal.count(e.op)) {
      ++r.internal;
      continue;
    }
    if (it == expect.end()) {
      if (e.kind == ::vfhe::ChainVerifier::EndpointKind::Output) {
        const auto at = e.net.rfind('@');
        const auto cl = consumed_limbs.find(e.op);
        if (at != std::string::npos && cl != consumed_limbs.end() &&
            !cl->second.empty() &&
            !cl->second.count(static_cast<std::uint32_t>(
                std::strtoul(e.net.c_str() + at + 1, nullptr, 10)))) {
          ++r.discarded;
          note("  [DISCARDED] " + e.net + " (output of op" + std::to_string(e.op) +
               "; no planned consumer reads this limb)\n");
          continue;
        }
      }
      ++r.unpinned;
      switch (e.kind) {
        case ::vfhe::ChainVerifier::EndpointKind::Input:    ++r.unpinned_inputs; break;
        case ::vfhe::ChainVerifier::EndpointKind::Output:   ++r.unpinned_outputs; break;
        case ::vfhe::ChainVerifier::EndpointKind::Constant: ++r.unpinned_constants; break;
      }
      r.unpinned_nets.push_back(e.net);
      note("  [UNPINNED] " + e.net + " (" + endpoint_kind_name(e.kind) + " op" +
           std::to_string(e.op) + ") -- not in " + expect_path + "\n");
      continue;
    }
    if (e.vals && *e.vals == it->second.vals) { ++r.matched; continue; }
    ++r.mismatched;
    r.mismatched_nets.push_back(e.net);
    note("  [MISMATCH] " + e.net + " (" + endpoint_kind_name(e.kind) + " op" +
         std::to_string(e.op) + ") -- server's value differs from yours\n");
  }
  std::set<std::string> ep_names;
  for (const auto &e : eps) ep_names.insert(e.net);
  for (const auto &kv : expect) {
    if (ep_names.count(kv.first)) continue;
    const ::vfhe::ChainVerifier::NetView nv = chain.net(kv.first);
    if (!nv.found) {
      ++r.unknown;
      r.unknown_nets.push_back(kv.first);
      note("  [UNKNOWN] " + kv.first + " -- expected, but no proof presents that net\n");
      continue;
    }
    if (!nv.conflict && nv.vals && *nv.vals == kv.second.vals) {
      ++r.bound_pinned;
      continue;
    }
    ++r.mismatched;
    r.mismatched_nets.push_back(kv.first);
    note("  [MISMATCH] " + kv.first + " (bound net, " + std::to_string(nv.members) +
         " member(s), op" + std::to_string(nv.owner) + ") -- " +
         (nv.conflict ? "its members disagree among themselves"
                      : "the proofs' value differs from yours") +
         "\n");
  }
  return r;
}

inline void print_endpoint_report(std::ostream &out, const EndpointPinReport &r) {
  out << "  pinned          : " << r.matched << " / " << r.endpoints << "\n"
      << "  pinned (bound)  : " << r.bound_pinned
      << "   (a record for a net several proofs share, e.g. a consumed program"
         " result)\n"
      << "  recomputed      : " << r.recomputed
      << "   (derived from the prime chain; no expectation needed)\n"
      << "  region-internal : " << r.internal
      << "   (aliased onto a sibling member's operand by the board)\n"
      << "  discarded limbs : " << r.discarded
      << "   (limbs of a consumed value no consumer reads, e.g. above a"
         " modswitch)\n"
      << "  MISMATCHED      : " << r.mismatched << "\n"
      << "  unpinned        : " << r.unpinned << "   (" << r.unpinned_inputs
      << " input, " << r.unpinned_outputs << " output, " << r.unpinned_constants
      << " constant)\n"
      << "  unknown in file : " << r.unknown << "\n";
}

}  // namespace verifier
}  // namespace vfhe

#endif
