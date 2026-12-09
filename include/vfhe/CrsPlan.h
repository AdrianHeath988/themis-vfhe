// The deduplicated manifest of distinct CRS keys a compiled program needs: one CrsEntry
// per DISTINCT constraint system, keyed by a compile-time crs_id.
//
// crs_id is the COMPILE-TIME identity; the runtime FNV(cs) is the realized integrity
// hash, recorded per crs_id at generation and recomputed on the materialized R1CS at
// prove time. That comparison is what makes "crs_id determines the CRS" a CHECKED
// invariant rather than an assumption. The gadget version is part of every crs_id, so a
// gadget change invalidates stale keys instead of silently loading a mismatched one.
//
// ONE DERIVATION of crs_id from a topology_key. The generator plans a key, the prover
// independently resolves the same key from the topology_key it was handed, and `verify`
// addresses it by name on disk -- two derivations would be two chances to disagree, and
// a disagreement here does not fail loudly: it looks like a missing key, or worse a
// present one. The bootstrap families live here for the same reason; without them those
// boards resolve through the runtime FNV cache, are written with an `unplanned_` crs_id,
// and are unverifiable.
//
// mod_count is deliberately NOT folded into a crs_id: every level-dependent op is
// blueprinted, so one key covers a range of levels. What does enter, for the key-switch
// family, is the blueprint BUCKET -- and only when the ladder has more than one rung, so
// a K=1 program (or a process never handed a ladder) keeps minting byte-identical
// crs_ids and a still-valid CRS cache.
//
// BOOTSTRAP SUB-OPS. One MLIR op expands into thousands of proofs that cannot all be
// attributed to it: a net is v<op>.<comp>@<limb>, so two rotations both publishing out.0
// at limb 3 would land on one net and conflict on a completely honest run. Each
// sub-proof takes an index from a band above anything the compiler emits, keyed on the
// DUMP BUFFER -- not the line, because a split key-switch writes d digit lines, ctOut
// combine lines and a range line against ONE buffer and those boards chain to each other
// (the digit publishes t.<di>.<k>, the combine consumes t.<i>.<comp>, and a `t` net is
// keyed on its owner), so per-line numbering dissolved every partial net into unpinnable
// endpoints. And on the line's POSITION, not a hash of its shape, because two proofs can
// legitimately share a topology key and a limb -- the same rotation shape at the same
// prime on different data. Stated plainly: for these proofs op_index no longer names an
// MLIR operation, and the sidecar is the only thing that says what one is.
//
// VARIANTS carry what changes an R1CS beyond (op-kind, field slot): rotate's OFFSET (two
// rotates by different amounts are distinct keys; the sign is a leading 'm' so the
// crs_id stays filename-safe); modup's component plus producing/consuming, since V[0]'s
// `a >= q0>>1` and V[1]'s strict `a > q0>>1` are different baked constants; permaccum's
// BSGS step and giant-step count; the multi-P shape tokens (L, nP, d|nComp).
//
// Three families COLLAPSED once their determinant stopped being baked. lintrans now keys
// on the baby-step count alone -- the DFT diagonals used to be constraint coefficients,
// making every (matrix step, giant step) its own key, 804 of them at N=2^16, and are now
// a public input pinned by digest. The Galois element left the split key-switch boards
// (MPKSD never baked it; MPKSC now proves the unpermuted form and the permutation moves
// to the out PORT), taking 2636 keys at N=2^16 down to the ~510 distinct boards that
// actually exist; the MONOLITHIC MPKS keeps the token because it genuinely bakes it,
// hence exact-prefix tests rather than a blanket drop.
//
// Two had to be SPLIT for the opposite reason. MPKSD carries the digit index because Bd
// -- bits of the product of the Q primes that digit decomposes over -- really does
// differ per digit (the last group is short); omitting it pointed d different R1CS at
// one crs_id, so the first digit minted the key and every later one aborted on the fnv
// check. The big-field range closers are split per board shape for the same reason: a
// key-switch runs d+1 of them at different B under what used to be one MPRANGE key.
//
// KS1 is its own family rather than a "RELIN" key: same circuit as a circuit-family
// relin, but it runs at the FHE parameters' ring degree instead of the catalog's, and
// psi is the 2N-th root -- two boards at the same L and different N are different
// constraint systems that must not share a crs_id.

#ifndef VFHE_CRS_PLAN_H
#define VFHE_CRS_PLAN_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

#include "vfhe/MaintenanceKeys.h"
#include "vfhe/PrimeCatalogGenerated.h"
#include "vfhe/SidecarPlan.h"

namespace vfhe {

inline constexpr std::uint32_t kCrsGadgetVersion = 1;

inline constexpr std::uint32_t kBootstrapSubOpBase = 1u << 24;

inline std::uint32_t bootstrap_sub_op(std::size_t buffer_index) {
  return kBootstrapSubOpBase + static_cast<std::uint32_t>(buffer_index);
}

struct CrsEntry {
  std::string crs_id;
  std::string op_kind;
  std::string field_slot;
  std::uint32_t mod_count = 0;
  std::uint32_t gadget_version = kCrsGadgetVersion;
  std::vector<std::string> topology_keys;
  std::uint64_t fnv_cs = 0;
  std::uint64_t constraint_count = 0;
};

struct CrsPlan {
  std::vector<CrsEntry> entries;
  std::unordered_map<std::string, std::size_t> by_crs_id;
  std::unordered_map<std::string, std::size_t> by_topology_key;

  void rebuild_index() {
    by_crs_id.clear();
    by_topology_key.clear();
    for (std::size_t i = 0; i < entries.size(); ++i) {
      by_crs_id[entries[i].crs_id] = i;
      for (const auto &tk : entries[i].topology_keys)
        by_topology_key.emplace(tk, i);
    }
  }
  CrsEntry *find_by_crs_id(const std::string &id) {
    auto it = by_crs_id.find(id);
    return it == by_crs_id.end() ? nullptr : &entries[it->second];
  }
  const CrsEntry *find_by_topology_key(const std::string &tk) const {
    auto it = by_topology_key.find(tk);
    return it == by_topology_key.end() ? nullptr : &entries[it->second];
  }
};

inline std::string crs_field_slot_from_topology_key(const std::string &tk) {
  std::size_t lpos = tk.rfind("_LIMB_");
  if (lpos == std::string::npos) return std::string();
  std::size_t scan = lpos + 6;
  while (scan < tk.size() && tk[scan] != '_') ++scan;
  if (scan >= tk.size()) return std::string();
  return tk.substr(scan + 1);
}

inline std::string make_rotate_offset_token(std::int64_t offset) {
  return offset < 0 ? ("m" + std::to_string(-offset)) : std::to_string(offset);
}
inline bool rotate_offset_from_topology_key(const std::string &tk,
                                            std::int64_t &out) {
  const std::size_t p0 = tk.find("OFF");
  if (p0 == std::string::npos) return false;
  std::size_t p = p0 + 3;
  const bool neg = p < tk.size() && tk[p] == 'm';
  if (neg) ++p;
  const long long v = std::strtoll(tk.c_str() + p, nullptr, 10);
  out = neg ? -static_cast<std::int64_t>(v) : static_cast<std::int64_t>(v);
  return true;
}
inline std::string crs_rotate_variant_from_topology_key(const std::string &tk) {
  std::int64_t off = 0;
  if (!rotate_offset_from_topology_key(tk, off)) return std::string();
  return "off" + make_rotate_offset_token(off);
}

inline bool crs_shape_depends_on_mod_count(const std::string &op_kind) {
  (void)op_kind;
  return false;
}

inline std::uint32_t crs_blueprint_cap(const std::string &op_kind,
                                       std::uint32_t mod_count) {
  if (!op_is_blueprint_bucketed(op_kind)) return 0;
  const std::vector<std::uint32_t> caps = maintenance_key_caps();
  if (caps.size() <= 1u) return 0;
  return maintenance_cap_for(mod_count, caps);
}

inline std::string make_crs_id(const std::string &op_kind,
                               const std::string &field_slot,
                               std::uint32_t mod_count,
                               std::uint32_t gadget_version,
                               const std::string &variant = "") {
  std::string id = op_kind + "__" + field_slot;
  if (crs_shape_depends_on_mod_count(op_kind))
    id += "__L" + std::to_string(mod_count);
  if (const std::uint32_t cap = crs_blueprint_cap(op_kind, mod_count))
    id += "__B" + std::to_string(cap);
  if (!variant.empty()) id += "__" + variant;
  id += "__g" + std::to_string(gadget_version);
  return id;
}

// The RnsDigitBinding width a rescale needs is fixed by the DROPPED prime: the
// binding recomposes that prime's residue from `u_bits` bits, and its wrap is a
// free Boolean, so the width alone bounds the integer recomposed there. Too
// narrow and the honest value does not fit (the board is unsatisfiable however
// exact the trace is); too wide and the bound the soundness claim rests on is
// loosened by the excess. So it is bitlen(q_last), and it belongs in the crs id.
inline std::uint64_t catalog_prime_for_slot(const std::string &slot) {
  for (std::size_t i = 0; i < ::vfhe::kPrimeCatalogSize; ++i)
    if (::vfhe::kPrimeCatalog[i].id == slot) return ::vfhe::kPrimeCatalog[i].value;
  return 0;
}
// The ciphertext COMPONENT count a fixed-layout board must be built at, from the
// topology key's _C token; `dflt` when absent, which is every ordinary
// ciphertext. Searched in the HEAD only (before _LIMB_), so the trailing catalog
// slot can never be mistaken for the token.
inline std::size_t linop_ct_size_from_topology_key(const std::string &tk,
                                                   std::size_t dflt) {
  const std::size_t end = tk.find("_LIMB_");
  const std::string head =
      tk.substr(0, end == std::string::npos ? tk.size() : end);
  const std::size_t p = head.find("_C");
  if (p == std::string::npos) return dflt;
  const char *c = head.c_str() + p + 2;
  if (*c < '0' || *c > '9') return dflt;
  const unsigned long long v = std::strtoull(c, nullptr, 10);
  return v != 0ull ? static_cast<std::size_t>(v) : dflt;
}

inline std::uint32_t rns_binding_u_bits(std::uint64_t q) {
  return q > 1 ? static_cast<std::uint32_t>(64 - __builtin_clzll(q - 1)) : 1u;
}

// The rescale topology key's dropped-prime token: "_D<slot>" with the slot id's
// '_' spelled 'x' so the token stays one '_'-delimited field ("Q41_56" ->
// "_DQ41x56"). Emitted before _LIMB_ by the compiler (MarkVFHETraces) and the
// bootstrap capture (flushRescale).
inline std::string rescale_drop_token(const std::string &slot) {
  std::string t = slot;
  for (char &c : t)
    if (c == '_') c = 'x';
  return "_D" + t;
}

// The dropped prime's catalog slot named by a RESCALE_ topology key, or "" for a
// key without the token (uniform-chain keys minted before it existed).
inline std::string rescale_dropped_slot_from_topology_key(const std::string &tk) {
  if (tk.rfind("RESCALE", 0) != 0) return std::string();
  const std::size_t end = tk.find("_LIMB_");
  const std::string head = tk.substr(0, end == std::string::npos ? tk.size() : end);
  const std::size_t p = head.find("_D");
  if (p == std::string::npos) return std::string();
  std::size_t e = p + 2;
  while (e < head.size() && head[e] != '_') ++e;
  std::string slot = head.substr(p + 2, e - (p + 2));
  for (char &c : slot)
    if (c == 'x') c = '_';
  return slot;
}

// "Q14_28" -> (14, 28).
inline bool parse_q_slot_id(const std::string &s, unsigned &idx, unsigned &bits) {
  if (s.size() < 4 || s[0] != 'Q') return false;
  const std::size_t u = s.find('_');
  if (u == std::string::npos || u < 2 || u + 1 >= s.size()) return false;
  for (std::size_t i = 1; i < u; ++i)
    if (s[i] < '0' || s[i] > '9') return false;
  for (std::size_t i = u + 1; i < s.size(); ++i)
    if (s[i] < '0' || s[i] > '9') return false;
  idx = static_cast<unsigned>(std::strtoul(s.c_str() + 1, nullptr, 10));
  bits = static_cast<unsigned>(std::strtoul(s.c_str() + u + 1, nullptr, 10));
  return true;
}

inline std::string crs_bootstrap_variant(const std::string &tk) {
  auto after = [&](const char *pat) -> std::string {
    const std::size_t p = tk.find(pat);
    if (p == std::string::npos) return std::string();
    std::size_t s = p + std::strlen(pat), e = s;
    while (e < tk.size() && tk[e] != '_') ++e;
    return tk.substr(s, e - s);
  };
  if (tk.rfind("MODUP", 0) == 0) {
    const std::string comp = after("_C");
    const bool prod = tk.find("_PROD_") != std::string::npos;
    return std::string(prod ? "prod" : "cons") + "c" + (comp.empty() ? "0" : comp);
  }
  if (tk.rfind("LINTRANS", 0) == 0) return "k" + after("_N");
  if (tk.rfind("PERMACC", 0) == 0)
    return "s" + after("_STEP") + "g" + after("_N");
  if (tk.rfind("BABYC", 0) == 0) {
    std::string v = "L" + after("_L") + "p" + after("_P") + "d" + after("_D");
    const std::string c = after("_C");
    if (!c.empty()) v += "c" + c;
    // _A1: the GIANT-step form of component 0 -- out = SUM partial + c_in with a
    // UNIT coefficient on every factor (the accumulate operand KS(tmp1) + tmp0),
    // against the baby form's P*c0 on the Q factors only. Different R1CS.
    const std::string a = after("_A");
    if (!a.empty()) v += "a" + a;
    return v;
  }
  if (tk.rfind("KS1", 0) == 0) {
    std::string v = "L" + after("_L") + "n" + after("_N");
    const std::string p = after("_P");
    if (!p.empty()) v += "p" + p;
    return v;
  }
  if (tk.rfind("MPKS", 0) == 0 || tk.rfind("MPRANGE", 0) == 0 ||
      tk.rfind("MDP", 0) == 0 || tk.rfind("MDRANGE", 0) == 0) {
    std::string v = "L" + after("_L") + "p" + after("_P");
    const std::string d = after("_D"), c = after("_C"), g = after("_G"),
                      i = after("_I");
    if (!d.empty()) v += "d" + d;
    if (!c.empty()) v += "c" + c;
    if (!i.empty()) v += "i" + i;
    // _W: this digit's board is sized from ModUp's true digit bound rather than
    // its group product, which makes it a different R1CS -- so a different key.
    // Absent on every group-bounded digit, whose id is therefore unchanged.
    const std::string w = after("_W");
    if (!w.empty()) v += "w" + w;
    // _T1: a PROGRAM relinearization fused onto its multiply (mp_fused_tensor).
    // Same constraints as the bootstrap's split boards of that shape, but its
    // operands are the multiply's own tensor (`t.<c>`) rather than an upstream
    // op's value (`in0`/`in1`), i.e. a different PORT MAP -- and a key's port map
    // is part of the key.
    const std::string t = after("_T");
    if (!t.empty()) v += "t" + t;
    const bool split = tk.rfind("MPKSD", 0) == 0 || tk.rfind("MPKSC", 0) == 0 ||
                       tk.rfind("MPRANGE", 0) == 0 || tk.rfind("MDRANGE", 0) == 0;
    if (!g.empty() && !split) v += "g" + g;
    return v;
  }
  // RESCALE / RSDROP carry the dropped prime's width as _U<bits>. Two rescales
  // that drop primes of different widths are DIFFERENT R1CS (the binding's bit
  // array is that wide) and must not share a key. Absent -- legacy keys, and the
  // uniform 28-bit chains where every dropped prime has the same width -- the
  // variant is empty, i.e. exactly the id these keys already have.
  //
  // _D<slot> (the slot id with '_' spelled 'x', e.g. _DQ41x56) names the dropped
  // prime ITSELF. The kept-limb board now BAKES q_last -- its centering threshold
  // and the bits < q_last range are comparator constants -- so two rescales that
  // drop different primes of one width are different R1CS too. The token is also
  // the only trace-free source of q_last: crs_only used to guess it from the
  // 28-bit chain (chain_digit_prime), which on the bootstrap chain names a 28-bit
  // prime where the real drop is a 56/60-bit stage prime -- same crs_id, different
  // constraint system, "fnv mismatch" at prove time.
  if (tk.rfind("RESCALE", 0) == 0 || tk.rfind("RSDROP", 0) == 0) {
    const std::string u = after("_U");
    std::string v = u.empty() ? std::string() : ("u" + u);
    const std::string d = after("_D");
    if (!d.empty()) v += "d" + d;
    return v;
  }
  // ADD/SUB carry the ciphertext COMPONENT count as _C<n> when it is not the
  // ordinary 2. The board's width IS that count, so a 3-component add and a
  // 2-component one are different R1CS and must not share a key -- sharing it
  // leaves the third polynomial out of the statement entirely.
  if (tk.rfind("ADD_", 0) == 0 || tk.rfind("SUB_", 0) == 0 ||
      tk.rfind("PMUL_", 0) == 0 || tk.rfind("PADD_", 0) == 0) {
    const std::string c = after("_C");
    return c.empty() ? std::string() : ("c" + c);
  }
  return std::string();
}

struct MpShapeTokens {
  std::uint32_t L = 0, nP = 0, k = 0;
  std::uint64_t gal = 0;
  bool has_gal = false;
  // ModUp's digit bound (_W). A real key-switch decomposes, so digit di is
  // bounded by its group's prime product and the board sizes its range proof
  // from that; the bootstrap ModUp switch does not decompose -- every digit is
  // the same centered q0 lift times a scalar -- so that bound is simply false
  // for it. Present only on the digits whose group cannot hold the true bound.
  std::uint64_t digit_bound = 0;
  bool complete() const { return L != 0 && nP != 0 && k != 0; }
  std::string variant() const {
    return has_gal ? "g" + std::to_string(gal) : std::string();
  }
};

inline MpShapeTokens mp_tokens_from_topology_key(const std::string &tk) {
  MpShapeTokens t;
  const std::size_t end = tk.find("_LIMB_");
  const std::string head = tk.substr(0, end == std::string::npos ? tk.size() : end);
  auto tok = [&](char c, std::uint64_t &out) -> bool {
    const std::string pat = std::string("_") + c;
    for (std::size_t p = head.find(pat); p != std::string::npos;
         p = head.find(pat, p + 1)) {
      const char *s = head.c_str() + p + 2;
      if (*s < '0' || *s > '9') continue;
      out = std::strtoull(s, nullptr, 10);
      return true;
    }
    return false;
  };
  std::uint64_t v = 0;
  if (tok('L', v)) t.L = static_cast<std::uint32_t>(v);
  if (tok('P', v)) t.nP = static_cast<std::uint32_t>(v);
  if (tok('D', v) || tok('C', v)) t.k = static_cast<std::uint32_t>(v);
  if (tok('G', v)) { t.gal = v; t.has_gal = true; }
  if (tok('W', v)) t.digit_bound = v;
  return t;
}

// A split key-switch board that is a PROGRAM relinearization fused onto its
// multiply ("_T1" in the topology key's shape head). The single-special-prime relin
// board reads the multiply's size-3 tensor straight off the `t` ports
// (KsIn::FusedTensor); the multi-P split does the same: the combine's additive
// input is `t.<comp>` (c0, c1 of the tensor) and the diagonal digit board's
// switched polynomial is `t.2` (c2), on the SAME op index as the multiply. An
// `in0`/`in1` spelling there would resolve through the multiply's own operand
// edges -- its inputs a and b -- which is a different value.
inline bool mp_fused_tensor(const std::string &tk) {
  if (tk.rfind("MPKS", 0) != 0) return false;
  const std::size_t end = tk.find("_LIMB_");
  const std::string head = tk.substr(0, end == std::string::npos ? tk.size() : end);
  return head.find("_T1") != std::string::npos;
}

// The artifact `part` of a split key-switch COMBINE board: "c<k>" from the topology
// key's _K<k> token (the ciphertext component the board proves), "" otherwise. Both
// components share one crs_id, so without it the two artifacts are one filename --
// the second overwrote the first -- and the verifier's plan (deduplicated by crs_id)
// asked for only one of them. The prover records it (LatticeZKSink); the verifier
// plans it (VerifierPlan.h); one derivation so they cannot disagree.
inline std::string mpksc_part_from_topology_key(const std::string &tk) {
  if (tk.rfind("MPKSC", 0) != 0) return std::string();
  const std::size_t end = tk.find("_LIMB_");
  const std::string head = tk.substr(0, end == std::string::npos ? tk.size() : end);
  const std::size_t p = head.find("_K");
  if (p == std::string::npos) return std::string();
  const char *c = head.c_str() + p + 2;
  if (*c < '0' || *c > '9') return std::string();
  return "c" + std::to_string(std::strtoul(c, nullptr, 10));
}

inline std::string crs_op_kind_from_topology_key(const std::string &tk) {
  if (tk.rfind("ADD_", 0) == 0) return "add";
  if (tk.rfind("MUL_", 0) == 0) return "mul";
  if (tk.rfind("RSDROP_", 0) == 0) return "rescale_dropped";
  if (tk.rfind("RESCALE_", 0) == 0) return "rescale";
  if (tk.rfind("RELIN_", 0) == 0) return "relin";
  if (tk.rfind("ROTATE_", 0) == 0) return "rotate";
  if (tk.rfind("PMUL_", 0) == 0) return "mulcp";
  if (tk.rfind("PADD_", 0) == 0) return "addcp";
  if (tk.rfind("NEG_", 0) == 0) return "negate";
  if (tk.rfind("MODSWITCH_", 0) == 0) return "modswitch";
  if (tk.rfind("SUB_", 0) == 0) return "sub";
  if (tk.rfind("INTT_", 0) == 0) return "intt";
  if (tk.rfind("MODUP", 0) == 0) return "modup";
  if (tk.rfind("LINTRANS", 0) == 0) return "lintrans";
  if (tk.rfind("PERMACC", 0) == 0) return "permaccum";
  if (tk.rfind("BABYC", 0) == 0) return "baby_combine";
  if (tk.rfind("KS1", 0) == 0) return "ks1";
  if (tk.rfind("MPKSD", 0) == 0) return "mpks_digit";
  if (tk.rfind("MPKSC", 0) == 0) return "mpks_combine";
  if (tk.rfind("MPRANGEX", 0) == 0) return "mpks_range_x";
  if (tk.rfind("MPRANGED", 0) == 0) return "mpks_range_d";
  if (tk.rfind("MPKS", 0) == 0) return "mpks";
  if (tk.rfind("MDRANGE", 0) == 0) return "moddown_range";
  if (tk.rfind("MDP", 0) == 0) return "moddown";
  return std::string();
}

inline std::string crs_id_from_topology_key(const std::string &tk,
                                            std::uint32_t mod_count,
                                            std::uint32_t gadget_version
                                                = kCrsGadgetVersion) {
  const std::string op = crs_op_kind_from_topology_key(tk);
  const std::string slot = crs_field_slot_from_topology_key(tk);
  if (op.empty() || slot.empty()) return std::string();
  std::string variant;
  if (op == "rotate") variant = crs_rotate_variant_from_topology_key(tk);
  else variant = crs_bootstrap_variant(tk);
  return make_crs_id(op, slot, mod_count, gadget_version, variant);
}

// limb -> Q slot, read off the sidecar's own rows: every entry whose topology key
// names a Q slot at the limb the entry is filed under. This is the chain order the
// compiler (and, for bootstrap sub-ops, the setup probe) actually used, which no
// slot-index arithmetic can recover on a hybrid chain. A limb named with two
// different slots is dropped from the table and reported through `conflicts`.
//
// `bootstrap_rows` selects WHICH rows: the compiler's own (false) or the bootstrap
// sub-ops the setup probe expands (true). They are kept apart: a bootstrap row's
// limb is the dispatch limb of a sub-proof (range closers and per-prime inner sums
// sit at limb 0 whatever their key says), so mixing them into the program's table
// would let one pollute the other. A bootstrap rescale's key carries its dropped
// slot (_D) anyway; its table is only the fallback.
inline std::map<std::uint32_t, std::string>
chain_slot_table(const SidecarPlan &p, std::vector<std::string> *conflicts,
                 bool bootstrap_rows = false) {
  std::map<std::uint32_t, std::string> t;
  std::set<std::uint32_t> bad;
  for (const auto &e : p.entries) {
    if ((e.op_index >= kBootstrapSubOpBase) != bootstrap_rows) continue;
    const std::string &tk = e.topology_key;
    const std::size_t lp = tk.rfind("_LIMB_");
    if (lp == std::string::npos) continue;
    const char *ls = tk.c_str() + lp + 6;
    if (*ls < '0' || *ls > '9') continue;
    if (std::strtoul(ls, nullptr, 10) != e.limb_index) continue;
    const std::string slot = crs_field_slot_from_topology_key(tk);
    if (slot.empty() || slot[0] != 'Q') continue;
    auto it = t.find(e.limb_index);
    if (it == t.end()) {
      t[e.limb_index] = slot;
    } else if (it->second != slot && bad.insert(e.limb_index).second && conflicts) {
      conflicts->push_back("sidecar names two Q slots for limb " +
                           std::to_string(e.limb_index) + ": " + it->second +
                           " and " + slot);
    }
  }
  for (std::uint32_t l : bad) t.erase(l);
  return t;
}

// The slot a RESCALE entry drops: its key's _D token when present (authoritative:
// it is what the board was built for), else the chain table at limb mod_count (the
// operand had mod_count+1 limbs; the last is dropped), else -- a uniform chain whose
// upper limbs no entry names -- the old slot-index arithmetic.
inline std::string rescale_dropped_slot(const TraceEntry &e,
                                        const std::map<std::uint32_t, std::string> &table) {
  const std::string d = rescale_dropped_slot_from_topology_key(e.topology_key);
  if (!d.empty()) return d;
  const auto it = table.find(e.mod_count);
  if (it != table.end()) return it->second;
  unsigned idx = 0, bits = 0;
  if (parse_q_slot_id(crs_field_slot_from_topology_key(e.topology_key), idx, bits))
    return "Q" + std::to_string(idx + e.mod_count) + "_" + std::to_string(bits);
  return std::string();
}

inline CrsPlan build_crs_plan(const SidecarPlan &sidecar,
                              std::uint32_t gadget_version = kCrsGadgetVersion) {
  CrsPlan plan;
  std::unordered_map<std::string, std::size_t> seen;
  for (const auto &te : sidecar.entries) {
    const std::string slot = crs_field_slot_from_topology_key(te.topology_key);
    if (slot.empty()) continue;
    const std::uint32_t mc = te.mod_count;
    // Must match crs_id_from_topology_key EXACTLY -- setup, proving and verification
    // all resolve keys through one derivation, and this is the plan's half of it.
    // Dropping the non-rotate variant here made the plan name a rescale
    // `rescale__Q14_28__g1` while the runtime baked `rescale__Q14_28__u31__g1` from
    // the same topology key, so the plan's "every planned key was used" cross-check
    // reported phantom unused keys. Benign on a uniform chain, where every dropped
    // prime has the same width -- but on the bootstrap hybrid chain two rescales
    // dropping a 60-bit and a 28-bit prime are DIFFERENT R1CS and would collide onto
    // one crs_id, which surfaces as a FATAL fnv mismatch at prove time.
    const std::string variant =
        te.op_kind == "rotate"
            ? crs_rotate_variant_from_topology_key(te.topology_key)
            : crs_bootstrap_variant(te.topology_key);
    const std::string id = make_crs_id(te.op_kind, slot, mc, gadget_version, variant);
    auto it = seen.find(id);
    if (it == seen.end()) {
      CrsEntry e;
      e.crs_id = id;
      e.op_kind = te.op_kind;
      e.field_slot = slot;
      e.mod_count = mc;
      e.gadget_version = gadget_version;
      e.topology_keys.push_back(te.topology_key);
      seen[id] = plan.entries.size();
      plan.entries.push_back(std::move(e));
    } else {
      auto &keys = plan.entries[it->second].topology_keys;
      bool present = false;
      for (const auto &k : keys)
        if (k == te.topology_key) { present = true; break; }
      if (!present) keys.push_back(te.topology_key);
    }
  }

  {
    const std::vector<std::uint32_t> caps = maintenance_key_caps();
    if (!std::getenv("HECATE_VFHE_MAINT_CAPS")) {
      static bool warned = false;
      bool has_ks = false;
      for (const auto &e : plan.entries)
        if (op_is_blueprint_bucketed(e.op_kind)) { has_ks = true; break; }
      if (has_ks && !warned) {
        warned = true;
        std::fprintf(stderr,
                     "[crs-plan] warning: no HECATE_VFHE_MAINT_CAPS published; "
                     "assuming the single top-of-chain blueprint (cap %u). If the "
                     "compiler chose a multi-rung ladder, forward its caps.\n",
                     caps.empty() ? 0u : caps.back());
      }
    }
    if (caps.size() > 1) {
      const std::size_t n_real = plan.entries.size();
      for (std::size_t i = 0; i < n_real; ++i) {
        const std::string op_kind = plan.entries[i].op_kind;
        const std::string field_slot = plan.entries[i].field_slot;
        if (!op_is_blueprint_bucketed(op_kind)) continue;
        if (plan.entries[i].topology_keys.empty()) continue;
        const std::string tk = plan.entries[i].topology_keys.front();

        std::uint32_t li = 0;
        const std::size_t lp = tk.find("_LIMB_");
        if (lp != std::string::npos)
          li = static_cast<std::uint32_t>(
              std::strtoul(tk.c_str() + lp + 6, nullptr, 10));
        const bool p_factor = !field_slot.empty() && field_slot[0] == 'P';
        const std::string variant =
            op_kind == "rotate" ? crs_rotate_variant_from_topology_key(tk)
                                : std::string();

        for (std::uint32_t c : caps) {
          if (!p_factor && c <= li) continue;
          const std::string id =
              make_crs_id(op_kind, field_slot, c, gadget_version, variant);
          if (seen.find(id) != seen.end()) continue;
          CrsEntry e;
          e.crs_id = id;
          e.op_kind = op_kind;
          e.field_slot = field_slot;
          e.mod_count = c;
          e.gadget_version = gadget_version;
          e.topology_keys.push_back(tk);
          seen[id] = plan.entries.size();
          plan.entries.push_back(std::move(e));
        }
      }
    }
  }

  {
    // THE DROPPED PRIME'S SLOT, the same derivation the verifier uses
    // (rescale_dropped_slot, below): the key's own _D token, else the chain's
    // limb -> slot table read off the sidecar. It used to be "limb-0 slot index +
    // mod_count", which is right only on a uniform chain: on a hybrid q0 chain limb
    // 0 is Q0_60 and the 28-bit limbs start at Q14, so it named Q2_60 where the
    // drop is Q15_28 -- a key for the wrong field, and no key for the right one.
    const auto table = chain_slot_table(sidecar, nullptr, false);
    const auto btable = chain_slot_table(sidecar, nullptr, true);
    std::vector<std::string> drop_slots;
    for (const auto &te : sidecar.entries) {
      if (te.limb_index != 0 || te.topology_key.rfind("RESCALE_", 0) != 0)
        continue;
      const std::string slot = rescale_dropped_slot(
          te, te.op_index >= kBootstrapSubOpBase ? btable : table);
      if (slot.empty()) continue;
      bool present = false;
      for (const auto &s : drop_slots)
        if (s == slot) { present = true; break; }
      if (!present) drop_slots.push_back(slot);
    }
    for (const auto &slot : drop_slots) {
      const std::string id =
          make_crs_id("rescale_dropped", slot, 0, gadget_version);
      if (seen.find(id) != seen.end()) continue;
      CrsEntry e;
      e.crs_id = id;
      e.op_kind = "rescale_dropped";
      e.field_slot = slot;
      e.mod_count = 1;
      e.gadget_version = gadget_version;
      e.topology_keys.push_back("RSDROP_LIMB_0_" + slot);
      seen[id] = plan.entries.size();
      plan.entries.push_back(std::move(e));
    }
  }

  plan.rebuild_index();
  return plan;
}

inline void annotate_next_reuse(SidecarPlan &sidecar, const CrsPlan &plan) {
  std::vector<std::string> entry_crs_id(sidecar.entries.size());
  for (std::size_t i = 0; i < sidecar.entries.size(); ++i)
    if (const CrsEntry *ce = plan.find_by_topology_key(sidecar.entries[i].topology_key))
      entry_crs_id[i] = ce->crs_id;

  std::unordered_map<std::uint32_t, std::size_t> op_pos;
  for (const auto &e : sidecar.entries)
    if (op_pos.find(e.op_index) == op_pos.end()) {
      std::size_t pos = op_pos.size();
      op_pos[e.op_index] = pos;
    }

  std::unordered_map<std::string, std::vector<std::size_t>> use_positions;
  for (std::size_t i = 0; i < sidecar.entries.size(); ++i) {
    if (entry_crs_id[i].empty()) continue;
    std::size_t p = op_pos[sidecar.entries[i].op_index];
    auto &v = use_positions[entry_crs_id[i]];
    if (v.empty() || v.back() != p) v.push_back(p);
  }

  for (std::size_t i = 0; i < sidecar.entries.size(); ++i) {
    auto &e = sidecar.entries[i];
    if (entry_crs_id[i].empty()) { e.next_reuse = -1; continue; }
    std::size_t p = op_pos[e.op_index];
    const auto &v = use_positions[entry_crs_id[i]];
    std::int64_t nr = -1;
    for (std::size_t q : v)
      if (q > p) { nr = static_cast<std::int64_t>(q - p); break; }
    e.next_reuse = nr;
  }
}

inline std::vector<std::string> crs_plan_missing(const CrsPlan &plan,
                                                 const std::string &dir,
                                                 const std::string &backend) {
  std::vector<std::string> missing;
  for (const auto &e : plan.entries) {
    const std::string p = dir + "/" + backend + "/" + e.crs_id + ".crs";
    std::ifstream f(p, std::ios::binary);
    if (!f.good()) missing.push_back(e.crs_id);
  }
  return missing;
}

inline bool write_crs_plan(const std::string &path, const CrsPlan &plan) {
  std::ofstream of(path);
  if (!of) return false;
  of << "{\n  \"gadget_version\": " << kCrsGadgetVersion << ",\n  \"crs\": [\n";
  for (std::size_t i = 0; i < plan.entries.size(); ++i) {
    const auto &e = plan.entries[i];
    of << "    {\"crs_id\": \"" << escape_json(e.crs_id)
       << "\", \"op_kind\": \"" << escape_json(e.op_kind)
       << "\", \"field_slot\": \"" << escape_json(e.field_slot)
       << "\", \"mod_count\": " << e.mod_count
       << ", \"gadget_version\": " << e.gadget_version
       << ", \"fnv_cs\": " << e.fnv_cs
       << ", \"constraint_count\": " << e.constraint_count
       << ", \"topology_keys\": [";
    for (std::size_t j = 0; j < e.topology_keys.size(); ++j) {
      of << "\"" << escape_json(e.topology_keys[j]) << "\"";
      if (j + 1 < e.topology_keys.size()) of << ", ";
    }
    of << "]}";
    if (i + 1 < plan.entries.size()) of << ",";
    of << "\n";
  }
  of << "  ]\n}\n";
  return static_cast<bool>(of);
}

inline bool read_crs_plan(const std::string &path, CrsPlan &plan) {
  std::ifstream in(path);
  if (!in) return false;
  std::stringstream ss;
  ss << in.rdbuf();
  std::string s = ss.str();
  plan.entries.clear();
  std::size_t pos = 0;
  while ((pos = s.find("\"crs_id\"", pos)) != std::string::npos) {
    std::size_t obj_beg = s.rfind('{', pos);
    std::size_t obj_end = s.find('}', pos);
    if (obj_beg == std::string::npos || obj_end == std::string::npos) break;
    std::string obj = s.substr(obj_beg, obj_end - obj_beg + 1);
    pos = obj_end + 1;

    CrsEntry e;
    auto get_str = [&](const char *k, std::string &out) {
      auto p = obj.find(k);
      if (p == std::string::npos) return false;
      p = obj.find(':', p);
      if (p == std::string::npos) return false;
      p = obj.find('"', p);
      if (p == std::string::npos) return false;
      auto q = obj.find('"', p + 1);
      if (q == std::string::npos) return false;
      out = obj.substr(p + 1, q - p - 1);
      return true;
    };
    auto get_uint = [&](const char *k, std::uint64_t &out) {
      auto p = obj.find(k);
      if (p == std::string::npos) return false;
      p = obj.find(':', p);
      if (p == std::string::npos) return false;
      out = std::strtoull(obj.c_str() + p + 1, nullptr, 10);
      return true;
    };
    if (!get_str("crs_id", e.crs_id)) continue;
    get_str("op_kind", e.op_kind);
    get_str("field_slot", e.field_slot);
    std::uint64_t tmp = 0;
    if (get_uint("mod_count", tmp)) e.mod_count = static_cast<std::uint32_t>(tmp);
    if (get_uint("gadget_version", tmp))
      e.gadget_version = static_cast<std::uint32_t>(tmp);
    if (get_uint("fnv_cs", tmp)) e.fnv_cs = tmp;
    if (get_uint("constraint_count", tmp)) e.constraint_count = tmp;
    auto tkp = obj.find("topology_keys");
    if (tkp != std::string::npos) {
      auto lb = obj.find('[', tkp);
      auto rb = obj.find(']', lb == std::string::npos ? tkp : lb);
      if (lb != std::string::npos && rb != std::string::npos) {
        std::size_t q = lb;
        while (true) {
          q = obj.find('"', q + 1);
          if (q == std::string::npos || q > rb) break;
          auto q2 = obj.find('"', q + 1);
          if (q2 == std::string::npos || q2 > rb) break;
          e.topology_keys.push_back(obj.substr(q + 1, q2 - q - 1));
          q = q2;
        }
      }
    }
    plan.entries.push_back(std::move(e));
  }
  plan.rebuild_index();
  return true;
}

}

#endif
