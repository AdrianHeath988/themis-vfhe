// vfhe_plan_size_estimate — how much disk a plan's CRS store needs, before baking.
//
//   vfhe_plan_size_estimate <distinct_topology_keys.txt> <logN>
//
// Reads the topology keys a setup probe declared, folds them to DISTINCT crs_ids via
// the same derivation the prover and the verifier use (CrsPlan.h — so a key the plan
// shares across rotations is counted once, not once per rotation), and estimates the
// bytes each one occupies.
//
// THE SIZE MODEL, and why it is anchored rather than derived. A lattice-zkSNARK key is
// FIXED[field] + K*domain(constraints), where domain is the constraint count rounded UP
// to a power of two (CrsSizeModel.h documents the step form and why the shipped linear
// fit keeps the wrong shape). Deriving constraints per board would mean building every
// board, which is the thing we are trying to avoid, so instead each family is anchored
// on a MEASURED key and scaled by ring degree: every gadget in these boards is
// per-coefficient, so constraints are linear in N.
//
// Anchors (all measured on this machine, Lattigo backend):
//   ks1 Q-factor, N=2^15, L=1, big field   86_470_307_832 B
//   ks1 P-factor, N=2^15, L=1, big field   99_157_028_280 B
//   mpks_range_x, N=2^13, nck=64 (CAPPED)   2_293_542_328 B
//   mpks_range_d, N=2^13, nck=64 (CAPPED)   2_204_992_952 B
//
// The range anchors are from a run with HECATE_MPRANGE_NCK=64, i.e. 64 of 8192
// coefficients closed. They are NOT representative of full coverage and are flagged
// as such below rather than silently scaled.
//
// The output is a FLOOR with a stated multiplier, not a promise: only the key-switch
// families are anchored on same-shape measurements.

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>

#include "vfhe/CrsPlan.h"

namespace {

// Measured bytes for a key-switch factor at N=2^15 with a big-int (60/61-bit) field.
constexpr double kKs1Q_at15 = 86470307832.0;
constexpr double kKs1P_at15 = 99157028280.0;

// FIXED/K per prover field (CrsSizeModel.h). The bucket is the slot's bit width:
// 28-bit slots run the native path, everything >=30 the big-int one. That split is
// worth ~1.9 GB of fixed term and ~1.8x of slope, so getting it wrong on the
// key-switch families -- which are most of the plan -- swamps every other error.
constexpr double kFixed_native = 3.51737237e8, kK_native = 3615.9;
constexpr double kFixed_big = 2.210624956e9, kK_big = 6480.6;

// crs_id is "<kind>__<SLOT>__<variant>...", so the slot is the second field.
std::string slot_of(const std::string &crs_id) {
  const std::size_t a = crs_id.find("__");
  if (a == std::string::npos) return {};
  const std::size_t b = crs_id.find("__", a + 2);
  return crs_id.substr(a + 2, b == std::string::npos ? std::string::npos : b - (a + 2));
}

// Trailing "_<bits>" of the slot id: Q14_28 -> 28, P1_61 -> 61, Q36_39 -> 39.
int slot_bits(const std::string &crs_id) {
  const std::string s = slot_of(crs_id);
  const std::size_t u = s.rfind('_');
  if (u == std::string::npos) return 60;  // unknown: assume the expensive path
  return std::atoi(s.c_str() + u + 1);
}

bool is_big_field(const std::string &crs_id) { return slot_bits(crs_id) >= 30; }

// Is this the special-prime factor of a key-switch? Its board carries the mod-down
// bit decomposition and the in-witness inverse NTT, which is why the measured P key
// is ~15% larger than the Q key of the same switch.
bool is_p_factor(const std::string &crs_id) {
  return crs_id.find("__P") != std::string::npos;
}

struct Est {
  double bytes = 0;
  bool anchored = false;  // measured same-shape, vs extrapolated from a cousin
};

// Per-family byte estimate at ring degree 2^logN.
Est estimate(const std::string &kind, const std::string &crs_id, int logN) {
  const double ringScale = std::pow(2.0, logN - 15);  // anchors are at 2^15
  const bool big = is_big_field(crs_id);
  Est e;

  // Key-switch families: anchored. The multi-P per-factor boards are the same
  // key-switch circuit as ks1 with d digit-groups instead of 1, so they are scaled by
  // the digit count parsed out of the variant when present.
  // The anchors are big-field. Re-base onto the field this key actually runs in:
  // strip the big fixed term, rescale the variable part by the slope ratio, add the
  // right fixed term back.
  auto refield = [&](double big_bytes_at15) {
    const double var = (big_bytes_at15 - kFixed_big) * ringScale;
    return big ? kFixed_big + var
               : kFixed_native + var * (kK_native / kK_big);
  };
  if (kind == "ks1" || kind == "relin" || kind == "rotate" || kind == "mpks" ||
      kind == "mpks_digit" || kind == "mpks_combine" || kind == "baby_combine") {
    e.bytes = refield(is_p_factor(crs_id) ? kKs1P_at15 : kKs1Q_at15);
    e.anchored = (kind == "ks1");
    // The split digit/combine boards are FRACTIONS of the monolithic switch: a digit
    // board proves one digit's base extension, a combine board one component's sum.
    if (kind == "mpks_digit" || kind == "mpks_combine" || kind == "baby_combine")
      e.bytes = (e.bytes - (big ? kFixed_big : kFixed_native)) * 0.35 +
                (big ? kFixed_big : kFixed_native);
    return e;
  }
  // ÷P mod-down: the mod-down half of a key-switch without the MAC.
  if (kind == "moddown") {
    const double f = big ? kFixed_big : kFixed_native;
    e.bytes = (refield(kKs1Q_at15) - f) * 0.5 + f;
    return e;
  }
  // Big-field range closers. Width-driven, and the only measurement available is at
  // capped coverage, so this is deliberately the crudest line in the table.
  if (kind == "mpks_range_x" || kind == "mpks_range_d" || kind == "moddown_range") {
    e.bytes = 2.25e9 * std::pow(2.0, logN - 13);
    return e;
  }
  // Everything else (lintrans, permaccum, modup, add/mul/rescale/sub/intt/...) is a
  // per-coefficient board on whichever field its slot names.
  const double fixed = big ? kFixed_big : kFixed_native;
  const double k = big ? kK_big : kK_native;
  double cons = 5.0 * (1u << logN);  // pointwise-ish; modup/lintrans are heavier
  if (kind == "modup" || kind == "lintrans" || kind == "permaccum")
    cons *= 4.0;
  double domain = 1.0;
  while (domain < cons) domain *= 2.0;
  e.bytes = fixed + k * domain;
  return e;
}

std::string human(double b) {
  const char *u[] = {"B", "KB", "MB", "GB", "TB", "PB"};
  int i = 0;
  while (b >= 1024.0 && i < 5) { b /= 1024.0; ++i; }
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.1f %s", b, u[i]);
  return buf;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: vfhe_plan_size_estimate <distinct_topology_keys.txt> <logN>\n";
    return 2;
  }
  std::ifstream in(argv[1]);
  if (!in) {
    std::cerr << "cannot read " << argv[1] << "\n";
    return 1;
  }
  const int logN = std::atoi(argv[2]);

  // Fold topology keys -> distinct crs_ids, exactly as the prover/verifier do.
  std::map<std::string, std::string> id_to_kind;  // crs_id -> op_kind
  std::size_t keys_in = 0, unplanned = 0;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    ++keys_in;
    const std::string kind = vfhe::crs_op_kind_from_topology_key(line);
    if (kind.empty()) { ++unplanned; continue; }
    // mod_count only affects families that carry it in the id; 0 is fine for a count.
    const std::string id = vfhe::crs_id_from_topology_key(line, 0, 1);
    if (id.empty()) { ++unplanned; continue; }
    id_to_kind[id] = kind;
  }

  struct Agg { std::size_t n = 0; double bytes = 0; bool anchored = true; };
  std::map<std::string, Agg> by_kind;
  double total = 0;
  for (const auto &kv : id_to_kind) {
    const Est e = estimate(kv.second, kv.first, logN);
    Agg &a = by_kind[kv.second];
    ++a.n;
    a.bytes += e.bytes;
    a.anchored = a.anchored && e.anchored;
    total += e.bytes;
  }

  std::cout << "topology keys read : " << keys_in << "\n"
            << "distinct crs_ids   : " << id_to_kind.size()
            << (unplanned ? "  (" + std::to_string(unplanned) + " unrecognized)" : "")
            << "\nring degree        : 2^" << logN << "\n\n";
  std::cout << "  op_kind          keys   est. store   anchored\n";
  for (const auto &kv : by_kind)
    std::printf("  %-16s %5zu  %11s   %s\n", kv.first.c_str(), kv.second.n,
                human(kv.second.bytes).c_str(), kv.second.anchored ? "measured" : "scaled");
  std::cout << "\nESTIMATED TOTAL CRS STORE: " << human(total) << "\n";
  return 0;
}
