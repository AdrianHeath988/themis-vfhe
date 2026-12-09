// Blueprint-bucket allocation for the KEY-SWITCH maintenance family (relin/rotate):
// the one place compiler and prover both derive which CRS key an op at a given level
// uses and how big its board is.
//
// A key-switch board decomposes into Lq RNS digits and mod-ups each into Lq limbs, so
// its R1CS is O(Lq^2). Atapoor §3.2 blueprinting builds it once at a FIXED Lq_bp and
// zero-pads digits [mod_count..Lq_bp), so one key covers every level -- but pinned to
// the top of the chain, a relin at mod_count 1 on a 6-limb chain proves 36 units of
// board to do 1 unit of work. K blueprints per slot cut the level range into K
// buckets, and an op proves against the smallest cap >= its mod_count. K=1 is the
// paper's construction; K=L is one key per level, no padding, L times the CRS.
//
// THIS HEADER DOES NOT CHOOSE K -- maint_choose_caps (MaintenanceCostModel.h) does,
// per program, and there is no configured key count any more. The compiler publishes
// the chosen ladder through HECATE_VFHE_MAINT_CAPS because a program-aware ladder
// cannot be re-derived from the catalog. Unpublished falls back to the single
// top-of-chain blueprint -- the historical behaviour, whose crs_ids carry no bucket
// token and therefore keep an existing CRS cache byte-valid.
//
// THE CUTS ARE NOT EVENLY SPACED. An op at cap c costs c^2, so bucket (a, b] costs
// (b-a)*b^2 and optimal widths shrink toward the top of the chain (continuum limit:
// width ∝ 1/cap, caps ∝ sqrt(k/K)). At L=6: K=1 {6} costs 216, K=2 {3,6} 135,
// K=3 {2,4,6} 112, K=6 the floor at 91. Even spacing puts keys where there is little
// work to save. The exact integer DP is used rather than the closed form, which is off
// by one at small Lmax. The board's affine term is deliberately absent from the
// objective: every limb-proof pays alpha wherever it lands, so it is constant in cut
// PLACEMENT and only decides how many rungs are worth having -- the cost model's job.
//
// The WEIGHTED variant cuts only at levels the program actually visits. Measured on a
// depth-5 circuit at 8 limbs (relins at mod_count 8..4, never below): uniform
// caps(3) = {3,6,8} put a whole rung at cap 3 where nothing ever lands, so a nominally
// 3-bucket ladder behaved as 2.
//
// rescale is deliberately NOT bucketed: gen_board_rescale takes no length -- the
// dropped prime is a public input and the circuit is identical at every level -- so
// bucketing it would emit K byte-identical keys and save nothing.

#ifndef VFHE_MAINTENANCE_KEYS_H
#define VFHE_MAINTENANCE_KEYS_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "vfhe/PrimeCatalogGenerated.h"

namespace vfhe {

inline bool op_is_blueprint_bucketed(const std::string &op_kind) {
  return op_kind == "relin" || op_kind == "rotate";
}

inline std::uint32_t maintenance_blueprint_max() {
  return ActiveConfig::kLevelUpperBound + 1u;
}

inline std::vector<std::uint32_t> maintenance_key_caps(std::uint32_t Lmax,
                                                       std::uint32_t K) {
  std::vector<std::uint32_t> caps;
  if (Lmax == 0) return caps;
  if (K <= 1u) {
    caps.push_back(Lmax);
    return caps;
  }
  if (K >= Lmax) {
    for (std::uint32_t c = 1; c <= Lmax; ++c) caps.push_back(c);
    return caps;
  }

  const std::uint64_t kInf = ~0ull;
  std::vector<std::vector<std::uint64_t>> best(
      K + 1, std::vector<std::uint64_t>(Lmax + 1, kInf));
  std::vector<std::vector<std::uint32_t>> prev(
      K + 1, std::vector<std::uint32_t>(Lmax + 1, 0));
  best[0][0] = 0;
  for (std::uint32_t j = 1; j <= K; ++j)
    for (std::uint32_t c = 1; c <= Lmax; ++c)
      for (std::uint32_t p = j - 1; p < c; ++p) {
        if (best[j - 1][p] == kInf) continue;
        const std::uint64_t cost =
            best[j - 1][p] + static_cast<std::uint64_t>(c - p) *
                                 static_cast<std::uint64_t>(c) *
                                 static_cast<std::uint64_t>(c);
        if (cost < best[j][c]) {
          best[j][c] = cost;
          prev[j][c] = p;
        }
      }

  std::uint32_t j = K, c = Lmax;
  while (j > 0 && c > 0) {
    caps.push_back(c);
    const std::uint32_t p = prev[j][c];
    c = p;
    --j;
  }
  std::reverse(caps.begin(), caps.end());
  return caps;
}

inline std::vector<std::uint32_t> maintenance_key_caps_weighted(
    const std::map<std::uint32_t, std::uint64_t> &weight, std::uint32_t K) {
  std::vector<std::uint32_t> occupied;
  for (const auto &kv : weight)
    if (kv.second > 0) occupied.push_back(kv.first);
  if (occupied.empty()) return {};
  const std::uint32_t top = occupied.back();
  if (K <= 1u) return {top};
  if (K >= occupied.size()) return occupied;

  const std::size_t n = occupied.size();
  const std::uint64_t kInf = ~0ull;
  std::vector<std::vector<std::uint64_t>> best(K + 1,
                                               std::vector<std::uint64_t>(n, kInf));
  std::vector<std::vector<std::size_t>> prev(K + 1,
                                             std::vector<std::size_t>(n, 0));
  auto seg = [&](std::size_t lo, std::size_t hi) {
    const std::uint64_t c = occupied[hi];
    std::uint64_t s = 0;
    for (std::size_t t = lo; t <= hi; ++t)
      s += weight.at(occupied[t]) * c * c;
    return s;
  };
  for (std::size_t i = 0; i < n; ++i) best[1][i] = seg(0, i);
  for (std::uint32_t j = 2; j <= K; ++j)
    for (std::size_t i = j - 1; i < n; ++i)
      for (std::size_t p = j - 2; p < i; ++p) {
        if (best[j - 1][p] == kInf) continue;
        const std::uint64_t cost = best[j - 1][p] + seg(p + 1, i);
        if (cost < best[j][i]) { best[j][i] = cost; prev[j][i] = p; }
      }
  std::vector<std::uint32_t> caps;
  std::uint32_t j = K;
  std::size_t i = n - 1;
  while (j > 0) {
    caps.push_back(occupied[i]);
    if (j == 1) break;
    const std::size_t p = prev[j][i];
    i = p;
    --j;
  }
  std::reverse(caps.begin(), caps.end());
  (void)top;
  return caps;
}

inline std::vector<std::uint32_t> maintenance_caps_from_env() {
  std::vector<std::uint32_t> caps;
  const char *e = std::getenv("HECATE_VFHE_MAINT_CAPS");
  if (!e || !*e) return caps;
  const char *p = e;
  while (*p) {
    while (*p && (*p < '0' || *p > '9')) ++p;
    if (!*p) break;
    caps.push_back(static_cast<std::uint32_t>(std::strtoul(p, nullptr, 10)));
    while (*p >= '0' && *p <= '9') ++p;
  }
  std::sort(caps.begin(), caps.end());
  caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
  return caps;
}

inline std::vector<std::uint32_t> maintenance_key_caps() {
  std::vector<std::uint32_t> env = maintenance_caps_from_env();
  if (!env.empty()) return env;
  return {maintenance_blueprint_max()};
}

inline std::uint32_t maintenance_key_count() {
  return static_cast<std::uint32_t>(maintenance_key_caps().size());
}

inline std::uint32_t maintenance_cap_for(std::uint32_t mod_count,
                                         const std::vector<std::uint32_t> &caps) {
  for (std::uint32_t c : caps)
    if (mod_count <= c) return c;
  return mod_count;
}

inline std::uint32_t maintenance_cap_for(std::uint32_t mod_count) {
  return maintenance_cap_for(mod_count, maintenance_key_caps());
}

}

#endif
