// WHAT IS K -- how many level-independent key-switch keys to build. MaintenanceKeys.h
// answers where the cuts go GIVEN K; this answers K itself. Compile-time implementation
// of computing_num_relin_keys_FOR_PAPER.md, whose sections it cites.
//
// A board at blueprint cap c costs size(c) = alpha + gamma*c^2 GB -- affine-plus-
// quadratic, with ~55% of the board cap-INDEPENDENT at our sizes (§2.1) -- so a rung at
// cap c makes an op at level m carry size(c) - size(m) of zero padding, and alpha
// CANCELS out of the difference:
//
//   Waste(K) = gamma * sum_m w_m * (cap_K(m)^2 - m^2)
//   eta(K)   = [Waste(K) - Waste(K+1)] / [W(K+1) - W(K)]  >  theta
//
// theta is DERIVED from the machine, not typed: a rung's benefit is delta-Waste/R
// seconds and its wall-clock cost (1-phi)*delta-W/B seconds, where phi is the share
// of a load that concurrent proving hides, so
//
//   theta = R * (1 - phi) / B = R / B_eff = 2.29 * 0.50 / 1.90 = 0.603
//
// (gen_prime_catalog.py; kMaintWasteTheta). phi is the single calibrated term and
// the one thing here that is not a direct measurement -- see load_overlap_fraction
// in prime_catalog.spec.yaml, which records what pins it and what would replace it.
//
// Every rung is a resident working set, not a one-time setup artifact (§2.2), so eta is
// GB of padding removed per GB of resident key added -- dimensionless. On the doc's
// benchmark it falls 0.89 / 0.25 / 0.16 / 0.15 across K = 1->2/3/4/5, a 3.6x cliff
// exactly at the measured optimum. K grows while eta clears theta -- and nothing else.
//
// RESIDENCY IS REPORTED, NOT ENFORCED. There used to be a second gate here: a ladder
// was admitted only while W(K) + reserved <= slack*M, and whichever bound bit first
// decided K. It no longer does. W(K), resident_gb and `admitted` are still costed and
// still published per candidate, so the plan says when a ladder overruns the host, but
// the SELECTOR is eta > theta alone. Two reasons. (1) The two bounds answer different
// questions: eta prices a rung in the currency it is paid in -- proving seconds bought
// per byte of key -- while M is a property of the box the compiler happens to run on,
// so folding it in made the compiled artifact depend on the compiling host and made the
// ladder unreproducible off that host. (2) The residency term was never measured in the
// regime it vetoed. Its whole justification is the thrashing cliff, and the cliff is
// exactly the regime this file declines to model (see the POST-THRASH note below), so
// the gate was a guess enforcing itself against a cost curve nobody fit. It is now the
// runtime's problem, where the state is real: ProofScheduler sheds residency against a
// live host ceiling, and its eviction order comes from the compiler's next-use distance.
// What the compiler owes it is the ladder that proves fastest, plus an honest statement
// of how many bytes that ladder wants.
//
// CONSEQUENCE: K only ever RISES relative to the old rule, never falls, and it rises
// exactly on the programs the budget used to clip -- deep chains and programs with many
// rotate offsets, where a rung is charged once per key family. Expect more, smaller
// keys and a larger aggregate CRS footprint on those, in exchange for less zero-padded
// proving.
//
// THREE DEPARTURES FROM THE DOC, all because its own benchmark contradicts its literal
// prescription. (1) §4.2's test is W(K) <= M, which rejects the configuration measured
// as 30% best -- K=2 at a 326 GB working set against M=300. That test is GONE, not
// loosened: it is computed (with slack, so the plan reports 1.087 for K=2 and 1.44 for
// K=3) and printed, but it selects nothing. (2) §7's T(K) argmin is computed and
// reported but is NOT the selector: it correctly rejects K >= 3 yet cannot separate
// K=1 from K=2, because the measured load rate IMPROVES across that step (0.46 -> 0.63
// GB/s), the opposite of what W/B predicts -- the term meant to decide is the term that
// is wrong there. (3) §4.1's K* is likewise reported, not decisive: it prices a rung at
// ONE alpha when the true cost is (c+1)*size(c) -- 7.8 GB against 98, ~13x under -- and
// only lands right because it undercounts the benefit by a similar factor. eta prices
// both sides honestly and reproduces both §4.3 rows on its own. §4.2 is back to being a
// safety cap rather than the mechanism.
//
// The key COUNT is exact rather than the doc's (c+1) approximation: a Q-factor key at
// limb li is only ever proved at mod_count > li, so rungs at or below li never fire and
// are never generated, while a P-factor key is reachable at every rung. On the
// benchmark this reduces to exactly (c+1) and reproduces its 171/269.5 GB; on a program
// with R distinct rotate offsets it does not, and (c+1) would under-count W by ~R times.
//
// The ladder is a function of the PROGRAM's level histogram (§6: uniform cuts waste
// rungs on levels a program never visits), so the prover cannot re-derive it.
// AssignMaintenanceKeys publishes it through HECATE_VFHE_MAINT_CAPS; a disagreement
// means the prover builds a different R1CS than the key was generated for, and
// generation reports the key missing.
//
// The POST-THRASH load rate (~3.0 s/GB against ~1.55 fitting) is deliberately not
// modelled -- there is no measurement of that regime to fit. With the residency gate
// gone, a chosen ladder CAN now sit in it, and when it does every reported load_s /
// total_s here understates the cost. Those are reported numbers, not the selector, so
// this does not change which K is picked; it does mean T(K) in the plan is a lower
// bound whenever `admitted` is false. Fixing it needs a second load regime and a
// measurement to calibrate one against.

#ifndef VFHE_MAINTENANCE_COST_MODEL_H
#define VFHE_MAINTENANCE_COST_MODEL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "vfhe/MaintenanceKeys.h"
#include "vfhe/PrimeCatalogGenerated.h"

namespace vfhe {

struct MaintCostParams {
  double alpha_gb = ActiveConfig::kMaintBoardAlphaGB;
  double gamma_gb = ActiveConfig::kMaintBoardGammaGB;
  double residency_gb = ActiveConfig::kMaintHostResidencyGB;
  double reserved_gb = ActiveConfig::kMaintReservedHostGB;
  double slack = ActiveConfig::kMaintResidencySlack;
  double load_gbps = ActiveConfig::kLoadBandwidthGBps;
  double prove_gbps = ActiveConfig::kProveBandwidthGBps;
  double prove_fixed_s = ActiveConfig::kMaintProveFixedS;
  double waste_theta = ActiveConfig::kMaintWasteTheta;

  std::uint32_t force_k = 0;

  static MaintCostParams from_catalog() {
    MaintCostParams p;
    auto envd = [](const char *name, double &slot) {
      if (const char *e = std::getenv(name)) {
        const double v = std::strtod(e, nullptr);
        if (v > 0.0) slot = v;
      }
    };
    envd("HECATE_SCHED_HOST_GB", p.residency_gb);
    envd("HECATE_VFHE_MAINT_HOST_GB", p.residency_gb);
    envd("HECATE_VFHE_MAINT_SLACK", p.slack);
    envd("HECATE_VFHE_MAINT_ALPHA_GB", p.alpha_gb);
    envd("HECATE_VFHE_MAINT_GAMMA_GB", p.gamma_gb);
    envd("HECATE_VFHE_MAINT_WASTE_THETA", p.waste_theta);
    if (const char *e = std::getenv("HECATE_VFHE_MAINT_FORCE_K")) {
      const long v = std::strtol(e, nullptr, 10);
      if (v > 0) p.force_k = static_cast<std::uint32_t>(v);
    }
    return p;
  }
};

inline double maint_board_gb(std::uint32_t cap, const MaintCostParams &p) {
  const double c = static_cast<double>(cap);
  return p.alpha_gb + p.gamma_gb * c * c;
}

inline double maint_knee_sq(const MaintCostParams &p) {
  return p.gamma_gb > 0.0 ? p.alpha_gb / p.gamma_gb : 0.0;
}

inline std::uint32_t maint_kstar(std::uint32_t m_lo, std::uint32_t m_hi,
                                 const MaintCostParams &p) {
  if (m_hi <= m_lo) return 1u;
  const double knee = maint_knee_sq(p);
  if (knee <= 0.0) return 1u;
  const double hi = static_cast<double>(m_hi) * m_hi;
  const double lo = static_cast<double>(m_lo) * m_lo;
  const double k = 1.0 + std::floor((hi - lo) / knee);
  if (k < 1.0) return 1u;
  return static_cast<std::uint32_t>(k);
}

struct MaintKeyFamily {
  std::uint32_t limb = 0;
  bool p_factor = false;
};

inline bool maint_family_reachable(const MaintKeyFamily &f, std::uint32_t cap) {
  return f.p_factor || cap > f.limb;
}

inline std::uint64_t maint_key_count(const std::vector<std::uint32_t> &caps,
                                     const std::vector<MaintKeyFamily> &fams) {
  std::uint64_t n = 0;
  for (std::uint32_t c : caps)
    for (const auto &f : fams)
      if (maint_family_reachable(f, c)) ++n;
  return n;
}

inline double maint_working_set_gb(const std::vector<std::uint32_t> &caps,
                                   const std::vector<MaintKeyFamily> &fams,
                                   const MaintCostParams &p) {
  double gb = 0.0;
  for (std::uint32_t c : caps) {
    const double sz = maint_board_gb(c, p);
    for (const auto &f : fams)
      if (maint_family_reachable(f, c)) gb += sz;
  }
  return gb;
}

inline double maint_waste_gb(const std::map<std::uint32_t, std::uint64_t> &w,
                             const std::vector<std::uint32_t> &caps,
                             const MaintCostParams &p) {
  double gb = 0.0;
  for (const auto &kv : w) {
    if (kv.second == 0) continue;
    const std::uint32_t cap = maintenance_cap_for(kv.first, caps);
    if (cap <= kv.first) continue;
    gb += static_cast<double>(kv.second) *
          (maint_board_gb(cap, p) - maint_board_gb(kv.first, p));
  }
  return gb;
}

inline double maint_eta(double waste_lo, double waste_hi, double w_lo,
                        double w_hi) {
  const double dW = w_hi - w_lo;
  if (dW <= 0.0) return std::numeric_limits<double>::infinity();
  return (waste_lo - waste_hi) / dW;
}

inline double maint_prove_seconds(const std::map<std::uint32_t, std::uint64_t> &w,
                                  const std::vector<std::uint32_t> &caps,
                                  const MaintCostParams &p) {
  double s = 0.0;
  for (const auto &kv : w) {
    if (kv.second == 0) continue;
    const std::uint32_t cap = maintenance_cap_for(kv.first, caps);
    const double t = p.prove_fixed_s +
                     (p.prove_gbps > 0.0 ? maint_board_gb(cap, p) / p.prove_gbps
                                         : 0.0);
    s += static_cast<double>(kv.second) * t;
  }
  return s;
}

inline double maint_load_seconds(double gb, const MaintCostParams &p) {
  return p.load_gbps > 0.0 ? gb / p.load_gbps : 0.0;
}

struct MaintCandidate {
  std::uint32_t K = 0;
  std::vector<std::uint32_t> caps;
  std::uint64_t num_keys = 0;
  double working_set_gb = 0.0;
  double resident_gb = 0.0;
  double waste_gb = 0.0;
  double eta = 0.0;
  double prove_s = 0.0;
  double load_s = 0.0;
  double total_s = 0.0;
  bool admitted = false;
  bool pays = false;
};

struct MaintChoice {
  std::vector<std::uint32_t> caps;
  std::uint32_t K = 0;
  std::uint32_t kstar = 0;
  std::uint32_t m_lo = 0, m_hi = 0;
  double knee_sq = 0.0;
  std::vector<MaintCandidate> candidates;
  std::string reason;
};

inline MaintChoice maint_choose_caps(
    const std::map<std::uint32_t, std::uint64_t> &weight,
    const std::vector<MaintKeyFamily> &fams, const MaintCostParams &p) {
  MaintChoice out;
  out.knee_sq = maint_knee_sq(p);

  std::vector<std::uint32_t> occupied;
  for (const auto &kv : weight)
    if (kv.second > 0) occupied.push_back(kv.first);
  if (occupied.empty()) return out;
  out.m_lo = occupied.front();
  out.m_hi = occupied.back();

  out.kstar = maint_kstar(out.m_lo, out.m_hi, p);
  std::uint32_t kmax = static_cast<std::uint32_t>(occupied.size());
  if (p.force_k != 0u) kmax = std::min<std::uint32_t>(p.force_k, kmax);
  if (kmax < 1u) kmax = 1u;

  for (std::uint32_t K = 1; K <= kmax; ++K) {
    MaintCandidate c;
    c.K = K;
    c.caps = maintenance_key_caps_weighted(weight, K);
    if (c.caps.empty()) continue;
    c.num_keys = maint_key_count(c.caps, fams);
    c.working_set_gb = maint_working_set_gb(c.caps, fams, p);
    c.resident_gb = c.working_set_gb + p.reserved_gb;
    c.waste_gb = maint_waste_gb(weight, c.caps, p);
    c.prove_s = maint_prove_seconds(weight, c.caps, p);
    c.load_s = maint_load_seconds(c.resident_gb, p);
    c.total_s = c.prove_s + c.load_s;
    c.admitted = c.resident_gb <= p.slack * p.residency_gb;
    if (out.candidates.empty()) {
      c.eta = std::numeric_limits<double>::infinity();
      c.pays = true;
    } else {
      const MaintCandidate &prev = out.candidates.back();
      c.eta = maint_eta(prev.waste_gb, c.waste_gb, prev.working_set_gb,
                        c.working_set_gb);
      c.pays = c.eta > p.waste_theta;
    }
    out.candidates.push_back(std::move(c));
  }
  if (out.candidates.empty()) return out;

  // THE ONLY GATE IS eta > theta. `admitted` and resident_gb are still costed and
  // published for every candidate, but they no longer veto one: the ladder is
  // decided by the marginal cost model alone (see the RESIDENCY IS REPORTED, NOT
  // ENFORCED note at the top of this file).
  const MaintCandidate *pick = &out.candidates.front();
  if (p.force_k != 0u) {
    pick = &out.candidates.back();
    out.reason = "K pinned by HECATE_VFHE_MAINT_FORCE_K (measurement mode)";
  } else {
    std::size_t i = 1;
    for (; i < out.candidates.size(); ++i) {
      const MaintCandidate &c = out.candidates[i];
      if (!c.pays) {
        out.reason = "marginal waste per resident GB fell below theta";
        break;
      }
      pick = &c;
    }
    if (i == out.candidates.size())
      out.reason = "one rung per occupied level; nothing left to split";
  }
  if (!pick->admitted)
    out.reason += "; note: working set exceeds the host residency budget "
                  "(reported only, no longer a veto)";
  out.caps = pick->caps;
  out.K = pick->K;
  return out;
}

}

#endif
