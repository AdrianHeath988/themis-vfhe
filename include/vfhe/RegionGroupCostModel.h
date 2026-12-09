// How many region CRS keys to build, and which shapes share one. 

#ifndef VFHE_REGION_GROUP_COST_MODEL_H
#define VFHE_REGION_GROUP_COST_MODEL_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "vfhe/CrsSizeModel.h"
#include "vfhe/PrimeCatalogGenerated.h"

namespace vfhe {

struct RegionShapeCost {
  std::uint64_t constraints = 0;
  std::uint64_t instances = 0;
  std::uint32_t span = 1;
};

struct RegionGroupParams {
  double waste_theta = ActiveConfig::kRegionWasteTheta;
  bool q0_big = false;

  std::uint32_t force_g = 0;

  static RegionGroupParams from_catalog() {
    RegionGroupParams p;
    if (const char *e = std::getenv("HECATE_VFHE_REGION_THETA")) {
      const double v = std::strtod(e, nullptr);
      if (v > 0.0) p.waste_theta = v;
    }
    if (const char *e = std::getenv("HECATE_VFHE_REGION_FORCE_G")) {
      const long v = std::strtol(e, nullptr, 10);
      if (v > 0) p.force_g = static_cast<std::uint32_t>(v);
    }
    return p;
  }
};

inline double region_kappa(const RegionShapeCost &s, const RegionGroupParams &p) {
  const double k0 = p.q0_big ? CrsSizeModel::kK_big : CrsSizeModel::kK_native;
  const std::uint32_t span = s.span ? s.span : 1u;
  return k0 + static_cast<double>(span - 1u) * CrsSizeModel::kK_native;
}

inline double region_key_bytes(std::uint64_t C, std::uint32_t span,
                               const RegionGroupParams &p) {
  if (span == 0) span = 1;
  double b = static_cast<double>(CrsSizeModel::key_bytes(p.q0_big, C));
  if (span > 1)
    b += static_cast<double>(span - 1) *
         static_cast<double>(CrsSizeModel::key_bytes(false, C));
  return b;
}

struct RegionGroup {
  std::vector<std::uint32_t> members;
  std::uint64_t constraints = 0;
  std::uint32_t span = 1;
  double omega = 0.0;
};

inline double region_group_waste(const std::vector<RegionShapeCost> &shapes,
                                 const std::vector<RegionGroup> &gs,
                                 const RegionGroupParams &p) {
  double w = 0.0;
  for (const auto &g : gs)
    for (std::uint32_t si : g.members) {
      const RegionShapeCost &s = shapes[si];
      w += static_cast<double>(s.instances) *
           static_cast<double>(g.constraints - s.constraints) *
           region_kappa(s, p);
    }
  return w;
}

inline double region_group_resident(const std::vector<RegionGroup> &gs,
                                    const RegionGroupParams &p) {
  double b = 0.0;
  for (const auto &g : gs) b += region_key_bytes(g.constraints, g.span, p);
  return b;
}

inline double region_eta(double waste_lo, double waste_hi, double w_lo,
                         double w_hi) {
  const double dW = w_hi - w_lo;
  if (dW <= 0.0) return std::numeric_limits<double>::infinity();
  return (waste_lo - waste_hi) / dW;
}

struct RegionGroupCandidate {
  std::uint32_t G = 0;
  std::vector<std::vector<std::uint32_t>> groups;
  double waste_bytes = 0.0;
  double resident_bytes = 0.0;
  double eta = 0.0;
  bool pays = false;
};

struct RegionGroupChoice {
  std::vector<std::uint32_t> assignment;
  std::uint32_t G = 0;
  double waste_bytes = 0.0;
  double resident_bytes = 0.0;
  double resident_bytes_ungrouped = 0.0;
  std::vector<RegionGroupCandidate> candidates;
  std::string reason;
};

inline RegionGroupChoice region_group_choose(
    const std::vector<RegionShapeCost> &shapes, const RegionGroupParams &p) {
  RegionGroupChoice out;
  const std::uint32_t N = static_cast<std::uint32_t>(shapes.size());
  if (N == 0) {
    out.reason = "no shapes to group";
    return out;
  }

  auto make_singleton = [&](std::uint32_t i) {
    RegionGroup g;
    g.members = {i};
    g.constraints = shapes[i].constraints;
    g.span = shapes[i].span ? shapes[i].span : 1u;
    g.omega = static_cast<double>(shapes[i].instances) * region_kappa(shapes[i], p);
    return g;
  };
  auto fuse = [&](const RegionGroup &a, const RegionGroup &b) {
    RegionGroup g;
    g.members = a.members;
    g.members.insert(g.members.end(), b.members.begin(), b.members.end());
    std::sort(g.members.begin(), g.members.end());
    g.constraints = a.constraints + b.constraints;
    g.span = std::max(a.span, b.span);
    g.omega = a.omega + b.omega;
    return g;
  };

  std::vector<RegionGroup> cur;
  cur.reserve(N);
  for (std::uint32_t i = 0; i < N; ++i) cur.push_back(make_singleton(i));

  out.resident_bytes_ungrouped = region_group_resident(cur, p);

  std::vector<std::vector<RegionGroup>> levels(N + 1);
  levels[N] = cur;
  while (cur.size() > 1) {
    std::size_t ba = 0, bb = 0;
    bool found = false;
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < cur.size(); ++i)
      for (std::size_t j = i + 1; j < cur.size(); ++j) {
        const double dWaste =
            static_cast<double>(cur[j].constraints) * cur[i].omega +
            static_cast<double>(cur[i].constraints) * cur[j].omega;
        const RegionGroup u = fuse(cur[i], cur[j]);
        const double dW = region_key_bytes(cur[i].constraints, cur[i].span, p) +
                          region_key_bytes(cur[j].constraints, cur[j].span, p) -
                          region_key_bytes(u.constraints, u.span, p);
        if (dW <= 0.0) continue;
        const double e = dWaste / dW;
        if (!found || e < best) { best = e; ba = i; bb = j; found = true; }
      }
    if (!found) break;
    const RegionGroup u = fuse(cur[ba], cur[bb]);
    cur.erase(cur.begin() + bb);
    cur.erase(cur.begin() + ba);
    cur.push_back(u);
    std::sort(cur.begin(), cur.end(),
              [](const RegionGroup &x, const RegionGroup &y) {
                return x.members.front() < y.members.front();
              });
    levels[cur.size()] = cur;
  }

  for (std::uint32_t G = 1; G <= N; ++G) {
    if (levels[G].empty()) continue;
    RegionGroupCandidate c;
    c.G = G;
    for (const auto &g : levels[G]) c.groups.push_back(g.members);
    c.waste_bytes = region_group_waste(shapes, levels[G], p);
    c.resident_bytes = region_group_resident(levels[G], p);
    if (out.candidates.empty()) {
      c.eta = std::numeric_limits<double>::infinity();
      c.pays = true;
    } else {
      const RegionGroupCandidate &prev = out.candidates.back();
      c.eta = region_eta(prev.waste_bytes, c.waste_bytes, prev.resident_bytes,
                         c.resident_bytes);
      c.pays = c.eta > p.waste_theta;
    }
    out.candidates.push_back(std::move(c));
  }
  if (out.candidates.empty()) {
    out.reason = "no partition costed";
    return out;
  }

  const RegionGroupCandidate *pick = &out.candidates.front();
  if (p.force_g != 0u) {
    const std::uint32_t want = std::min(p.force_g, N);
    for (const auto &c : out.candidates)
      if (c.G == want) pick = &c;
    out.reason = "G pinned by HECATE_VFHE_REGION_FORCE_G (measurement mode)";
  } else {
    std::size_t i = 1;
    for (; i < out.candidates.size(); ++i) {
      if (!out.candidates[i].pays) {
        out.reason = "merging shapes costs less padding than the keys it saves";
        break;
      }
      pick = &out.candidates[i];
    }
    if (i == out.candidates.size())
      out.reason = "one key per distinct shape; nothing worth merging";
  }

  out.G = pick->G;
  out.waste_bytes = pick->waste_bytes;
  out.resident_bytes = pick->resident_bytes;
  out.assignment.assign(N, 0);
  for (std::uint32_t gi = 0; gi < pick->groups.size(); ++gi)
    for (std::uint32_t si : pick->groups[gi]) out.assignment[si] = gi;
  return out;
}

}

#endif
