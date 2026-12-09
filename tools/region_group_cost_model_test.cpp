// region_group_cost_model_test — pins vfhe::region_group_choose.
//
// The model is the pointwise mirror of the maintenance ladder, so the checks
// mirror maint_cost_model_test: the limiting behaviours, the closed-form crossover
// that says WHEN merging pays, the direction each input pushes, and the invariants
// that must hold for any partition it returns.
#include "vfhe/RegionGroupCostModel.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>

using namespace vfhe;

static int failures = 0;
static void check(bool ok, const char *what) {
  std::printf("[%s]  %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}
static void near(double got, double want, double tol, const char *what) {
  const bool ok = std::fabs(got - want) <= tol;
  std::printf("[%s]  %s (got %.4f, want %.4f +/- %.4f)\n", ok ? " ok " : "FAIL",
              what, got, want, tol);
  if (!ok) ++failures;
}

static constexpr std::uint64_t N = CrsSizeModel::kN;

// n identical shapes of `c` constraints, `inst` instances each, one limb.
static std::vector<RegionShapeCost> uniform(std::uint32_t n, std::uint64_t c,
                                            std::uint64_t inst,
                                            std::uint32_t span = 1) {
  std::vector<RegionShapeCost> v;
  for (std::uint32_t i = 0; i < n; ++i) v.push_back({c, inst, span});
  return v;
}

// Smallest instance count that puts two 2N-constraint shapes above the native
// crossover. Derived from the active catalog (N, theta) rather than hard-coded,
// so the checks survive a chain switch (N=2^14 -> 2^13 moved 2N x 4 below it).
static std::uint64_t inst_above(double crossover) {
  return static_cast<std::uint64_t>(crossover / double(2 * N)) + 1;
}

static std::uint32_t num_groups(const RegionGroupChoice &c) {
  std::set<std::uint32_t> s(c.assignment.begin(), c.assignment.end());
  return static_cast<std::uint32_t>(s.size());
}

int main() {
  RegionGroupParams p;  // catalog theta (0.603 = R(1-phi)/B), native field
  p.q0_big = false;

  // ---- the closed form this whole feature turns on --------------------------
  // Two identical shapes merge iff  n*c < theta * FIXED / (2*kappa).
  // Native: kappa = kK_native, FIXED = kFixed_native.
  {
    const double crossover = p.waste_theta * CrsSizeModel::kFixed_native /
                             (2.0 * CrsSizeModel::kK_native);
    // theta-RELATIVE: region grouping now has its own theta (kRegionWasteTheta),
    // so pinning the crossover to one absolute number pins the policy knob too.
    // What the model actually claims is the closed form -- crossover per unit
    // theta is FIXED/(2*kappa) -- so assert that and let theta move.
    near(crossover / p.waste_theta, 48631.6, 200.0,
         "native crossover per unit theta = FIXED/(2*kappa) ~= 48.6k");

    // Just BELOW the crossover: merging wins, so the model keeps one key.
    const auto lo = region_group_choose(uniform(2, 2 * N, 1), p);
    check(2 * N * 1 < crossover, "  (2N x 1 instance sits below it)");
    check(num_groups(lo) == 1, "below the crossover: the two shapes share a key");

    // Just ABOVE: the padding outweighs the saved key, so they stay apart.
    const std::uint64_t k = inst_above(crossover);
    const auto hi = region_group_choose(uniform(2, 2 * N, k), p);
    check(2 * N * k > crossover, "  (2N x k instances sits just above it)");
    check(num_groups(hi) == 2, "above the crossover: each shape keeps its own key");
  }

  // ---- multiplicity is what decides, not size alone -------------------------
  {
    const auto rare = region_group_choose(uniform(3, 2 * N, 1), p);
    const auto hot = region_group_choose(uniform(3, 2 * N, 50), p);
    check(num_groups(rare) < num_groups(hot),
          "rare shapes group; hot ones do not (padding is paid per instance)");
    check(num_groups(hot) == 3,
          "a hot shape is never merged -- its padding is paid 50x over");
  }

  // ---- the big-int q0 is where grouping actually pays ------------------------
  {
    RegionGroupParams big = p;
    big.q0_big = true;
    const double cross_big = big.waste_theta * CrsSizeModel::kFixed_big /
                             (2.0 * CrsSizeModel::kK_big);
    near(cross_big / big.waste_theta, 170535.6, 500.0,
         "big-int crossover per unit theta ~= 170.5k");
    const double cross_nat_here = big.waste_theta * CrsSizeModel::kFixed_native /
                                  (2.0 * CrsSizeModel::kK_native);
    near(cross_big / cross_nat_here, 3.507, 0.02,
         "big-int crossover is 3.5x the native (FIXED 6.3x, K only 1.8x)");
    // A shape that will NOT merge on a native chain does merge on a q0 chain,
    // because FIXED_big is 6.3x larger while K_big is only 1.8x.
    const std::uint64_t k = inst_above(cross_nat_here);
    check(2 * N * k < cross_big, "  (2N x k instances sits below the big-int crossover)");
    const auto nat = region_group_choose(uniform(2, 2 * N, k), p);
    const auto q0 = region_group_choose(uniform(2, 2 * N, k), big);
    check(num_groups(nat) == 2 && num_groups(q0) == 1,
          "same shapes: two keys on a native chain, one on a big-int q0 chain");
  }

  // ---- limiting behaviour ---------------------------------------------------
  {
    RegionGroupParams greedy = p;
    greedy.waste_theta = 1e12;  // no split ever clears the bar
    const auto all = region_group_choose(uniform(5, 2 * N, 1), greedy);
    check(num_groups(all) == 1, "theta -> inf collapses to ONE key for every shape");
    check(all.candidates.front().G == 1 && all.candidates.front().pays,
          "G=1 is the floor and is always taken (it is not a split)");

    RegionGroupParams eager = p;
    eager.waste_theta = 0.0;  // any split pays
    const auto none = region_group_choose(uniform(5, 2 * N, 1), eager);
    check(num_groups(none) == 5, "theta -> 0 gives one key per distinct shape");
    near(none.waste_bytes, 0.0, 1e-6, "  and that partition carries zero padding");
  }

  // ---- invariants that must hold for whatever it returns --------------------
  {
    std::vector<RegionShapeCost> mixed = {
        {2 * N, 1, 3}, {4 * N, 1, 3}, {5 * N, 20, 2},
        {2 * N, 2, 5}, {7 * N, 1, 1},
    };
    const auto c = region_group_choose(mixed, p);

    // Every shape is assigned exactly once.
    check(c.assignment.size() == mixed.size(), "every shape is assigned");
    std::map<std::uint32_t, std::uint32_t> pop;
    for (std::uint32_t g : c.assignment) pop[g]++;
    std::uint32_t total = 0;
    for (const auto &kv : pop) total += kv.second;
    check(total == mixed.size(), "the assignment is a partition (no shape lost)");
    check(num_groups(c) == c.G, "reported G matches the assignment");

    // Grouping never costs residency, and never claims free padding.
    check(c.resident_bytes <= c.resident_bytes_ungrouped + 1e-6,
          "grouping never increases residency vs one key per shape");
    check(c.waste_bytes >= -1e-6, "waste is non-negative");
    check((c.G == mixed.size()) == (c.waste_bytes <= 1e-6),
          "zero padding iff nothing was merged");

    // Waste falls and residency rises monotonically as the partition splits --
    // the structure the eta walk assumes.
    bool waste_falls = true, res_rises = true;
    for (std::size_t i = 1; i < c.candidates.size(); ++i) {
      if (c.candidates[i].waste_bytes > c.candidates[i - 1].waste_bytes + 1e-6)
        waste_falls = false;
      if (c.candidates[i].resident_bytes < c.candidates[i - 1].resident_bytes - 1e-6)
        res_rises = false;
    }
    check(waste_falls, "waste falls monotonically as G grows");
    check(res_rises, "residency rises monotonically as G grows");

    // The hot shape (20 instances, 5N) must be alone: merging it would pay its
    // padding twenty times.
    const std::uint32_t hot_g = c.assignment[2];
    std::uint32_t with_hot = 0;
    for (std::uint32_t g : c.assignment) if (g == hot_g) ++with_hot;
    check(with_hot == 1, "the hot 5N x 20 shape is not merged into anything");
  }

  // ---- splitting adds exactly one FIXED per slot ----------------------------
  // The property that makes dW independent of HOW a group is split: the K*C terms
  // redistribute exactly, so only the fixed overhead multiplies.
  {
    RegionGroupParams one = p;
    const auto merged = uniform(2, 3 * N, 1, 4);  // span 4
    std::vector<RegionGroup> g1(1), g2(2);
    g1[0].members = {0, 1}; g1[0].constraints = 6 * N; g1[0].span = 4;
    g2[0].members = {0}; g2[0].constraints = 3 * N; g2[0].span = 4;
    g2[1].members = {1}; g2[1].constraints = 3 * N; g2[1].span = 4;
    const double dW = region_group_resident(g2, one) - region_group_resident(g1, one);
    // Tolerance is span, not 1: key_bytes floors a double into uint64 once per
    // prime slot, so a span-4 split accumulates up to 4 counts of truncation
    // against the exact 4*FIXED. (Pre-existing: the quantity has no theta in it.)
    near(dW, 4.0 * CrsSizeModel::kFixed_native, 4.0,
         "a split costs exactly one FIXED per prime slot (span=4)");
    (void)merged;
  }

  // ---- span inflation can make a merge strictly worse (regression) ----------
  // A group's key is built at the LARGEST span among its members, so folding a
  // 1-limb shape into a 5-limb group republishes its board at five slots. When the
  // four extra slots cost more than the single FIXED the merge saves, the merge
  // adds padding AND residency -- no theta justifies it, and the agglomeration
  // must refuse rather than rank it last. Before this was handled, forcing the
  // hierarchy down to G=1 made residency NON-monotone across the levels the eta
  // walk scans, and the walk's floor was a partition worse than its own successor.
  {
    RegionGroupParams eager = p;
    eager.waste_theta = 0.0;   // let every split that is offered be taken
    // 7N at span 1 against 2N at span 5: merging costs 4 extra slots of a 9N board
    // to save one FIXED, which loses badly.
    std::vector<RegionShapeCost> spanned = {{7 * N, 1, 1}, {2 * N, 1, 5}};
    const auto c = region_group_choose(spanned, eager);
    check(num_groups(c) == 2, "a span-inflating merge is refused outright");

    RegionGroupParams greedy = p;
    greedy.waste_theta = 1e12;  // theta cannot rescue it either
    const auto c2 = region_group_choose(spanned, greedy);
    check(num_groups(c2) == 2,
          "  and stays refused at theta -> inf: the floor is G=2, not G=1");
    check(c2.resident_bytes <= c2.resident_bytes_ungrouped + 1e-6,
          "  so residency never exceeds the one-key-per-shape baseline");
  }

  // ---- degenerate inputs ----------------------------------------------------
  {
    const auto empty = region_group_choose({}, p);
    check(empty.G == 0 && empty.assignment.empty(), "no shapes -> empty choice");
    const auto single = region_group_choose(uniform(1, 2 * N, 1), p);
    check(single.G == 1 && single.assignment.size() == 1,
          "one shape -> one key, trivially");
    near(single.waste_bytes, 0.0, 1e-6, "  with no padding");
  }

  // ---- force_g is a measurement pin, not a suggestion ------------------------
  {
    RegionGroupParams pin = p;
    pin.force_g = 2;
    const auto c = region_group_choose(uniform(4, 2 * N, 1), pin);
    check(num_groups(c) == 2, "force_g pins G past the eta gate");
    check(c.reason.find("pinned") != std::string::npos, "and says so in the plan");
  }

  std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
