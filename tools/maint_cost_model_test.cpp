// maint_cost_model_test — the key-switch ladder cost model, checked against the
// measurements it was fitted to (computing_num_relin_keys_FOR_PAPER.md).
//
// The residency budget is REPORTED, NOT ENFORCED (MaintenanceCostModel.h): every
// candidate still carries resident_gb / admitted, but eta > theta is the only thing
// that picks K. The cases that used to assert a budget veto now assert its absence,
// because "memory no longer moves the answer" is the property that can regress.
//
// This is a calibration test, not just a logic test. The model decides how many CRS
// keys a compiled program asks for, and its constants live in the prime catalog; if
// a re-calibration stops reproducing the two validation cases in §4.3 — one
// positive, one negative — the constants are wrong, not the code. Both cases are
// asserted below, along with the §2.2 working-set arithmetic they rest on.
//
// The benchmark it reproduces: depth-5 circuit, 8-limb chain, relins at mod_count
// 8,7,6,5,4 → 35 relin limb-proofs. Measured optimum K = 2 with caps {6,8} (−30%
// proof-section wall); K = 3 and K = 5 both lost despite proving faster.

#include "vfhe/MaintenanceCostModel.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace vfhe;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  std::printf("%s  %s\n", ok ? "[ ok ]" : "[FAIL]", what.c_str());
  if (!ok) ++failures;
}

void near(double got, double want, double tol, const std::string &what) {
  const bool ok = std::fabs(got - want) <= tol;
  std::printf("%s  %s (got %.3f, want %.3f +/- %.3f)\n", ok ? "[ ok ]" : "[FAIL]",
              what.c_str(), got, want, tol);
  if (!ok) ++failures;
}

// The paper's constants, independent of whatever the catalog currently holds — a
// re-calibration for a new ring degree must not silently break these checks.
MaintCostParams paper_params() {
  MaintCostParams p;
  p.alpha_gb = 7.8;
  p.gamma_gb = 0.175;
  p.residency_gb = 300.0;
  p.reserved_gb = 57.0;
  p.slack = 1.1;
  p.load_gbps = 0.63;
  p.prove_fixed_s = 10.9;
  p.prove_gbps = 2.29;
  p.waste_theta = 0.6;
  return p;
}

// The benchmark's key families: an 8-limb chain touched by relin at every limb,
// plus the special prime P. No rotations, so one family per slot.
std::vector<MaintKeyFamily> chain_families(std::uint32_t limbs) {
  std::vector<MaintKeyFamily> f;
  for (std::uint32_t i = 0; i < limbs; ++i) f.push_back({i, false});
  f.push_back({0, true});  // P factor: reachable at every rung
  return f;
}

// Limb-proofs per level: a relin at mod_count m emits m base limbs + 1 for P.
std::map<std::uint32_t, std::uint64_t> histogram(std::uint32_t lo,
                                                 std::uint32_t hi) {
  std::map<std::uint32_t, std::uint64_t> w;
  for (std::uint32_t m = lo; m <= hi; ++m) w[m] = m + 1;
  return w;
}

}  // namespace

int main() {
  const MaintCostParams p = paper_params();

  // ---- §2.1 the board size model -------------------------------------------
  // Fitted against measured CRS sizes 9.34 / 14.07 / 18.4 GB at Lq = 3 / 6 / 8.
  // The fit is the model; the point of the check is that it stays within the
  // residual the paper reports (it predicts 18.97 against 18.4 measured).
  near(maint_board_gb(3, p), 9.34, 0.6, "size(3) reproduces the measured 9.34 GB");
  near(maint_board_gb(6, p), 14.07, 0.6, "size(6) reproduces the measured 14.07 GB");
  // 0.65, not 0.6: the fit predicts 18.97 against 18.4 measured, and the paper
  // reports that residual rather than hiding it. Tightening this tolerance is a
  // statement about a NEW calibration, not about this one.
  near(maint_board_gb(8, p), 18.4, 0.65, "size(8) reproduces the measured 18.4 GB");
  near(maint_knee_sq(p), 44.57, 0.1, "quadratic knee L0^2 = alpha/gamma");
  near(std::sqrt(maint_knee_sq(p)), 6.68, 0.02, "L0 = 6.7");

  // ---- §4.1 the benefit rule, both validation rows -------------------------
  // FLOOR, not round: the two rows are 2.1 -> 2 and 1.5 -> 1, and only floor gives
  // both. Getting this wrong turns the negative result into a false positive.
  check(maint_kstar(4, 8, p) == 2,
        "§4.3 benchmark (m_hi=8, m_lo=4): K* = 1 + 48/44.6 = 2.1 -> 2");
  check(maint_kstar(4, 6, p) == 1,
        "§4.3 shallow variant (m_hi=6, m_lo=4): K* = 1 + 20/44.6 = 1.5 -> 1");
  check(maint_kstar(8, 8, p) == 1,
        "§5: a circuit pinned at one level wants one key, whatever its op count");
  check(maint_kstar(1, 30, p) == 21,
        "§5: 30-limb chain at full-chain usage wants ~21 rungs");

  // ---- §2.2 the working set ------------------------------------------------
  // A rung at cap c needs limb slots 0..c-1 plus the special prime P, so the
  // reachability count must reduce to exactly (c+1) keys on a plain chain.
  {
    const auto fams = chain_families(8);
    check(maint_key_count({8}, fams) == 9, "one rung at cap 8 costs 9 keys");
    check(maint_key_count({6}, fams) == 7, "one rung at cap 6 costs 7 keys");
    check(maint_key_count({6, 8}, fams) == 16, "the {6,8} ladder costs 16 keys");
    near(maint_working_set_gb({8}, fams, p), 170.7, 1.0,
         "W(K=1) = 9 x 18.97 ~= 171 GB");
    near(maint_working_set_gb({6, 8}, fams, p), 269.2, 1.5,
         "W(K=2) = 171 + 7 x 14.07 ~= 269 GB");
  }
  // A rotate offset is a whole extra key family per rung, which the paper's (c+1)
  // formula cannot see. Two offsets on top of relin triple the rung.
  {
    auto fams = chain_families(4);
    const double one = maint_working_set_gb({4}, fams, p);
    for (std::uint32_t i = 0; i < 4; ++i) fams.push_back({i, false});
    fams.push_back({0, true});
    near(maint_working_set_gb({4}, fams, p), 2 * one, 1e-9,
         "a second key family doubles the rung's working set");
  }

  // ---- wasted work and the marginal gate -----------------------------------
  // Waste is measured against the ideal one-rung-per-level ladder, so alpha
  // cancels and the ideal ladder wastes exactly nothing.
  {
    const auto w = histogram(4, 8);
    near(maint_waste_gb(w, {4, 5, 6, 7, 8}, p), 0.0, 1e-9,
         "the ideal ladder wastes nothing by construction");
    // K=1 pins all 35 limb-proofs to cap 8: 35*19.0 - 526.75.
    near(maint_waste_gb(w, {8}, p), 138.25, 0.5,
         "K=1 carries 138 GB of padding (35 proofs all at cap 8)");
    near(maint_waste_gb(w, {6, 8}, p), 50.05, 0.5,
         "the measured {6,8} ladder cuts that to 50 GB");
    near(maint_waste_gb(w, {5, 7, 8}, p), 23.8, 0.5,
         "{5,7,8} cuts it further, to 24 GB — proving faster, as measured");
    // alpha must not appear: doubling it leaves every waste figure alone.
    MaintCostParams fat = p;
    fat.alpha_gb *= 2.0;
    near(maint_waste_gb(w, {6, 8}, fat), maint_waste_gb(w, {6, 8}, p), 1e-9,
         "waste is alpha-free: only the quadratic part is ever recoverable");
  }

  // ---- §4.2 + §7 the choice ------------------------------------------------
  {
    const auto w = histogram(4, 8);
    const auto fams = chain_families(8);
    const MaintChoice c = maint_choose_caps(w, fams, p);
    check(c.K == 2, "benchmark: the model picks K = 2");
    check(c.caps == std::vector<std::uint32_t>({6, 8}),
          "benchmark: the ladder is the measured program-aware {6,8}");
    check(c.kstar == 2, "benchmark: K* agrees at 2 (reported, not the selector)");
    check(c.candidates.size() == 5,
          "benchmark: every ladder up to one-rung-per-level is costed");
    // THE CLIFF. eta falls 0.89 / 0.25 / 0.16 / 0.15 and theta = 0.5 sits in the
    // 3.6x gap between the first two. This is what actually decides K, so the
    // numbers are asserted individually: a re-calibration that moves them is a
    // re-calibration of the answer.
    near(c.candidates[1].eta, 0.894, 0.02, "eta(1->2) = 0.89, well above theta");
    near(c.candidates[2].eta, 0.249, 0.02, "eta(2->3) = 0.25, below theta");
    near(c.candidates[3].eta, 0.161, 0.02, "eta(3->4) = 0.16");
    near(c.candidates[4].eta, 0.149, 0.02, "eta(4->5) = 0.15");
    check(c.candidates[1].pays && !c.candidates[2].pays,
          "the second rung pays for its bytes and the third does not");
    check(c.reason.find("theta") != std::string::npos,
          "benchmark: K is decided by the waste gate, the only gate there is");
    // Any theta in the gap reproduces the measurement; the default is not a
    // knife edge.
    for (double th : {0.3, 0.5, 0.85}) {
      MaintCostParams t = p;
      t.waste_theta = th;
      check(maint_choose_caps(w, fams, t).K == 2,
            "theta anywhere in (0.25, 0.89) still picks K = 2");
    }
    // The residency budget is now a safety cap, not the mechanism: relaxing it
    // must not change the benchmark's answer.
    MaintCostParams roomy = p;
    roomy.residency_gb = 1.0e6;
    check(maint_choose_caps(w, fams, roomy).K == 2,
          "unbounded memory does not raise K: the rungs stop paying first");
    near(c.candidates[1].resident_gb, 326.2, 2.0,
         "benchmark: K=2 resident set still reproduces the measured 326 GB");
  }
  // The negative case has to come out negative for the RIGHT reason: the rung
  // does not pay, not the budget. A shallow circuit on a 6-limb chain wants one
  // key even with residency to spare.
  {
    const auto c = maint_choose_caps(histogram(4, 6), chain_families(6), p);
    check(c.K == 1 && c.kstar == 1,
          "§4.3 shallow variant: K = 1, and K* agrees");
    near(c.candidates[1].eta, 0.29, 0.02,
         "§4.3 shallow variant: eta = 0.29 < theta — the same gate, no memory "
         "argument needed");
    check(c.candidates[0].admitted && c.candidates[1].admitted,
          "§4.3 shallow variant: both ladders fit; the budget is not what "
          "rejected K=2");
  }
  // A long chain is where §5 claims the technique pays most (K* = 21 at 30 limbs).
  // The waste gate does NOT agree, and the disagreement is the point of pricing
  // the rung honestly: eta decays smoothly from 10.8 and crosses theta at K = 7,
  // so the model asks for 6 rungs, not 21. §5's figure counts the benefit of a
  // long chain without charging the (c+1)*size(c) each rung costs — at cap 30
  // that is 31 x 165 GB. This is a MODEL claim on both sides: §5 is unmeasured
  // and so is this.
  {
    const auto w = histogram(1, 30);
    const auto fams = chain_families(30);
    MaintCostParams big = p;
    big.residency_gb = 1.0e6;                // memory no object
    const auto rich = maint_choose_caps(w, fams, big);
    check(rich.kstar == 21, "30-limb chain: K* still reports 21");
    check(rich.K == 6,
          "30-limb chain, unbounded memory: the waste gate stops at 6, far "
          "below K*");
    check(rich.K > 2, "a long chain still wants more rungs than the 8-limb one");
    check(rich.caps.back() == 30,
          "every ladder's top rung still covers the highest occupied level");
    // eta is NOT monotone in K — K=10 recovers to 0.667 after 7/8/9 fall below
    // theta, because where the DP puts a new rung decides delta-W. This is why
    // selection stops at the FIRST failure instead of scanning for the largest
    // passing K: the recovery is an artifact of one ladder's cut placement, not
    // evidence that ten rungs pay.
    bool recovers = false;
    for (std::size_t i = 2; i < rich.candidates.size(); ++i)
      if (!rich.candidates[i - 1].pays && rich.candidates[i].pays)
        recovers = true;
    check(recovers,
          "eta is not monotone: some later rung pays again after one that did "
          "not (why the walk stops at the first failure)");
  }
  // MEMORY IS INERT. The old rule's most extreme case: at 30 limbs a single rung is
  // already ~5.1 TB, so a 2 TB host could not afford even K=1 and the ladder
  // collapsed to one blueprint — a budget-driven K=1 that ALSO happened to be the
  // regime where the resident-bytes model stops describing the machine (once every
  // proof reloads, the cost is bytes touched PER PROOF, which FALLS with K, so K=1
  // was very likely the wrong answer). The budget no longer decides, so the answer
  // is now whatever eta says, identically to the roomy host above.
  {
    MaintCostParams poor_p = p;
    poor_p.residency_gb = 2000.0;
    MaintCostParams rich_p = p;
    rich_p.residency_gb = 1.0e6;
    const auto poor = maint_choose_caps(histogram(1, 30), chain_families(30),
                                        poor_p);
    const auto rich = maint_choose_caps(histogram(1, 30), chain_families(30),
                                        rich_p);
    check(poor.K == rich.K && poor.caps == rich.caps,
          "30-limb chain: a 2 TB host and a 1 PB host compile the SAME ladder");
    check(poor.K == 6, "and it is the waste gate's K = 6, not the budget's K = 1");
    check(poor.reason.find("theta") != std::string::npos,
          "the reason names theta, not the budget");
    check(!poor.candidates[poor.K - 1].admitted &&
              poor.reason.find("residency budget") != std::string::npos,
          "the overrun is still REPORTED — candidate flagged and noted in the "
          "reason — just not acted on");
  }
  // The case the old rule got most obviously wrong: the same 8-limb benchmark under
  // the doc's literal 'W(K) <= M', which vetoed a rung the measurement says pays.
  // eta now carries it, and the plan still reports that the budget is tight.
  {
    MaintCostParams tight = p;
    tight.slack = 1.0;
    tight.residency_gb = 300.0;              // the doc's literal §4.2 rule
    const auto c = maint_choose_caps(histogram(4, 8), chain_families(8), tight);
    check(c.K == 2 && c.candidates[1].pays && !c.candidates[1].admitted,
          "a rung that pays is taken even when 'W(K) <= M' would veto it — the "
          "measured K=2 survives its own budget rule");
    check(c.reason.find("theta") != std::string::npos &&
              c.reason.find("residency budget") != std::string::npos,
          "and the plan names both: theta chose, the budget is only flagged");
    // Sweeping M across the whole range must not move K by one rung.
    for (double m : {1.0, 100.0, 300.0, 1.0e9}) {
      MaintCostParams v = p;
      v.residency_gb = m;
      check(maint_choose_caps(histogram(4, 8), chain_families(8), v).K == 2,
            "K is invariant under the host residency budget");
    }
  }
  // Nothing to prove: no ladder, and the caller falls back.
  {
    const auto c = maint_choose_caps({}, chain_families(8), p);
    check(c.caps.empty() && c.K == 0, "empty histogram yields no ladder");
  }
  // Pinning K skips both bounds — a measurement that could be silently overridden
  // would measure nothing.
  {
    MaintCostParams pin = p;
    pin.force_k = 5;
    const auto c = maint_choose_caps(histogram(4, 8), chain_families(8), pin);
    check(c.K == 5 && c.caps.size() == 5,
          "force_k pins the rung count past K* and past theta");
    check(c.caps == std::vector<std::uint32_t>({4, 5, 6, 7, 8}),
          "force_k=5 reproduces the paper's measured K=5 ladder");
    check(!c.candidates.back().admitted,
          "the pinned ladder is still reported as over budget");
  }

  // ---- T(K): reported, not decisive ----------------------------------------
  // The load term is what kills K >= 3 (§3's 491 -> 515 -> 1312 -> 1675 s), and the
  // model has to reproduce that shape even though it is not the selector. Costed
  // with force_k so every K is enumerated and comparable.
  {
    MaintCostParams open = p;
    open.force_k = 5;      // cost all five ladders, past K* and past theta
    const auto c = maint_choose_caps(histogram(4, 8), chain_families(8), open);
    check(c.candidates.size() == 5, "all five ladders costed");
    bool prove_falls = true, load_rises = true;
    for (std::size_t i = 1; i < c.candidates.size(); ++i) {
      if (c.candidates[i].prove_s >= c.candidates[i - 1].prove_s) prove_falls = false;
      if (c.candidates[i].load_s <= c.candidates[i - 1].load_s) load_rises = false;
    }
    check(prove_falls, "prove time falls monotonically with K");
    check(load_rises, "load time rises monotonically with K");
    // ONE LOAD REGIME. The post-thrash rate is no longer modelled, so the marginal
    // cost of a resident GB is the machine's B at every K -- including past the
    // residency budget, where the model now UNDERSTATES load rather than tracking
    // the measured cliff. That is the deliberate trade: with no residency gate a
    // shipped ladder CAN sit past the cliff, so T(K) is a lower bound there and is
    // reported as such rather than acted on. Assert the flatness directly, so a
    // second regime creeping back in fails here rather than silently re-weighting
    // a reported number.
    auto marginal = [&](std::size_t i) {
      const auto &a = c.candidates[i - 1];
      const auto &b = c.candidates[i];
      return (b.load_s - a.load_s) / (b.resident_gb - a.resident_gb);
    };
    near(marginal(1), 1.0 / p.load_gbps, 1e-9, "K=1->2 marginal load rate is B");
    near(marginal(2), 1.0 / p.load_gbps, 1e-9, "K=2->3 marginal load rate is B");
    check(c.candidates[2].total_s > c.candidates[1].total_s,
          "T(3) > T(2): the model rejects the ladder that measured worse, and "
          "still does so on the fast rate alone");
  }

  std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
