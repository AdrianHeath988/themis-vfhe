// ChainVerifier's DECLARED-EDGE WALK, and specifically which limbs of an edge it
// is entitled to expect a hand-off on.
//
// A ChainEdge carries a `limb_count` that comes from the compiler's STATIC
// limb-count model. That model can name limbs the ciphertext turns out not to
// have -- vfhe_verify_tool already concedes this on the plan side, where planned
// entries with limb_index >= mod_count are skipped ("mirroring the prover's own
// rule"). The edge walk did not apply the same bound, so it counted every
// over-named limb as `unobserved`, which is a hard ACCEPT blocker.
//
// Measured on the zkopenfhe corpus before the fix: MISSING 0, UNDECLARED 0,
// RELABELLED 0, 406 declared edges, 402 checked, 402 matched -- and 4 unobserved.
// Nothing was unproved; the run simply could not ACCEPT.
//
// The danger in fixing it is the obvious one: skipping a limb because nothing was
// observed there is exactly how a genuinely unproved hand-off would be made to
// disappear. So the bound must come from the PLAN (the compiler's own output,
// authored at setup) and never from the observations. These two cases pin that:
//
//   1. An edge limb the plan declares NO producing proof for is not a finding.
//      It lands in `unplanned_limb`, never in `matched`.
//   2. An edge limb the plan DOES declare, whose hand-off was never observed, is
//      still `unobserved`. This is the case that must not regress -- it is the
//      one that catches an unproved hand-off.

#include "vfhe/ChainVerifier.h"

#include <iostream>
#include <string>

namespace {

int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

vfhe::PortValues val(std::uint64_t seed) { return {seed, seed + 1}; }

// op 7 -> op 8 operand 1, declared over `limb_count` limbs.
vfhe::SidecarPlan plan_with(std::uint32_t limb_count,
                            std::uint32_t planned_limbs_on_producer) {
  vfhe::SidecarPlan p;
  vfhe::ChainEdge e;
  e.producer_op_index = 7;
  e.consumer_op_index = 8;
  e.consumer_operand = 1;
  e.limb_count = limb_count;
  p.chain_edges.push_back(e);
  // The plan declares a proof for the producer at limbs [0, planned_limbs_on_producer).
  for (std::uint32_t l = 0; l < planned_limbs_on_producer; ++l) {
    vfhe::TraceEntry t;
    t.op_index = 7;
    t.limb_index = l;
    t.mod_count = planned_limbs_on_producer;
    t.op_kind = "mul";
    p.entries.push_back(t);
    vfhe::TraceEntry c;
    c.op_index = 8;
    c.limb_index = l;
    c.mod_count = planned_limbs_on_producer;
    c.op_kind = "add";
    p.entries.push_back(c);
  }
  return p;
}

// Witness the hand-off on limbs [0, n): producer publishes out.0, consumer in0.0.
void observe_handoff(vfhe::ChainVerifier &cv, std::uint32_t n) {
  for (std::uint32_t l = 0; l < n; ++l) {
    cv.observe(7, l, "out.0", vfhe::PortDir::Out, val(100 + l));
    cv.observe(8, l, "in0.0", vfhe::PortDir::In, val(100 + l));
  }
}

}  // namespace

int main() {
  using vfhe::ChainVerifier;

  // ---- 1. Over-named limbs are not findings -------------------------------
  // The edge declares 6 limbs; the plan only ever asked for proofs on 4. The two
  // extra limbs have no producing proof BY CONSTRUCTION, so there is no hand-off
  // there to observe and they must not read as unobserved.
  {
    ChainVerifier cv;
    cv.load_plan(plan_with(/*limb_count=*/6, /*planned=*/4));
    observe_handoff(cv, 4);
    const auto r = cv.check();
    check(r.matched == 4, "4 real limbs matched");
    check(r.unobserved == 0, "over-named limbs are NOT unobserved");
    check(r.unplanned_limb == 2, "over-named limbs counted as unplanned_limb (2)");
    check(r.mismatched == 0, "no mismatch");
  }

  // ---- 2. A planned limb with no hand-off is STILL unobserved --------------
  // The regression that would matter: the plan asks for 4, only 3 were witnessed.
  // That fourth is a real unproved hand-off and must survive the fix.
  {
    ChainVerifier cv;
    cv.load_plan(plan_with(/*limb_count=*/6, /*planned=*/4));
    observe_handoff(cv, 3);
    const auto r = cv.check();
    check(r.matched == 3, "3 witnessed limbs matched");
    check(r.unobserved == 1, "a PLANNED limb with no hand-off is still unobserved");
    check(r.unplanned_limb == 2, "the over-named limbs are still separate (2)");
  }

  // ---- 3. No plan loaded => old unbounded behaviour ------------------------
  // An edges-only client (load_edges without load_plan) has no authority to bound
  // the walk with, so it must not silently skip everything.
  {
    ChainVerifier cv;
    vfhe::ChainEdge e;
    e.producer_op_index = 7;
    e.consumer_op_index = 8;
    e.consumer_operand = 1;
    e.limb_count = 6;
    cv.load_edges({e});
    observe_handoff(cv, 4);
    const auto r = cv.check();
    check(r.matched == 4, "edges-only: 4 matched");
    check(r.unobserved == 2, "edges-only: unbounded walk still reports unobserved");
    check(r.unplanned_limb == 0, "edges-only: nothing claimed as unplanned");
  }

  // ---- 4. A conflict on a planned limb still fails ------------------------
  // The bound must not become a way to launder a disagreement.
  {
    ChainVerifier cv;
    cv.load_plan(plan_with(/*limb_count=*/6, /*planned=*/4));
    observe_handoff(cv, 3);
    cv.observe(7, 3, "out.0", vfhe::PortDir::Out, val(900));
    cv.observe(8, 3, "in0.0", vfhe::PortDir::In, val(901));  // disagrees
    const auto r = cv.check();
    check(r.mismatched == 1, "a disagreeing planned limb still MISMATCHES");
    check(!r.ok(), "report is not ok()");
  }

  std::cout << (g_fail ? "chain_edge_limb_test: FAIL\n"
                       : "chain_edge_limb_test: PASS\n");
  return g_fail ? 1 : 0;
}
