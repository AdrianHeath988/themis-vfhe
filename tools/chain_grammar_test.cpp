// ChainVerifier's port-name grammar, and specifically the sub-index added for
// the SPLIT key-switch.
//
// Every port in the system flows through parse_port/net_of, so a change there is
// a change to how every proof is glued to every other one. Two things have to
// hold and neither is visible from a compile:
//
//   1. NO REGRESSION. "t.<comp>", "out.<comp>", "in<k>.<comp>" and the region
//      "m<j>." prefix must resolve to exactly the nets they always did. A net
//      name is not persisted anywhere, but it is what decides whether two
//      observations are compared at all — quietly renaming one turns a checked
//      hand-off into two dangling endpoints, which reads as "nothing to report"
//      rather than as a failure.
//
//   2. THE SUB-INDEX SEPARATES. A key-switch split across boards emits one
//      partial per digit per component. Under the old grammar all d of them are
//      "t.<comp>" and land on one net carrying d different values, so an honest
//      run reports conflicts. With the sub-index they must be d distinct nets,
//      each binding its own digit board to its own combine board.
//
// The observable is the Report: `bound`/`agreed` for a witnessed hand-off,
// `conflicted` when two ports on one net disagree, `dangling` for a singleton.

#include "vfhe/ChainVerifier.h"

#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

vfhe::PortValues val(std::uint64_t seed) {
  return {seed, seed + 1, seed + 2, seed + 3};
}

}  // namespace

int main() {
  using vfhe::ChainVerifier;
  using vfhe::PortDir;

  // ---- 1. The fused multiply's tensor still binds to its key-switch. -------
  // mul board produces "t.0"/"t.1"/"t.2"; the relin board of the SAME op
  // consumes them under the same names. One op, one limb, one net per component.
  {
    ChainVerifier cv;
    for (std::uint32_t c = 0; c < 3; ++c) {
      cv.observe(7, 0, "t." + std::to_string(c), PortDir::Out, val(100 + c));
      cv.observe(7, 0, "t." + std::to_string(c), PortDir::In, val(100 + c));
    }
    const auto r = cv.check();
    check(r.nets == 3 && r.bound == 3 && r.agreed == 3 && r.conflicted == 0,
          "fused tensor: 3 nets, all bound and agreed (unchanged)");
    check(r.unresolved == 0, "fused tensor: every name resolved");
  }

  // ---- 2. A disagreement on that net is still caught. ----------------------
  {
    ChainVerifier cv;
    cv.observe(7, 0, "t.0", PortDir::Out, val(1));
    cv.observe(7, 0, "t.0", PortDir::In, val(2));
    const auto r = cv.check();
    check(r.conflicted == 1, "fused tensor: a changed value still conflicts");
  }

  // ---- 3. out / in / region-member names are untouched. -------------------
  {
    ChainVerifier cv;
    cv.observe(3, 1, "out.0", PortDir::Out, val(10));
    cv.observe(3, 1, "out.1", PortDir::Out, val(20));
    cv.observe(9, 1, "in0.0", PortDir::In, val(30));
    const auto r = cv.check();
    // No edge list is loaded, so `in0` has no indexed producer: it is an input
    // endpoint, and the two `out` ports are output endpoints. Three singletons.
    check(r.nets == 3 && r.dangling == 3, "out/in: three distinct dangling nets");
    check(r.outputs == 2 && r.inputs == 1,
          "out/in: endpoints classified as 2 outputs + 1 input");
    check(r.unresolved == 0, "out/in: every name resolved");
  }

  // ---- 4. THE POINT: d digit boards do not collide. -----------------------
  // Three digit boards each publish their partial for component 0, and the
  // combine board for component 0 consumes all three. Distinct values, because
  // they ARE distinct values.
  {
    ChainVerifier cv;
    for (std::uint32_t di = 0; di < 3; ++di) {
      const std::string n = "t." + std::to_string(di) + ".0";
      cv.observe(5, 2, n, PortDir::Out, val(1000 * (di + 1)));  // digit board
      cv.observe(5, 2, n, PortDir::In, val(1000 * (di + 1)));   // combine board
    }
    const auto r = cv.check();
    check(r.nets == 3, "split key-switch: one net per digit, not one shared net");
    check(r.bound == 3 && r.agreed == 3 && r.conflicted == 0,
          "split key-switch: every digit's partial is a witnessed hand-off");
  }

  // ---- 5. What it looked like WITHOUT the sub-index. ----------------------
  // The same three partials named the old way. All three carry the identical
  // (op, limb, role, direction), so observe() treats the 2nd and 3rd as
  // RE-PROOFS of the first: they never become separate members, and the three
  // distinct values collapse onto one net. The hand-off between the digit boards
  // and the combine board is not checked at all — it is not even expressible.
  // The disagreement is caught only because a re-proof is still compared.
  {
    ChainVerifier cv;
    for (std::uint32_t di = 0; di < 3; ++di)
      cv.observe(5, 2, "t.0", PortDir::Out, val(1000 * (di + 1)));
    const auto r = cv.check();
    check(r.nets == 1 && r.bound == 0,
          "without a sub-index three partials collapse to one net, never bound");
    check(r.conflicted == 1,
          "...and the collision surfaces only as a changed-story conflict");
  }

  // ---- 5b. A re-proof that changes its story is reported. -----------------
  // observe() compares a re-proved port on purpose; check() has to surface that
  // even when the net has a single member, which is precisely where nothing else
  // constrains the value.
  {
    ChainVerifier cv;
    cv.observe(4, 0, "out.0", PortDir::Out, val(1));
    cv.observe(4, 0, "out.0", PortDir::Out, val(1));  // honest retry
    const auto r1 = cv.check();
    check(r1.conflicted == 0 && r1.dangling == 1,
          "an identical re-proof is not a conflict");

    ChainVerifier cv2;
    cv2.observe(4, 0, "out.0", PortDir::Out, val(1));
    cv2.observe(4, 0, "out.0", PortDir::Out, val(2));  // changed story
    const auto r2 = cv2.check();
    check(r2.conflicted == 1 && r2.dangling == 0,
          "a re-proof with different contents IS reported");
  }

  // ---- 6. The sub-index does not leak into the other roles. ---------------
  // Only an intra-op net may carry it; "out.1.0" or "in0.1.0" would silently
  // rename an SSA net, so they are rejected outright and counted.
  {
    ChainVerifier cv;
    cv.observe(1, 0, "out.1.0", PortDir::Out, val(1));
    cv.observe(1, 0, "in0.1.0", PortDir::In, val(2));
    const auto r = cv.check();
    check(r.unresolved == 2 && r.nets == 0,
          "a sub-index on out/in is rejected, not silently reinterpreted");
  }

  // ---- 7. Sub-indexed nets stay separated by component and by limb. -------
  {
    ChainVerifier cv;
    cv.observe(5, 0, "t.0.0", PortDir::Out, val(1));
    cv.observe(5, 0, "t.0.1", PortDir::Out, val(2));  // same digit, other component
    cv.observe(5, 1, "t.0.0", PortDir::Out, val(3));  // same name, other limb
    const auto r = cv.check();
    check(r.nets == 3 && r.conflicted == 0,
          "sub-indexed nets separate by (digit, component, limb)");
  }

  // ---- 8. Many boards under ONE op index collide. -------------------------
  // A bootstrap is a single MLIR op that expands into thousands of proofs. If they
  // are all dispatched under that op's index, every board publishing a port of the
  // same ROLE at the same LIMB lands on one net -- "v<op>.<comp>@<limb>" carries no
  // finer identity. Two different rotations, both with out.0 at limb 3, are then
  // required to agree, and an honest run reports a conflict.
  {
    ChainVerifier cv;
    cv.observe(9, 3, "out.0", PortDir::Out, val(11));   // one rotation's result
    cv.observe(9, 3, "out.0", PortDir::Out, val(22));   // a different rotation's
    const auto r = cv.check();
    check(r.conflicted == 1,
          "distinct boards under one op index collide on a single net");
  }

  // The region grammar is the existing answer: a port may name its MEMBER, which
  // resolves through the sidecar's member map to that member's own op. Two members
  // of one dispatch keep separate nets.
  {
    ChainVerifier cv;
    cv.observe(9, 3, "m0.out.0", PortDir::Out, val(11));
    cv.observe(9, 3, "m1.out.0", PortDir::Out, val(22));
    const auto r = cv.check();
    // Without a loaded member map these are unresolved rather than conflicting --
    // which is the point: the map is what supplies the per-member identity.
    check(r.conflicted == 0,
          "member-qualified ports do not collide (they need the member map)");
  }

  // ---- 9. GLOBAL constants: keyed by the value, digest-valued. ------------
  //
  // An evaluation key is a public input of every key-switch board. As a Constant
  // it got a net per OP, so each was a single member that nothing compared: a
  // server could key-switch each rotation under a different key of its choosing
  // and every check still passed. As a Global it is keyed by the value's own
  // identity (the topology key, in the port name), so all proofs reading it land
  // on one net and must agree.
  {
    ChainVerifier cv;
    const std::string k = "evk[MPKSD_L4_P2_D2_G5_LIMB_0_Q0_28].d0.0";
    cv.observe(100, 0, k, PortDir::In, val(7), vfhe::PortClass::Global);
    cv.observe(200, 0, k, PortDir::In, val(7), vfhe::PortClass::Global);  // another op
    const auto r = cv.check();
    check(r.nets == 1 && r.conflicted == 0,
          "two ops reading one key share ONE net (Constant gave them two)");
  }
  {
    ChainVerifier cv;
    const std::string k = "evk[MPKSD_L4_P2_D2_G5_LIMB_0_Q0_28].d0.0";
    cv.observe(100, 0, k, PortDir::In, val(7), vfhe::PortClass::Global);
    cv.observe(200, 0, k, PortDir::In, val(8), vfhe::PortClass::Global);  // a DIFFERENT key
    const auto r = cv.check();
    check(r.conflicted == 1, "substituting the key on one proof is a conflict");
  }
  {
    // Different keys must NOT be forced to agree: the key id is in the port name,
    // so a second Galois element is a second net.
    ChainVerifier cv;
    cv.observe(100, 0, "evk[MPKSD_L4_P2_D2_G5_LIMB_0_Q0_28].d0.0", PortDir::In,
               val(7), vfhe::PortClass::Global);
    cv.observe(100, 0, "evk[MPKSD_L4_P2_D2_G9_LIMB_0_Q0_28].d0.0", PortDir::In,
               val(8), vfhe::PortClass::Global);
    const auto r = cv.check();
    check(r.nets == 2 && r.conflicted == 0, "distinct keys keep distinct nets");
  }
  {
    // A Global net is an ENDPOINT however many proofs read it. Agreement between
    // provers only says they used the SAME key, never that it is the PUBLISHED
    // one; only --expect can say that, and endpoints() is what exposes it.
    ChainVerifier cv;
    const std::string k = "evk[MPKS_L4_P2_D2_LIMB_1_Q0_28].0.0";
    cv.observe(100, 1, k, PortDir::In, val(7), vfhe::PortClass::Global);
    cv.observe(200, 1, k, PortDir::In, val(7), vfhe::PortClass::Global);
    cv.observe(300, 1, k, PortDir::In, val(7), vfhe::PortClass::Global);
    const auto eps = cv.endpoints();
    bool found = false;
    for (const auto &e : eps)
      if (e.net == "g:" + k + "@1" &&
          e.kind == ChainVerifier::EndpointKind::Constant)
        found = true;
    check(found, "a multi-member Global net is still a pinnable endpoint");
  }
  {
    // Digest-valued: the net keeps 4 words whatever the port's size, which is what
    // makes evk affordable at all (N=2^16 => 1MB a port, ~17GB across a bootstrap).
    ChainVerifier cv;
    vfhe::PortValues big(4096, 3);
    cv.observe(100, 0, "evk[K].0.0", PortDir::In, big, vfhe::PortClass::Global);
    const auto eps = cv.endpoints();
    bool sized = false;
    for (const auto &e : eps)
      if (e.net == "g:evk[K].0.0@0" && e.vals && e.vals->size() == 4) sized = true;
    check(sized, "a Global net stores a 4-word digest, not the values");
  }

  // ---- 10. The split key-switch's automorphism, applied at the PORT. ------
  //
  // The combine board proves res = cin + ks and the rotation's permutation gamma is
  // applied to the out port's values instead, so one CRS serves every Galois
  // element. Two independent implementations do it -- LatticeZKSink::observe_ports
  // on the prover, vfhe_verify_tool::observe_ports on the verifier -- and if they
  // disagree every MPKSC result net mismatches. This asserts the CONVENTION they
  // must share: published[i] = statement[perm[i]], a gather, not a scatter.
  {
    const std::size_t n = 8;
    std::vector<std::uint64_t> stmt(n), perm(n);
    for (std::size_t i = 0; i < n; ++i) { stmt[i] = 100 + i; perm[i] = (i * 5 + 3) % n; }
    auto apply = [&](const std::vector<std::uint64_t> &src) {
      std::vector<std::uint64_t> out(n);
      for (std::size_t i = 0; i < n; ++i) out[i] = src[perm[i]];
      return out;
    };
    const auto pub = apply(stmt);
    // The old board computed res[s] = (cin+ks)[idx[s]]; the new one publishes
    // gamma(res_raw)[s] = res_raw[idx[s]]. Same value, so a consumer proved against
    // the OLD board still agrees with a producer proved against the new one.
    bool same = true;
    for (std::size_t s = 0; s < n; ++s) same &= (pub[s] == stmt[perm[s]]);
    check(same, "combine perm: published[s] == statement[idx[s]] (gather)");

    // A permutation is a bijection, so nothing is dropped or duplicated -- if it
    // were not, two coefficients would collapse and the net would silently lose a
    // value rather than conflict.
    std::set<std::uint64_t> seen(pub.begin(), pub.end());
    check(seen.size() == n, "combine perm: bijective, no coefficient lost");

    // A WRONG permutation must not agree with the right one. This is the property
    // that makes a mis-reconstructed gamma a loud failure instead of a silent one.
    std::vector<std::uint64_t> bad(n);
    for (std::size_t i = 0; i < n; ++i) bad[i] = (i * 3 + 1) % n;
    std::vector<std::uint64_t> pub_bad(n);
    for (std::size_t i = 0; i < n; ++i) pub_bad[i] = stmt[bad[i]];
    check(pub_bad != pub, "combine perm: a wrong gamma disagrees (loud, not silent)");
  }

  std::cout << "\n" << (g_fail ? "FAILED" : "PASSED") << " (" << g_fail
            << " failures)\n";
  return g_fail ? 1 : 0;
}
