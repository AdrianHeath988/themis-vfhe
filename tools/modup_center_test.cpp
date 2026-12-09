// Isolated unit test for the ModUp centering constraint (RnsDigitBinding_gadget's
// constrain_wrap).
//
// ModUp lifts the bottom-limb coefficient a to each higher prime as
// lift_i = centered(a) mod q_i, where centered(a) is a or a-q0 depending on a
// per-coefficient sign. The prover binds that with
//     lift_i = (Sigma bits_k 2^k) - wrap * q0   (mod q_i)
// over a bit-decomposition of a that is shared (and public) across every
// consuming proof. `wrap` used to be a FREE Boolean filled from the captured
// trace sign -- which made the binding vacuous in the direction that matters: a
// prover could flip a coefficient's centering and hand every consuming proof the
// matching (self-consistent, but uncentered) lift, and every per-proof
// verification would still accept. |centered(a)| < q0/2 is the bound the whole
// base extension rests on, so that is not the sanctioned +-1-prime slack rescale
// and mod-down enjoy.
//
// What this checks:
//   1. The honest witness satisfies the board, for BOTH of Lattigo's centering
//      comparisons: V[0]'s `a >= q0>>1` and V[1]'s strict `a > q0>>1`.
//   2. The two boundary coefficients a == q0>>1 and a == (q0>>1)+1 get the wrap
//      each component actually uses -- the exact off-by-one the old code papered
//      over by taking the sign from the trace.
//   3. The flipped-centering witness (wrap negated on one coefficient, with the
//      lift adjusted to match, i.e. what a malicious prover would submit) is
//      REJECTED.
//   4. The same flipped witness is ACCEPTED by the legacy board (constrain_wrap
//      off), pinning down what the constraint actually bought.
//   5. The comparator is correct in a field SMALLER than q0 (a 28-bit chain prime
//      against a 60-bit q0) -- the reason it is bitwise and not arithmetic: the
//      recomposition is only a residue there, so any "decompose recomp+offset and
//      read the top bit" construction would be satisfiable with either top bit.
//   6. Shape: the constraint costs one multiplication per bit per coefficient and
//      adds NOTHING to the public statement (the prefix chain is auxiliary).

#include "vfhe/gadgets/RnsDigitBinding_gadget.h"
#include "vfhe/protoboard_generator_Lattigo.h"

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

// A 28-bit chain prime (catalog Q22_28) as the CONSUMING field, deliberately far
// smaller than the 60-bit q0 whose integer the bits carry.
using Fp = Fp_b28_template_pp<LWE::B28FpParamsBase12>;
using FieldT = libff::Fr<Fp>;

namespace {

constexpr std::uint64_t kQ0 = 576475045954584577ULL;  // catalog Q0_60
constexpr std::size_t kUBits = 60;                    // bitlen(kQ0 - 1)

int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

// The centering Lattigo applies: V[0] (ring.ModUpCentered) uses `a >= q0>>1`,
// V[1] (the q0->QP lift feeding the hoisted key-switch) the strict `a > q0>>1`.
// As a `>=` threshold that is q0>>1 and (q0>>1)+1.
std::uint64_t threshold_for(bool strict) { return (kQ0 >> 1) + (strict ? 1ULL : 0ULL); }
bool honest_wrap(std::uint64_t a, bool strict) { return a >= threshold_for(strict); }

// lift = a - wrap*q0 (mod q_field), i.e. what the gadget's binding constraint
// forces `value` to be for a given wrap.
FieldT lift_for(std::uint64_t a, bool wrap) {
  FieldT v = FieldT(a);
  if (wrap) v = v - FieldT(kQ0);
  return v;
}

struct Board {
  libsnark::protoboard<FieldT> pb;
  libsnark::pb_variable_array<FieldT> value;
  std::shared_ptr<vfhe::RnsDigitBinding_gadget<FieldT>> bind;
  std::size_t public_inputs = 0;
};

// The consuming-side ModUp binding for `n` coefficients, as gen_board_modup builds
// it minus the CT_NTT (which is orthogonal to the centering and needs a psi).
std::unique_ptr<Board> make_board(std::size_t n, bool strict, bool constrain) {
  auto b = std::make_unique<Board>();
  b->value.allocate(b->pb, n, "value");
  b->bind = std::make_shared<vfhe::RnsDigitBinding_gadget<FieldT>>(
      b->pb, b->value, kUBits, kQ0, "bind", /*public_wrap=*/false,
      threshold_for(strict), constrain, /*constrain_range=*/constrain,
      /*mirrors=*/(strict ? "lattigo:ModUpCentered.V1"
                          : "lattigo:ModUpCentered.V0"));
  b->pb.set_input_sizes(b->pb.num_variables());
  b->public_inputs = b->pb.num_variables();
  b->bind->generate_r1cs_constraints();
  return b;
}

// Fill an honest witness: the shared bits of `a`, and the lift each coefficient's
// honest wrap implies. assign_bits_from_shared derives the wrap itself.
void fill_honest(Board &b, const std::vector<std::uint64_t> &a, bool strict) {
  for (std::size_t j = 0; j < a.size(); ++j)
    b.pb.val(b.value[j]) = lift_for(a[j], honest_wrap(a[j], strict));
  b.bind->assign_bits_from_shared(a.data());
}

}  // namespace

int main() {
  Fp::init_public_params();

  // Coefficients spanning both sides of the centering threshold, INCLUDING the two
  // boundary values the two components disagree on.
  const std::uint64_t half = kQ0 >> 1;
  const std::vector<std::uint64_t> a = {
      0ULL, 1ULL, half - 1ULL, half, half + 1ULL, half + 2ULL, kQ0 - 1ULL,
      1234567890123ULL,
  };
  const std::size_t n = a.size();

  for (int s = 0; s < 2; ++s) {
    const bool strict = (s == 1);
    const std::string tag = strict ? "V[1] strict (a > q0>>1)" : "V[0] (a >= q0>>1)";

    // ---- 1. Honest witness satisfies. -------------------------------------
    auto hb = make_board(n, strict, /*constrain=*/true);
    fill_honest(*hb, a, strict);
    check(hb->pb.is_satisfied(), tag + ": honest witness satisfied");

    // ---- 2. The boundary coefficients get the component's own decision. ----
    // a == half is centered by V[0] but NOT by V[1]; a == half+1 by both.
    const bool w_half = hb->pb.val(hb->bind->wrap[3]) != FieldT::zero();
    const bool w_half1 = hb->pb.val(hb->bind->wrap[4]) != FieldT::zero();
    check(w_half == !strict, tag + ": wrap(a == q0>>1) == " +
                                 std::string(strict ? "0" : "1"));
    check(w_half1, tag + ": wrap(a == (q0>>1)+1) == 1");

    // ---- 3. Flipped centering is rejected. --------------------------------
    // The malicious prover's submission: negate one coefficient's wrap and supply
    // the lift that makes the binding constraint hold for it. The relation
    // lift = recomp - wrap*q0 is still satisfied -- only the comparator is not.
    for (std::size_t j : {std::size_t(0), std::size_t(3), std::size_t(4),
                          std::size_t(6)}) {
      auto tb = make_board(n, strict, /*constrain=*/true);
      fill_honest(*tb, a, strict);
      const bool flipped = !honest_wrap(a[j], strict);
      tb->pb.val(tb->bind->wrap[j]) = flipped ? FieldT::one() : FieldT::zero();
      tb->pb.val(tb->value[j]) = lift_for(a[j], flipped);
      check(!tb->pb.is_satisfied(),
            tag + ": flipped centering at coeff " + std::to_string(j) + " rejected");
    }

    // ---- 3b. The SHIFTED-REPRESENTATIVE route is closed. -------------------
    // The centering constraint on its own is not enough: the shared bits are
    // never constrained to be below q0, and u_bits admits a+q0 for almost every
    // a. Decomposing a+q0 leaves the producing proof satisfied (a+q0 == a mod
    // q0), FORCES the comparator to wrap=1, and yields lift = a -- the
    // uncentered value -- for a coefficient whose honest lift was a-q0. The
    // range constraint is what makes the centering one bite.
    {
      const std::uint64_t shifted = half + 12345ULL + kQ0;  // fits in kUBits
      auto tb = make_board(n, strict, /*constrain=*/true);
      std::vector<std::uint64_t> bits(a);
      bits[0] = shifted;
      for (std::size_t j = 0; j < n; ++j)
        tb->pb.val(tb->value[j]) = lift_for(bits[j], honest_wrap(bits[j], strict));
      // The attacker's claim: the uncentered lift of the ORIGINAL coefficient.
      tb->pb.val(tb->value[0]) = FieldT(half + 12345ULL);
      tb->bind->assign_bits_from_shared(bits.data());
      check(!tb->pb.is_satisfied(),
            tag + ": shifted representative (a + q0) rejected by the range constraint");
    }

    // ---- 4 & 5. The legacy board accepts exactly that witness. -------------
    // Same field (28-bit) and same 60-bit q0, so this also demonstrates why the
    // comparator has to be bitwise: nothing about the residue arithmetic pins the
    // wrap here.
    {
      auto lb = make_board(n, strict, /*constrain=*/false);
      fill_honest(*lb, a, strict);
      const std::size_t j = 3;
      const bool flipped = !honest_wrap(a[j], strict);
      lb->pb.val(lb->bind->wrap[j]) = flipped ? FieldT::one() : FieldT::zero();
      lb->pb.val(lb->value[j]) = lift_for(a[j], flipped);
      check(lb->pb.is_satisfied(),
            tag + ": legacy (unconstrained wrap) board ACCEPTS the flip");
    }

    // ---- 6. Shape: cost is per-bit, and the statement is unchanged. --------
    auto lb = make_board(n, strict, /*constrain=*/false);
    const std::size_t extra_c = hb->pb.num_constraints() - lb->pb.num_constraints();
    const std::size_t extra_v = hb->pb.num_variables() - lb->pb.num_variables();
    // Two comparators now: the centering one and the range one, each u_bits
    // multiplications plus its single output equality.
    check(extra_c == 2 * n * (kUBits + 1),
          tag + ": +" + std::to_string(extra_c) + " constraints (= 2*n*(u_bits+1))");
    check(extra_v == 2 * n * kUBits,
          tag + ": +" + std::to_string(extra_v) + " variables (= 2*n*u_bits)");
    check(hb->public_inputs == lb->public_inputs,
          tag + ": public statement unchanged (" +
              std::to_string(hb->public_inputs) + " inputs)");
  }

  // ---- 7. The KEY-SWITCH mod-up digit, and its threshold. -----------------
  // gen_board_relin's `mubind` is this same construction one level up: it
  // centers a decomposition DIGIT against that digit's own prime q_J instead of
  // the bottom limb against q0. Lattigo negates on `coeff >= q_J>>1`
  // (Decomposer.DecomposeAndSplit's alpha=1 branch), the same non-strict
  // comparison ring.ModUpCentered uses -- so wrap_threshold must be q_J>>1.
  //
  // It is NOT the gadget's legacy default. For odd q that default,
  // q - (q>>1) == (q+1)/2, sits one ABOVE q>>1 == (q-1)/2, and the two disagree
  // on exactly one coefficient value: a == (q-1)/2, which Lattigo centers and
  // the default does not. The honest witness for that coefficient then fails its
  // own binding constraint -- an unsatisfiable board about once per q
  // coefficients, which is why this survived rather than being caught.
  {
    constexpr std::uint64_t kQJ = (std::uint64_t{1} << 33) - 9;  // odd, > the field
    constexpr std::size_t kJBits = 33;
    const std::uint64_t lattigo_thr = kQJ >> 1;         // (kQJ-1)/2
    const std::uint64_t legacy_thr = kQJ - (kQJ >> 1);  // (kQJ+1)/2
    check(legacy_thr == lattigo_thr + 1,
          "ks digit: the legacy default threshold is one ABOVE Lattigo's");

    // The single coefficient the two disagree on. Lattigo DOES center it.
    const std::uint64_t a0 = lattigo_thr;
    auto ks_board = [&](std::uint64_t threshold) {
      auto b = std::make_unique<Board>();
      b->value.allocate(b->pb, 1, "value");
      b->bind = std::make_shared<vfhe::RnsDigitBinding_gadget<FieldT>>(
          b->pb, b->value, kJBits, kQJ, "mubind", /*public_wrap=*/false,
          threshold, /*constrain_wrap=*/true, /*constrain_range=*/true,
          /*mirrors=*/"lattigo:DecomposeAndSplit.alpha1");
      b->pb.set_input_sizes(b->pb.num_variables());
      b->bind->generate_r1cs_constraints();
      b->pb.val(b->value[0]) = FieldT(a0) - FieldT(kQJ);  // Lattigo's lift
      b->bind->assign_bits_from_shared(&a0);
      return b;
    };
    check(ks_board(lattigo_thr)->pb.is_satisfied(),
          "ks digit: Lattigo's centered lift of a == (q_J-1)/2 satisfies the "
          "board at threshold q_J>>1");
    // Passed EXPLICITLY, not as 0. This used to read `ks_board(0)` and lean on the
    // gadget's fallback to turn that into ceil(q/2) -- which made the regression
    // test depend on the very default that caused the bug. The gadget now throws on
    // a 0 threshold when there is a wrap term, precisely so no site can inherit a
    // centering nobody chose, so the value under test is named here instead.
    check(!ks_board(legacy_thr)->pb.is_satisfied(),
          "ks digit: ...and is UNSATISFIABLE at the legacy ceil(q/2) threshold");

    // And the property the whole change exists for, at the digit's own prime.
    {
      const std::uint64_t a1 = lattigo_thr + 1000ULL;  // comfortably centered
      auto b = std::make_unique<Board>();
      b->value.allocate(b->pb, 1, "value");
      b->bind = std::make_shared<vfhe::RnsDigitBinding_gadget<FieldT>>(
          b->pb, b->value, kJBits, kQJ, "mubind", /*public_wrap=*/false,
          lattigo_thr, /*constrain_wrap=*/true, /*constrain_range=*/true,
          /*mirrors=*/"lattigo:DecomposeAndSplit.alpha1");
      b->pb.set_input_sizes(b->pb.num_variables());
      b->bind->generate_r1cs_constraints();
      // What a factor choosing the OTHER wrap would submit: self-consistent
      // binding, uncentered lift. This is the per-factor divergence that makes
      // two factors base-extend integers differing by q_J.
      b->pb.val(b->value[0]) = FieldT(a1);
      b->bind->assign_bits_from_shared(&a1);
      b->pb.val(b->bind->wrap[0]) = FieldT::zero();
      check(!b->pb.is_satisfied(),
            "ks digit: a factor's uncentered lift (wrap flipped to 0) rejected");
    }
  }

  // ---- 8. The BIG-FIELD RANGE CLOSER, same lesson one level out. ---------
  //
  // MPRANGEX/MPRANGED bound the shared X bits (X < P, digit < its group product).
  // They run in ONE field -- the q0 slot -- while the value they bound spans a
  // whole special-prime product, so they sit in exactly the position this file
  // exists to police: a field far narrower than the integer.
  //
  // The board used to assert `X + Y == M-1` ARITHMETICALLY with X and Y both
  // M-wide. Over F_p with M wider than p that is solvable for ANY X -- choose
  // Y = M-1-X mod p -- so it bounded nothing, silently, on honest and dishonest
  // runs alike. It is now the same prefix comparator the centering uses.
  {
    const std::size_t n = 2, B = kUBits;  // 60-bit values, 28-bit field
    auto mbit = [](std::size_t k) { return ((kQ0 >> k) & 1ULL) != 0; };
    auto satisfied = [&](std::uint64_t x0, std::uint64_t x1) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_wide_range<FieldT>(pb, n, B, mbit);
      const std::uint64_t xs[2] = {x0, x1};
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t b = 0; b < B; ++b)
          pb.val(bd.xb[j][b]) =
              ((xs[j] >> b) & 1ULL) ? FieldT::one() : FieldT::zero();
        vfhe::prefix_ge_witness<FieldT>(
            pb, bd.eq[j],
            [&, j](std::size_t k) { return ((xs[j] >> k) & 1ULL) != 0; }, mbit, B);
      }
      return pb.is_satisfied();
    };

    check(satisfied(kQ0 - 1, 12345ULL), "range: X < M satisfies");
    check(!satisfied(kQ0, 12345ULL), "range: X == M is REJECTED");
    check(!satisfied(kQ0 + 7777ULL, 12345ULL), "range: X > M is REJECTED");

    // ...and what the arithmetic form would have done with that same X. The old
    // constraint was `sum x_b 2^b + sum y_b 2^b == M-1` in F_p; exhibit the y it
    // would have accepted for an OUT-OF-RANGE X. Nothing here is subtle, which is
    // the point: the bound was not weak, it was absent.
    {
      const std::uint64_t bad = kQ0 + 7777ULL;
      std::vector<FieldT> pow2(B);
      pow2[0] = FieldT::one();
      for (std::size_t b = 1; b < B; ++b) pow2[b] = pow2[b - 1] + pow2[b - 1];
      auto recompose = [&](std::uint64_t v) {
        FieldT r = FieldT::zero();
        for (std::size_t b = 0; b < B; ++b)
          if ((v >> b) & 1ULL) r += pow2[b];
        return r;
      };
      const FieldT X = recompose(bad), Mm1 = recompose(kQ0 - 1);
      // y is whatever field element completes the sum; it is representable in the
      // 60 free Boolean bits the old board handed the prover.
      const FieldT Y = Mm1 - X;
      check(X + Y == Mm1,
            "range: the ARITHMETIC form accepts an out-of-range X (why it is gone)");
    }
  }

  std::cout << (g_fail ? "FAILED" : "PASSED") << " (" << g_fail << " failures)\n";
  return g_fail ? 1 : 0;
}
