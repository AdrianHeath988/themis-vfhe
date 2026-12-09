// soundness_binding_test -- the cross-limb bindings that used to be free.
//
// Each case builds the real board (the generator the prover uses), fills an honest
// witness and checks it SATISFIES, then fills the specific dishonest witness the
// old board accepted and checks it is now UNSATISFIED -- or, for the bindings that
// live outside the SNARK, drives ChainVerifier the way `verify` does and checks the
// substitution is reported.
//
//   rescale kept limb   wrap is [bits >= q_last - (q_last>>1)], not a free Boolean:
//                       a limb that picks its own wrap (delta off by q_last, i.e.
//                       the rescaled value off by CRT(t_i)) is rejected, and so is
//                       the alternate representation bits = c + q_last.
//   rescale drop board  bits < q_last: bits = c_last + q_last recomposes to the
//                       same residue in F_{q_last} but is a different integer to
//                       every kept limb -- rejected.
//   relin mod-down      the Lattigo single-P board constrains mdbind_b's wrap and
//                       range, and bounds mdbind_p's bits by P.
//   mod-down P factor   adv == iNTT(prodP): a substituted P-side residue is
//                       rejected by the board, a substituted prodP by composition.
//   ModUp               the producing board publishes NTT(a) and range-checks a;
//                       one ModUp's boards share ONE owner, so the bits tie across
//                       fields (and a disagreeing restatement conflicts).

#include "vfhe/ChainVerifier.h"
#include "vfhe/PsiDerive.h"
#include "vfhe/protoboard_generator_Lattigo.h"
#include "vfhe/protoboard_generator_SEAL.h"

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include <cstdint>
#include <iostream>
#include <utility>
#include <set>
#include <string>
#include <vector>

using Fp = Fp_b28_template_pp<LWE::B28FpParamsBase12>;
using FieldT = libff::Fr<Fp>;

namespace {
int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
std::uint64_t lcg(std::uint64_t &s) {
  s = s * 6364136223846793005ULL + 1442695040888963407ULL;
  return s >> 11;
}
std::size_t bitlen(std::uint64_t q) {
  return q > 1 ? static_cast<std::size_t>(64 - __builtin_clzll(q - 1)) : 1;
}
// The field keeps its canonical residue in `.value` (LatticeZKSink observe_ports).
std::uint64_t u64(const FieldT &x) { return static_cast<std::uint64_t>(x.value); }
bool has_port(const vfhe::ConnectSpec &s, const std::string &name) {
  for (const auto &p : s.ports)
    if (p.name == name) return true;
  return false;
}
}  // namespace

int main() {
  Fp::init_public_params();
  const std::size_t N = 16, ctSize = 2;
  const std::uint64_t p = LWE::B28FpParamsBase12::p_int;  // the test field
  const FieldT psi(vfhe::derive_psi_seal(N, p));
  std::uint64_t seed = 12345;

  // ---- rescale, kept limb ---------------------------------------------------
  {
    // A q_last whose alternate representation c + q_last fits in u_bits for
    // small c: that is the case the range check exists for.
    const std::uint64_t q_last = 1000003;
    const std::size_t u = bitlen(q_last);
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_rescale<FieldT>(pb, N, psi, q_last, u);
    check(bd.bind0->constrain_wrap && bd.bind0->constrain_range &&
              bd.bind1->constrain_wrap && bd.bind1->constrain_range,
          "rescale: both bindings constrain wrap AND range");
    std::vector<std::uint64_t> c0(N), c1(N);
    for (std::size_t j = 0; j < N; ++j) {
      c0[j] = lcg(seed) % q_last;
      c1[j] = lcg(seed) % q_last;
    }
    c0[0] = 5;             // small: 5 + q_last still fits in u bits
    c0[1] = q_last - 7;    // wraps honestly
    const FieldT inv_q = FieldT(q_last).inverse();
    auto fill = [&]() {
      bd.bind0->assign_bits_from_shared(c0.data());
      bd.bind1->assign_bits_from_shared(c1.data());
      for (std::size_t j = 0; j < N; ++j) {
        auto delta = [&](const std::shared_ptr<vfhe::RnsDigitBinding_gadget<FieldT>> &b,
                         std::uint64_t c) {
          return FieldT(c) - (pb.val(b->wrap[j]) == FieldT::one() ? FieldT(q_last)
                                                                   : FieldT::zero());
        };
        pb.val(bd.delta0[j]) = delta(bd.bind0, c0[j]);
        pb.val(bd.delta1[j]) = delta(bd.bind1, c1[j]);
        pb.val(bd.op0[j]) = FieldT(lcg(seed) % p);
        pb.val(bd.op1[j]) = FieldT(lcg(seed) % p);
      }
      bd.g0->generate_r1cs_witness();
      bd.g1->generate_r1cs_witness();
      pb.val(bd.inv_q) = inv_q;
      for (std::size_t j = 0; j < N; ++j) {
        pb.val(bd.res0[j]) = inv_q * (pb.val(bd.op0[j]) - pb.val(bd.ntt0[j]));
        pb.val(bd.res1[j]) = inv_q * (pb.val(bd.op1[j]) - pb.val(bd.ntt1[j]));
      }
    };
    auto refresh = [&]() {  // keep NTT/res consistent with an edited delta
      bd.g0->generate_r1cs_witness();
      for (std::size_t j = 0; j < N; ++j)
        pb.val(bd.res0[j]) = inv_q * (pb.val(bd.op0[j]) - pb.val(bd.ntt0[j]));
    };
    fill();
    check(pb.is_satisfied(), "rescale: honest witness satisfied");

    // A limb choosing its OWN wrap: flip it and move delta by q_last so the
    // recomposition (bits - wrap*q_last == delta) still holds -- exactly the free
    // direction the old board sanctioned.
    {
      const std::size_t j = 2;
      const bool w = pb.val(bd.bind0->wrap[j]) == FieldT::one();
      pb.val(bd.bind0->wrap[j]) = w ? FieldT::zero() : FieldT::one();
      pb.val(bd.delta0[j]) = pb.val(bd.delta0[j]) + (w ? FieldT(q_last) : -FieldT(q_last));
      refresh();
      check(!pb.is_satisfied(),
            "rescale: a limb picking its own wrap (delta off by q_last) is REJECTED");
      fill();
    }
    // The alternate representation bits = c + q_last, wrap = 1: the same delta.
    {
      const std::size_t j = 0;
      const std::uint64_t alt = c0[j] + q_last;
      check(alt < (1ULL << u), "rescale: (test precondition) c + q_last fits in u_bits");
      for (std::size_t k = 0; k < u; ++k)
        pb.val(bd.bind0->bits[j][k]) = ((alt >> k) & 1) ? FieldT::one() : FieldT::zero();
      pb.val(bd.bind0->wrap[j]) = FieldT::one();  // [alt >= thr] is 1
      check(!pb.is_satisfied(),
            "rescale: bits = c + q_last (same delta, other integer) is REJECTED");
      fill();
      check(pb.is_satisfied(), "rescale: honest witness satisfied again");
    }
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, N);
    check(s.valid && has_port(s, "bind0.wrap") && has_port(s, "bind0.bits.0") &&
              has_port(s, "bind0.qlast"),
          "rescale: port map unchanged in shape (bits shared, wrap advice, qlast constant)");
  }

  // ---- rescale, drop board --------------------------------------------------
  {
    const std::uint64_t q_last = p;  // the drop board lives in F_{q_last}
    const std::size_t u = bitlen(q_last);
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_rescale_dropped<FieldT>(
        pb, N, ctSize, psi.inverse(), u, q_last);
    check(bd.binds[0]->constrain_range && bd.binds[0]->range_modulus == q_last,
          "rescale drop: bits < q_last is enforced");
    for (std::size_t c = 0; c < ctSize; ++c) {
      for (std::size_t j = 0; j < N; ++j) pb.val(bd.opl_v[c][j]) = FieldT(lcg(seed) % p);
      bd.gs[c]->generate_r1cs_witness();
    }
    // bits from the canonical coefficient (what the capture's advice holds). Find
    // one small enough that c + q_last fits in u bits.
    std::size_t small = N;
    for (std::size_t c = 0; c < ctSize; ++c) {
      std::vector<std::uint64_t> sh(N);
      for (std::size_t j = 0; j < N; ++j) {
        sh[j] = u64(pb.val(bd.out_v[c][j]));
        if (c == 0 && small == N && sh[j] + q_last < (1ULL << u)) small = j;
      }
      bd.binds[c]->assign_bits_from_shared(sh.data());
    }
    check(pb.is_satisfied(), "rescale drop: honest witness satisfied");
    if (small == N) {
      // force one: set coefficient 0 of comp 0 to a small value via the input
      check(false, "rescale drop: (test precondition) no small coefficient found");
    } else {
      const std::uint64_t alt = u64(pb.val(bd.out_v[0][small])) + q_last;
      for (std::size_t k = 0; k < u; ++k)
        pb.val(bd.binds[0]->bits[small][k]) =
            ((alt >> k) & 1) ? FieldT::one() : FieldT::zero();
      check(!pb.is_satisfied(),
            "rescale drop: bits = c_last + q_last (same residue, other integer) is "
            "REJECTED");
    }
  }

  // ---- relin (Lattigo single-P) mod-down bindings ---------------------------
  {
    const std::size_t Lq = 2;
    const std::uint64_t P = p;
    const std::vector<std::uint64_t> digit_primes = {p, p};
    for (int pf = 0; pf < 2; ++pf) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_relin<FieldT>(
          pb, N, ctSize, /*fi=*/0, /*is_p_factor=*/pf != 0, Lq, P, psi,
          psi.inverse(), digit_primes.data());
      bool all = !bd.md_bind.empty();
      for (const auto &b : bd.md_bind)
        all &= pf ? (b->constrain_range && b->range_modulus == P && !b->constrain_wrap)
                  : (b->constrain_wrap && b->constrain_range && b->range_modulus == P);
      check(all, pf ? "relin P factor: mdbind_p bounds the shared bits by P"
                    : "relin base factor: mdbind_b constrains wrap and range");
    }
  }

  // ---- mod-down P factor ----------------------------------------------------
  {
    const std::size_t B = 32, nComp = 1;
    std::vector<FieldT> pow2(B);
    pow2[0] = FieldT::one();
    for (std::size_t b = 1; b < B; ++b) pow2[b] = pow2[b - 1] + pow2[b - 1];
    const std::uint64_t h = 123456789;  // PHalf mod this prime (any constant)
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_moddown<FieldT>(
        pb, N, nComp, /*isQ=*/false, B, pow2, FieldT(h), FieldT::zero(), psi,
        /*p_index=*/0);
    for (std::size_t j = 0; j < N; ++j) pb.val(bd.prod[0][j]) = FieldT(lcg(seed) % p);
    bd.pgs[0]->generate_r1cs_witness();
    auto setX = [&](std::size_t j, std::uint64_t X) {
      for (std::size_t b = 0; b < B; ++b)
        pb.val(bd.xbits[0][j][b]) = ((X >> b) & 1) ? FieldT::one() : FieldT::zero();
    };
    for (std::size_t j = 0; j < N; ++j)
      setX(j, (u64(pb.val(bd.adv[0][j])) + h) % p);
    check(pb.is_satisfied(), "moddown P: honest witness (adv = iNTT(prodP)) satisfied");
    // The old board's whole freedom: any adv (and matching X) with no tie to prod.
    const std::uint64_t a0 = u64(pb.val(bd.adv[0][3]));
    pb.val(bd.adv[0][3]) = FieldT((a0 + 1) % p);
    setX(3, (a0 + 1 + h) % p);
    check(!pb.is_satisfied(),
          "moddown P: a substituted P-side residue (X re-fit to it) is REJECTED");
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, N);
    check(s.valid && has_port(s, "in0.0") && !has_port(s, "in1.0@0"),
          "moddown P: the P-side operand is in0 at the factor's own limb (no @0 pin)");

    // Composition: the operand must equal the inner sum's out.1 at the SAME factor
    // limb -- the inner sum is one multi-limb board now, publishing its P half at
    // factor L+v, so one edge (component 1, L+nP limbs) binds Q and P alike.
    const std::uint32_t lt = (1u << 24) + 10, md = (1u << 24) + 20;
    auto run = [&](const vfhe::PortValues &prod_val, const vfhe::PortValues &cons_val) {
      vfhe::ChainVerifier cv;
      vfhe::ChainEdge e{lt, md, /*consumer_operand=*/1, /*limb_count=*/19, 1, 0, ""};
      cv.load_edges({e});
      cv.observe(lt, 17, "out.1", vfhe::PortDir::Out, prod_val);
      cv.observe(md, 17, "in0.0", vfhe::PortDir::In, cons_val);
      return cv.check();
    };
    const vfhe::PortValues v = {11, 0, 22, 0}, w = {11, 0, 23, 0};
    const auto good = run(v, v);
    check(good.ok() && good.matched == 1 && good.mismatched == 0,
          "moddown P: operand == producer's out.1 at the P factor's limb composes");
    const auto bad = run(v, w);
    check(!bad.ok() && bad.conflicted >= 1,
          "moddown P: a substituted prodP fails composition (net conflict)");
  }

  // ---- ModUp ------------------------------------------------------------------
  {
    const std::uint64_t q0 = p;  // the producing board lives in F_q0
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_modup<FieldT>(pb, N, /*producing=*/true,
                                                            q0, psi, /*strict=*/true);
    std::vector<std::uint64_t> a(N);
    for (std::size_t j = 0; j < N; ++j) a[j] = lcg(seed) % q0;
    a[0] = 9;
    for (std::size_t j = 0; j < N; ++j) pb.val(bd.val[j]) = FieldT(a[j]);
    bd.bind->assign_bits_from_shared(a.data());
    bd.ntt_gadget->generate_r1cs_witness();
    check(pb.is_satisfied(), "modup PROD: honest witness (out = NTT(a)) satisfied");
    const std::size_t u = bitlen(q0);
    const std::uint64_t alt = a[0] + q0;
    for (std::size_t k = 0; k < u; ++k)
      pb.val(bd.bind->bits[0][k]) = ((alt >> k) & 1) ? FieldT::one() : FieldT::zero();
    check(!pb.is_satisfied(), "modup PROD: bits = a + q0 is REJECTED (range)");
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, N);
    check(s.valid && has_port(s, "in0.1") && has_port(s, "out.1") &&
              has_port(s, "c1.bits.0"),
          "modup PROD (V[1]): in0.1 / out.1 / c1.bits.* ports");

    libsnark::protoboard<FieldT> pc;
    auto bc = vfhe::pbgen::lattigo::gen_board_modup<FieldT>(pc, N, /*producing=*/false,
                                                            q0, psi, /*strict=*/false);
    const auto sc = vfhe::pbgen::add_connect<FieldT>(pc, bc, N);
    check(sc.valid && has_port(sc, "out.0") && has_port(sc, "c0.bits.0") &&
              has_port(sc, "c0.lift") && has_port(sc, "c0.wrap"),
          "modup CONS (V[0]): out.0 / c0.bits.* / c0.lift / c0.wrap ports");

    // One ModUp = one owner: the producing (F_q0) and consuming (F_q1) boards'
    // restatements of the shared bits land on one net and tie across fields.
    const std::uint32_t mu = (1u << 24) + 42;
    const std::uint64_t q1 = 1107296257ULL;
    {
      vfhe::ChainVerifier cv;
      cv.observe(mu, 0, "c0.bits.0", vfhe::PortDir::In, {1, 0, 0, 0},
                 vfhe::PortClass::Shared, 1, -1, "", q0);
      cv.observe(mu, 1, "c0.bits.0", vfhe::PortDir::In, {1, 0, 0, 0},
                 vfhe::PortClass::Shared, 1, -1, "", q1);
      const auto r = cv.check();
      check(r.ok() && r.shared == 1 && r.shared_bound == 1 && r.shared_agreed == 1,
            "modup: shared bits restated in two fields on ONE net -> tied + agreed");
    }
    {
      vfhe::ChainVerifier cv;
      cv.observe(mu, 0, "c0.bits.0", vfhe::PortDir::In, {1, 0, 0, 0},
                 vfhe::PortClass::Shared, 1, -1, "", q0);
      cv.observe(mu, 1, "c0.bits.0", vfhe::PortDir::In, {0, 1, 0, 0},
                 vfhe::PortClass::Shared, 1, -1, "", q1);
      check(!cv.check().ok(), "modup: a consuming board with different bits CONFLICTS");
    }
    {
      // The old layout: one buffer (owner) per proof -- never tied.
      vfhe::ChainVerifier cv;
      cv.observe(mu, 0, "bits.0", vfhe::PortDir::In, {1, 0, 0, 0},
                 vfhe::PortClass::Shared, 1, -1, "", q0);
      cv.observe(mu + 1, 0, "bits.0", vfhe::PortDir::In, {0, 1, 0, 0},
                 vfhe::PortClass::Shared, 1, -1, "", q1);
      const auto r = cv.check();
      check(r.ok() && r.shared_bound == 0,
            "modup (old per-proof owners): disagreeing bits were NEVER compared");
    }
  }

  // ---- split key-switch: the boards' shared bits meet the range closers ------
  // A Shared net is "s<op>:<port>", so the tie between a split digit/combine board
  // and the MPRANGED/MPRANGEX closer is NAME EQUALITY. Every name the split boards
  // publish must be one the closer publishes (and vice versa for the coefficients
  // the closer covers), or the closer bounds a number no board used.
  {
    const std::size_t B = 8, d = 3, di = 2;
    std::vector<FieldT> pow2(B, FieldT::one());
    auto names = [](const vfhe::ConnectSpec &s, const std::string &pre) {
      std::set<std::string> out;
      for (const auto &q : s.ports)
        if (q.cls == vfhe::PortClass::Shared && q.name.rfind(pre, 0) == 0)
          out.insert(q.name);
      return out;
    };
    auto mbit = [](std::size_t k) { return k == 7; };
    libsnark::protoboard<FieldT> pdig;
    auto bdig = vfhe::pbgen::lattigo::gen_board_relin_multip_digit<FieldT>(
        pdig, N, 2, B, pow2, FieldT::zero(), psi, false);
    const auto sdig = vfhe::pbgen::add_connect<FieldT>(pdig, bdig, di, "k", N);
    libsnark::protoboard<FieldT> prd;
    auto brd = vfhe::pbgen::lattigo::gen_board_wide_range<FieldT>(prd, N, B, mbit);
    const auto srd = vfhe::pbgen::add_connect<FieldT>(prd, brd, "dbits", N, di);
    check(!names(sdig, "dbits.").empty() && names(sdig, "dbits.") == names(srd, "dbits."),
          "split digit board's dbits are the MPRANGED closer's nets (dbits.<di>.<j>)");
    for (std::size_t comp = 0; comp < 2; ++comp) {
      libsnark::protoboard<FieldT> pc;
      auto bc = vfhe::pbgen::lattigo::gen_board_relin_multip_combine<FieldT>(
          pc, N, d, /*isQ=*/true, B, pow2, FieldT::zero(), FieldT::one(), psi);
      const auto sc = vfhe::pbgen::add_connect<FieldT>(pc, bc, comp, nullptr, N);
      libsnark::protoboard<FieldT> px;
      auto bx = vfhe::pbgen::lattigo::gen_board_wide_range<FieldT>(px, 2 * N, B, mbit);
      const auto sx = vfhe::pbgen::add_connect<FieldT>(px, bx, "xbits", N);
      std::set<std::string> want;
      for (const auto &nm : names(sx, "xbits."))
        if (nm.rfind("xbits." + std::to_string(comp) + ".", 0) == 0) want.insert(nm);
      check(!want.empty() && names(sc, "xbits.") == want,
            "split combine (comp " + std::to_string(comp) +
                ") xbits are the MPRANGEX closer's nets (xbits.<comp>.<j>)");
    }
  }

  // ---- B1/B2: the BSGS lazy-QP combine, baby and giant forms ------------------
  // Baby: out = SUM partial + P*c0 (Q factors only; P*c0 == 0 mod p_j). Giant: the
  // accumulate operand KS_lazy(tmp1) + tmp0, a UNIT c_in on EVERY factor -- its P
  // half is real, and a board without it (the baby form) cannot publish that value.
  {
    const std::size_t d = 2;
    std::vector<std::vector<std::uint64_t>> part(d, std::vector<std::uint64_t>(N));
    std::vector<std::uint64_t> cin(N);
    for (auto &v : part) for (auto &x : v) x = lcg(seed) % p;
    for (auto &x : cin) x = lcg(seed) % p;
    auto build = [&](bool with_cin, FieldT coef, bool tamper) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_baby_combine<FieldT>(pb, N, d, with_cin, coef);
      for (std::size_t i = 0; i < d; ++i)
        for (std::size_t m = 0; m < N; ++m) pb.val(bd.partial[i][m]) = FieldT(part[i][m]);
      for (std::size_t m = 0; m < N; ++m) {
        FieldT acc = FieldT(part[0][m]) + FieldT(part[1][m]);
        if (with_cin) {
          pb.val(bd.cin[m]) = FieldT(cin[m]);
          acc += coef * FieldT(cin[m]);
        }
        pb.val(bd.out[m]) = acc;
      }
      if (tamper && with_cin) pb.val(bd.cin[3]) = pb.val(bd.cin[3]) + FieldT::one();
      const auto sc = vfhe::pbgen::add_connect<FieldT>(pb, bd, 0, nullptr, N);
      return std::make_pair(pb.is_satisfied(), sc);
    };
    const auto giant = build(true, FieldT::one(), false);
    check(giant.first, "giant BABYC (P factor): out = SUM partial + tmp0.P satisfied");
    check(!build(true, FieldT::one(), true).first,
          "giant BABYC: a substituted P-basis c_in is REJECTED");
    check(has_port(giant.second, "qp.0") && !has_port(giant.second, "out.0") &&
              has_port(giant.second, "in0.0"),
          "BABYC publishes the lazy value on qp.<c> (never the combine's out.<c>)");
    // The baby form at a P factor has no c_in wire at all, so the giant value
    // (partials + tmp0.P) is not something it can publish.
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_baby_combine<FieldT>(pb, N, d, false, FieldT::zero());
    for (std::size_t i = 0; i < d; ++i)
      for (std::size_t m = 0; m < N; ++m) pb.val(bd.partial[i][m]) = FieldT(part[i][m]);
    for (std::size_t m = 0; m < N; ++m)
      pb.val(bd.out[m]) = FieldT(part[0][m]) + FieldT(part[1][m]) + FieldT(cin[m]);
    check(!pb.is_satisfied(),
          "baby BABYC at a P factor cannot publish the giant operand (why the giant form exists)");
  }

  // ---- B3/B4: the one-polynomial plaintext multiply --------------------------
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_plainop<FieldT>(pb, N, /*ctSize=*/1, true);
    const std::uint64_t scalar = 1234567;
    for (std::size_t m = 0; m < N; ++m) {
      const std::uint64_t a = lcg(seed) % p;
      pb.val(bd.a[m]) = FieldT(a);
      pb.val(bd.pt[m]) = FieldT(scalar);
      pb.val(bd.c[m]) = FieldT(a) * FieldT(scalar);
    }
    check(pb.is_satisfied(), "PMUL_C1: r = a * scalar on ONE polynomial satisfied");
    const auto sc = vfhe::pbgen::add_connect<FieldT>(pb, bd, N);
    check(sc.valid && has_port(sc, "in0.0") && !has_port(sc, "in0.1") && has_port(sc, "out.0"),
          "PMUL_C1 has one operand component (no zero second polynomial to publish)");
    pb.val(bd.pt[2]) = FieldT(scalar + 1);
    check(!pb.is_satisfied(), "PMUL_C1: a different scale factor on one coefficient is REJECTED");
    // Composition (B4): ModUp's V[1] lift (component 1) is the scaling's operand and
    // the scaled value is what the key-switch digit boards decompose.
    const std::uint32_t mu = (1u << 24) + 50, pm = (1u << 24) + 51, ks = (1u << 24) + 52;
    auto chain = [&](const vfhe::PortValues &scaled_seen_by_ks) {
      vfhe::ChainVerifier cv;
      cv.load_edges({vfhe::ChainEdge{mu, pm, 1, 1, 1, 0, ""},
                     vfhe::ChainEdge{pm, ks, 2, 1, 0, -1, ""}});
      cv.observe(mu, 0, "out.1", vfhe::PortDir::Out, {5, 0});
      cv.observe(pm, 0, "in0.0", vfhe::PortDir::In, {5, 0});
      cv.observe(pm, 0, "out.0", vfhe::PortDir::Out, {7, 0});
      cv.observe(ks, 0, "in1.0", vfhe::PortDir::In, scaled_seen_by_ks);
      return cv.check();
    };
    const auto good = chain({7, 0});
    check(good.ok() && good.matched == 2 && good.unobserved == 0,
          "ModUp.out.1 -> PMUL_C1 -> key-switch in1.0 composes");
    check(!chain({8, 0}).ok(), "a key-switch decomposing an unscaled/other value CONFLICTS");
  }

  // ---- Lattigo rotate: c_in[1] pinned to zero --------------------------------
  // The rotated ciphertext is (phi(c0 + ks0), phi(ks1)); the board's result reads
  // res[1] = c_in[1] + ks[1], and c_in[1] is published as Advice (never compared).
  // Without a zero constraint the prover could add any polynomial to the rotated c1.
  {
    const std::size_t Lq = 2;
    const std::vector<std::uint64_t> digit_primes = {p, p};
    const std::int64_t offset = 1;
    for (int base_relin = 0; base_relin < 2; ++base_relin) {
      libsnark::protoboard<FieldT> pb;
      auto bd = base_relin
                    ? vfhe::pbgen::lattigo::gen_board_relin<FieldT>(
                          pb, N, ctSize, /*fi=*/0, /*is_p_factor=*/false, Lq, p, psi,
                          psi.inverse(), digit_primes.data())
                    : vfhe::pbgen::lattigo::gen_board_rotate<FieldT>(
                          pb, N, ctSize, /*fi=*/0, /*is_p_factor=*/false, Lq, p, psi,
                          psi.inverse(), digit_primes.data(), offset);
      // Honest witness for the all-zero input ciphertext: every wire is zero except
      // the comparator scratch, which the bindings fill from the (zero) shared bits.
      const std::vector<std::uint64_t> zeros(N, 0);
      for (auto &b : bd.md_bind) if (b) b->assign_bits_from_shared(zeros.data());
      for (auto &b : bd.mu_bind) if (b) b->assign_bits_from_shared(zeros.data());
      if (bd.mu_bind_diag) bd.mu_bind_diag->assign_bits_from_shared(zeros.data());
      pb.val(bd.inv_p) = FieldT(1);
      const std::string tag = base_relin ? "relin" : "Lattigo rotate";
      check(pb.is_satisfied(), tag + ": honest all-zero witness satisfied");
      // Dishonest: c_in[1] gets 1 at one coefficient and the output absorbs it, so
      // the result constraint res[1][s] = c_in[1][idx[s]] + ks[1][idx[s]] still holds.
      const std::vector<std::uint64_t> idx =
          base_relin ? std::vector<std::uint64_t>()
                     : vfhe::pbgen::lattigo_rotate_index(N, offset);
      const std::size_t src = 3;
      std::size_t dst = src;
      if (!base_relin)
        for (std::size_t s = 0; s < N; ++s)
          if (idx[s] == src) dst = s;
      pb.val(bd.cin_arr[1][src]) = FieldT(1);
      pb.val(bd.res_arr[1][dst]) = FieldT(1);
      if (base_relin)
        check(pb.is_satisfied(),
              "relin: c_in[1] is the input's c1 (a boundary), so it may be nonzero");
      else
        check(!pb.is_satisfied(),
              "Lattigo rotate: a nonzero c_in[1] (prover-chosen rotated c1) is REJECTED");
      if (!base_relin) {
        const auto sc = vfhe::pbgen::add_connect<FieldT>(
            pb, bd, /*fi=*/0, vfhe::pbgen::KsIn::Rotate, "k", N);
        bool noted = false;
        for (const auto &pt : sc.ports)
          if (pt.name == "cin.1")
            noted = pt.pinned_by.find("constrained to zero") != std::string::npos;
        check(sc.valid && noted, "Lattigo rotate: cin.1's Advice note names the zero constraint");
      }
    }
  }

  std::cout << (g_fail ? "FAILED (" : "PASSED (") << g_fail << " failure(s))\n";
  return g_fail ? 1 : 0;
}
