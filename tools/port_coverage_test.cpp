// port_coverage_test — does every board account for every public wire?
//
// A board's statement is entirely public: the verifier sees all of it, and the
// proof says only that the constraints hold over it. It says nothing about where
// any of it came from. So each public element needs somebody to pin it, and a port
// map is the declaration of who — boundary wires by agreement with the neighbouring
// proof, constants by the caller, advice by another proof.
//
// Historically a port map listed only the boundary wires, which made "nobody pins
// this" and "another proof pins this" the same thing: absence. Four separate
// unbound constants (a mulcp plaintext, rescale's dropped prime and scale factor,
// the evaluation key) each survived until somebody happened to read the right
// generator. This test closes that by construction: it builds each board, asks
// whether its ports TILE the statement, and fails if any element is unclaimed or
// claimed twice.
//
// A gap here is not a style problem. It is a public input that no proof and no
// caller is committed to, which is exactly the shape every one of those bugs had.

#include "vfhe/ConnectSpec.h"
#include "vfhe/PsiDerive.h"
#include "vfhe/TraceLayout.h"
#include "vfhe/protoboard_generator_Lattigo.h"
#include "vfhe/protoboard_generator_SEAL.h"

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using Fp = Fp_b28_template_pp<LWE::B28FpParamsBase12>;
using FieldT = libff::Fr<Fp>;
using vfhe::pbgen::RegionMember;
using vfhe::pbgen::RegionSrcMap;

namespace {

int g_fail = 0;

// The invariant under test is COVERAGE: every public wire claimed by exactly one
// port. `valid` is a different property -- whether the spec can be chained at all
// -- and some boards are legitimately unchainable (a key-switch P factor produces
// no ciphertext, so it has no same-field boundary and contributes no
// observations). It is reported, not required.
void report(const std::string &board, const vfhe::ConnectSpec &s) {
  if (!s.total) ++g_fail;
  std::cout << (s.total ? "  ok   " : "  FAIL ") << board << ": "
            << vfhe::connect_coverage_report(s)
            << (s.valid ? "" : "  [not chainable]") << "\n";
}

}  // namespace

// Coverage is a property of the board STRUCTURE, not of the ring degree -- but
// "should generalise" is not evidence, and the real keys bake at N = 2^13. Running
// every board at several N keeps a size-dependent port (a bit array whose width
// tracks the prime, a slice computed from N) from tiling only at the size the test
// happens to use.
static int run_all(std::size_t N, std::size_t ctSize);

int main() {
  Fp::init_public_params();
  int rc = 0;
  for (std::size_t N : {std::size_t{8}, std::size_t{16}, std::size_t{64}}) {
    std::cout << "\n===== N = " << N << " =====\n";
    rc |= run_all(N, 2);
  }
  return rc;
}

static int run_all(std::size_t N, std::size_t ctSize) {
  g_fail = 0;
  // A prime from the catalog's native bucket, and its matching 2N-th root, so the
  // NTT-bearing boards build the same wiring the prover does.
  const std::uint64_t q = LWE::B28FpParamsBase12::p_int;
  const FieldT psi(vfhe::derive_psi_seal(N, q));

  std::cout << "port coverage (N=" << N << " ctSize=" << ctSize << ")\n";

  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_add<FieldT>(pb, N, ctSize);
    report("add", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_mul<FieldT>(pb, N);
    report("mul", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_plainop<FieldT>(pb, N, ctSize, true);
    report("mulcp", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_plainop<FieldT>(pb, N, ctSize, false);
    report("addcp", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_negate<FieldT>(pb, N, ctSize);
    report("negate", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_modswitch<FieldT>(pb, N, ctSize);
    report("modswitch", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_rescale<FieldT>(pb, N, psi, q, 32);
    report("rescale", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    // The region board the compiler emits for the running example, and the
    // universal superset key every non-admitted op falls back to.
    const std::vector<RegionMember> members = {
        RegionMember::Addcp, RegionMember::Negate, RegionMember::Add,
        RegionMember::Mulcp, RegionMember::Mul};
    const RegionSrcMap edges = {{-1}, {0}, {1, -1}, {2}, {3, 3}};
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::gen_board_region<FieldT>(pb, N, ctSize, members, edges);
    report("region", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    // The two shapes the compiler actually emits for ToyRegionOnly. Synthetic
    // shapes are not a substitute: these have TWO plaintext members and an
    // aliased-operand addcp, neither of which the generic example exercises.
    const std::vector<RegionMember> r1 = {
        RegionMember::Addcp, RegionMember::Add, RegionMember::Add,
        RegionMember::Add, RegionMember::Mul};
    const RegionSrcMap e1 = {{-1}, {0, -1}, {1, 1}, {2, 2}, {3, 3}};
    libsnark::protoboard<FieldT> pb1;
    auto b1 = vfhe::pbgen::gen_board_region<FieldT>(pb1, N, ctSize, r1, e1);
    report("region(real: addcp,add,add,add,mul)",
           vfhe::pbgen::add_connect<FieldT>(pb1, b1, N));

    const std::vector<RegionMember> r2 = {
        RegionMember::Addcp, RegionMember::Addcp, RegionMember::Add,
        RegionMember::Add, RegionMember::Mul};
    const RegionSrcMap e2 = {{-1}, {0}, {1, 1}, {2, 2}, {3, 3}};
    libsnark::protoboard<FieldT> pb2;
    auto b2 = vfhe::pbgen::gen_board_region<FieldT>(pb2, N, ctSize, r2, e2);
    report("region(real: addcp,addcp,add,add,mul)",
           vfhe::pbgen::add_connect<FieldT>(pb2, b2, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::gen_board_universal<FieldT>(pb, N, ctSize);
    report("universal", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    // The key-switch board, base factor and special-prime factor. This is where
    // the EVALUATION KEY lives -- a public input by design, so that one CRS is
    // key-agnostic, which is exactly why nothing in the proof says the prover
    // used the client's evk rather than one of its own choosing.
    const std::size_t Lq = 2;
    const FieldT psi_inv = psi.inverse();
    // Per-digit primes. Required on BOTH backends: they set each binding's bit
    // width, and only the WRAP is centering-specific. Deliberately WIDER than the
    // special prime `q` here, because that is the case the SEAL path used to get
    // wrong -- a digit decomposed at the special prime's width loses its top bit.
    const std::uint64_t digit_primes[2] = {q, (std::uint64_t{1} << 33) - 9};
    for (int pf = 0; pf < 2; ++pf) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::seal::gen_board_relin<FieldT>(
          pb, N, ctSize, /*fi=*/0, /*is_p_factor=*/pf != 0, Lq, q, psi, psi_inv,
          digit_primes);
      const auto s = vfhe::pbgen::add_connect<FieldT>(
          pb, bd, /*fi=*/0, vfhe::pbgen::KsIn::Relin,
          /*key_id=*/"relin__test", Lq);
      report(pf ? "relin(P factor)" : "relin(base factor)", s);
      // THE DIAGONAL DIGIT. Factor fi takes digit fi from its boundary target
      // rather than from a restatement, so needs_ntt skips it and there is no
      // mubind[fi] on this board -- but mu_gs_diag + mu_bind_diag DO decompose it
      // (from INTT of that target), and those bits are the same integer every
      // other factor restates as digit fi. They must therefore be SHARED and
      // named "mubind.<fi>", or they sit off the cross-prime net and two things
      // break at once: the bits the other factors agree on are pinned only to
      // each other rather than to the digit the key-switch consumed, and a
      // key-switch at Lq = 1 -- where the only Q factor IS the diagonal -- has no
      // second restater at all, so its mod-up tie never happens.
      //
      // Checked structurally because the failure is silent: the run still
      // verifies, and the only symptom is a line in the verify report saying some
      // shared values were "restated by only one proof".
      if (!pf) {
        bool shared_diag = false, stale_name = false;
        for (const auto &p : s.ports) {
          if (p.name.rfind("mubind.0.bits.", 0) == 0 &&
              p.cls == vfhe::PortClass::Shared)
            shared_diag = true;
          if (p.name.rfind("mubind_d", 0) == 0) stale_name = true;
        }
        if (!shared_diag || stale_name) ++g_fail;
        std::cout << ((shared_diag && !stale_name) ? "  ok   " : "  FAIL ")
                  << "relin(base factor): the diagonal digit's bits are SHARED "
                     "under mubind.<fi>\n";
      }
      // THE MOD-UP CENTERING DECISION. SEAL's mod-up is not centered, so its
      // digit binding takes wrap_modulus = 0 and no wrap variable exists at all
      // -- the digit is bound EXACTLY and there is nothing to constrain. That is
      // asserted here so the Lattigo assertion below has a control: if this ever
      // grows a wrap, it needs the comparator too.
      for (const auto &b : bd.mu_bind) {
        if (!b) continue;
        const bool exact = b->wrap_modulus == 0 && b->wrap.size() == 0;
        if (!exact) ++g_fail;
        std::cout << (exact ? "  ok   " : "  FAIL ")
                  << "relin(SEAL): mod-up digit binds EXACTLY (no wrap)\n";
        break;
      }
    }
  }
  {
    // Lattigo's mod-up IS centered, so the digit binding carries a wrap -- and
    // that wrap is the CENTERING decision, not rescale's sanctioned +/-1-prime
    // rounding slack. Left free it is a private per-board witness on an Advice
    // port, so nothing (no net, no verifier check) stops a prover from choosing
    // wrap=1 at one factor and wrap=0 at another for the same coefficient: the
    // factors then base-extend integers differing by q_J while every per-factor
    // proof still verifies.
    //
    // Structural, for the same reason as the diagonal digit above: an honest run
    // is completely unaffected, so nothing in any report goes red if these flags
    // are dropped. The threshold value is part of the assertion because it is
    // read off Lattigo (DecomposeAndSplit's alpha=1 branch negates on
    // `coeff >= q_J>>1`) and differs by one from the gadget's legacy default
    // `q_J - (q_J>>1)` -- a difference that shows up on one coefficient value in
    // q_J, i.e. never in a test that does not name it.
    const std::size_t Lq = 2;
    const std::uint64_t digit_primes[2] = {q, (std::uint64_t{1} << 33) - 9};
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_relin<FieldT>(
        pb, N, ctSize, /*fi=*/0, /*is_p_factor=*/false, Lq, q, psi,
        psi.inverse(), digit_primes);
    bool any = false, all_ok = true;
    for (std::size_t J = 0; J < bd.mu_bind.size(); ++J) {
      const auto &b = bd.mu_bind[J];
      if (!b || b->wrap_modulus == 0) continue;
      any = true;
      const bool ok = b->constrain_wrap && b->constrain_range &&
                      b->effective_threshold() == (digit_primes[J] >> 1);
      if (!ok) {
        all_ok = false;
        std::cout << "         digit " << J << ": constrain_wrap="
                  << b->constrain_wrap << " constrain_range="
                  << b->constrain_range << " threshold="
                  << b->effective_threshold() << " want "
                  << (digit_primes[J] >> 1) << "\n";
      }
    }
    if (!any || !all_ok) ++g_fail;
    std::cout << ((any && all_ok) ? "  ok   " : "  FAIL ")
              << "relin(Lattigo): centered mod-up CONSTRAINS its wrap "
                 "(comparator + range) at Lattigo's q_J>>1 threshold\n";
  }
  {
    // rotate: the same key-switch core, but do_perm allocates in_c0/in_c1 for the
    // automorphism. A distinct construction path, so distinct coverage.
    const std::size_t Lq = 2;
    libsnark::protoboard<FieldT> pb;
    const std::uint64_t rot_digit_primes[2] = {q, (std::uint64_t{1} << 33) - 9};
    auto bd = vfhe::pbgen::seal::gen_board_rotate<FieldT>(
        pb, N, ctSize, /*fi=*/0, /*is_p_factor=*/false, Lq, q, psi,
        psi.inverse(), /*galois_elt=*/3, rot_digit_primes);
    report("rotate(do_perm)",
           vfhe::pbgen::add_connect<FieldT>(pb, bd, /*fi=*/0,
                                            vfhe::pbgen::KsIn::Rotate,
                                            /*key_id=*/"rotate__test.g3", Lq));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::seal::gen_board_rescale_dropped<FieldT>(
        pb, N, ctSize, psi.inverse(), 32, q);
    report("rescale_dropped", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }

  // ---- The bootstrap boards. ----------------------------------------------
  // These carry the densest non-boundary statements in the system -- the
  // evaluation key, the digit and CRT bit decompositions, the divide-and-round
  // intermediates -- so they are where an unclaimed wire is easiest to leave and
  // hardest to notice by reading.
  {
    const std::uint64_t q0 = 576475045954584577ULL;
    for (int prod = 0; prod < 2; ++prod) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_modup<FieldT>(
          pb, N, prod != 0, q0, psi, /*strict=*/prod == 0);
      report(prod ? "modup(producing)" : "modup(consuming)",
             vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
    }
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_sub<FieldT>(pb, N, ctSize);
    report("sub", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_intt<FieldT>(pb, N, ctSize,
                                                           psi.inverse());
    report("intt", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  for (int c0 = 0; c0 < 2; ++c0) {
    // Baby rotation's combine: d digit partials in, the QP-basis rotated result
    // out, plus P*c0 on component 0. The expensive half is the existing digit
    // board, so this is the whole marginal cost of proving a baby rotation.
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_baby_combine<FieldT>(
        pb, N, /*d=*/3, /*with_cin=*/c0 == 0, FieldT::one());
    std::vector<std::uint64_t> ridx2(N);
    for (std::size_t m = 0; m < N; ++m) ridx2[m] = (m * 5 + 3) % N;
    report(c0 == 0 ? "baby_combine(comp 0, +P*c0)" : "baby_combine(comp 1)",
           vfhe::pbgen::add_connect<FieldT>(pb, bd, (std::size_t)c0, ridx2.data(), N));
  }
  {
    // FUSED inner sum: the rotation is inside, so the operands it used to take as
    // public inputs -- the hoisted baby rotations, which NO proof produces -- no
    // longer cross a proof boundary at all.
    const std::size_t K = 2, dg = 2, Bdi = 8;
    std::vector<std::size_t> Bd(dg, Bdi);
    std::vector<std::vector<FieldT>> pow2d(dg, std::vector<FieldT>(Bdi, FieldT::one()));
    std::vector<FieldT> grpHalf(dg, FieldT::zero());
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_lintrans_fused<FieldT>(
        pb, N, K, dg, ctSize, Bd, pow2d, grpHalf, FieldT::one());
    report("lintrans(fused)",
           vfhe::pbgen::add_connect<FieldT>(pb, bd, N, "LINTRANS_STEP0_N2_LIMB_0_Q0_28"));
  }
  {
    const std::size_t K = 2;
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_lineartransform<FieldT>(pb, N, ctSize, K);
    report("lineartransform",
           vfhe::pbgen::add_connect<FieldT>(pb, bd, N, "LINTRANS_STEP0_N2_LIMB_0_Q0_28"));
  }
  {
    const std::size_t G = 2;
    std::vector<std::vector<std::size_t>> idx(G, std::vector<std::size_t>(N));
    for (std::size_t g = 0; g < G; ++g)
      for (std::size_t m = 0; m < N; ++m) idx[g][m] = (m + g) % N;
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_permaccum<FieldT>(pb, N, ctSize, G,
                                                                idx);
    report("permaccum", vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
  }
  {
    const std::size_t d = 2, B = 8;
    std::vector<FieldT> pow2(B, FieldT::one()), pow2d1(8, FieldT::one());
    std::vector<std::size_t> Bd(d, 8);
    std::vector<std::vector<FieldT>> pow2d(d, pow2d1);
    std::vector<FieldT> grpHalf(d, FieldT::zero());
    std::vector<std::uint64_t> ridx(N);
    for (std::size_t m = 0; m < N; ++m) ridx[m] = m;
    // The evk net's key identity. Real dispatches pass the topology key; any fixed
    // string does here, since coverage is about the port map TILING the statement.
    const std::string kKeyId = "MPKS_L4_P2_D2_LIMB_0_Q0_28";
    // THE SWITCHED POLYNOMIAL MUST BE A BOUNDARY PORT ON THE DIAGONAL BOARD.
    //
    // Without it the digits are bound only to their own shared bits and to each
    // other, so the key-switch proves "there exist digits D such that prod =
    // sum NTT(D_i)*evk_i" -- a prover picks D and the output follows. This is the
    // same regression §4 guards for the circuit relin ("the diagonal digit's bits
    // are SHARED under mubind.<fi>"), in the family that never had the tie: silent
    // on an honest run, because everything still agrees with everything.
    for (int pf = 0; pf < 2; ++pf) {
      libsnark::protoboard<FieldT> pb;
      // A Q factor is native to digit fi/nP; a P factor is in no group.
      const int diag = pf == 0 ? 0 : -1;
      auto bd = vfhe::pbgen::lattigo::gen_board_relin_multip<FieldT>(
          pb, N, d, ctSize, /*isQ=*/pf == 0, B, pow2, FieldT::zero(),
          pf == 0 ? FieldT::one() : FieldT::zero(), psi, Bd, pow2d, grpHalf,
          ridx.data(), diag);
      const auto spec = vfhe::pbgen::add_connect<FieldT>(pb, bd, N, kKeyId);
      report(pf ? "mpks(P factor)" : "mpks(Q factor)", spec);
      const bool has_in1 = spec.find("in1.0") != nullptr;
      if (pf == 0) {
        if (!has_in1) ++g_fail;
        std::cout << (has_in1 ? "  ok   " : "  FAIL ")
                  << "mpks(Q factor): the switched polynomial is a BOUNDARY port "
                     "(in1.0), not advice\n";
      } else {
        if (has_in1) ++g_fail;
        std::cout << (has_in1 ? "  FAIL " : "  ok   ")
                  << "mpks(P factor): no diagonal, so no in1.0 to claim\n";
      }
    }
    for (int dg = 0; dg < 2; ++dg) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_relin_multip_digit<FieldT>(
          pb, N, ctSize, 8, pow2d1, FieldT::zero(), psi, /*is_diag=*/dg == 0);
      const auto spec =
          vfhe::pbgen::add_connect<FieldT>(pb, bd, /*di=*/0, kKeyId, N);
      report(dg == 0 ? "mpks(digit, diagonal)" : "mpks(digit, extended)", spec);
      const bool has_in1 = spec.find("in1.0") != nullptr;
      const bool want = dg == 0;
      if (has_in1 != want) ++g_fail;
      std::cout << (has_in1 == want ? "  ok   " : "  FAIL ")
                << "mpks(digit): in1.0 present exactly on the diagonal board\n";
    }
    for (int pf = 0; pf < 2; ++pf) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_relin_multip_combine<FieldT>(
          pb, N, d, /*isQ=*/pf == 0, B, pow2, FieldT::zero(),
          pf == 0 ? FieldT::one() : FieldT::zero(), psi);
      report(pf ? "mpks(combine, P)" : "mpks(combine, Q)",
             vfhe::pbgen::add_connect<FieldT>(pb, bd, /*comp=*/0, ridx.data(), N));
    }
    for (int pf = 0; pf < 2; ++pf) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_moddown<FieldT>(
          pb, N, ctSize, /*isQ=*/pf == 0, B, pow2, FieldT::zero(),
          pf == 0 ? FieldT::one() : FieldT::zero(), psi,
          /*p_index=*/pf == 0 ? -1 : 1);
      report(pf ? "moddown(P factor)" : "moddown(Q factor)",
             vfhe::pbgen::add_connect<FieldT>(pb, bd, N));
    }
  }

  std::cout << (g_fail ? "FAILED (" : "PASSED (")
            << g_fail << " board(s) with unaccounted public wires)\n";
  return g_fail ? 1 : 0;
}
