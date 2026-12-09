// R1CS board generators for the Lattigo backend

#ifndef VFHE_PROTOBOARD_GENERATOR_LATTIGO_H
#define VFHE_PROTOBOARD_GENERATOR_LATTIGO_H

#include "vfhe/protoboard_generator_SEAL.h"

#include "vfhe/gadgets/LinearTransform_gadget.h"
#include "vfhe/gadgets/ModDownP_gadget.h"
#include "vfhe/gadgets/PermuteAccumulate_gadget.h"
#include "vfhe/gadgets/WideRangeP_gadget.h"

namespace vfhe {
namespace pbgen {
namespace lattigo {

template <typename FieldT>
AddBoard<FieldT> gen_board_add(libsnark::protoboard<FieldT> &pb, std::size_t N,
                               std::size_t ctSize) {
  AddBoard<FieldT> bd;
  const std::size_t total_vars = ctSize * N;
  bd.a.allocate(pb, total_vars, "a");
  bd.b.allocate(pb, total_vars, "b");
  bd.c.allocate(pb, total_vars, "c");
  pb.set_input_sizes(3 * total_vars);
  for (std::size_t i = 0; i < total_vars; ++i)
    pb.add_r1cs_constraint(
        libsnark::r1cs_constraint<FieldT>(bd.a[i] + bd.b[i], 1, bd.c[i]), "");
  return bd;
}

template <typename FieldT>
MulBoard<FieldT> gen_board_mul(libsnark::protoboard<FieldT> &pb, std::size_t N) {
  MulBoard<FieldT> bd;
  bd.a0.allocate(pb, N, "a0"); bd.a1.allocate(pb, N, "a1");
  bd.b0.allocate(pb, N, "b0"); bd.b1.allocate(pb, N, "b1");
  bd.c0.allocate(pb, N, "c0"); bd.c1.allocate(pb, N, "c1");
  bd.c2.allocate(pb, N, "c2");
  bd.t01.allocate(pb, N, "t01"); bd.t10.allocate(pb, N, "t10");
  pb.set_input_sizes(7 * N);
  for (std::size_t i = 0; i < N; ++i) {
    pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.a0[i], bd.b0[i], bd.c0[i]), "");
    pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.a1[i], bd.b1[i], bd.c2[i]), "");
    pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.a0[i], bd.b1[i], bd.t01[i]), "");
    pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.a1[i], bd.b0[i], bd.t10[i]), "");
    pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.t01[i] + bd.t10[i], 1, bd.c1[i]), "");
  }
  return bd;
}

template <typename FieldT>
NegateBoard<FieldT> gen_board_negate(libsnark::protoboard<FieldT> &pb,
                                     std::size_t N, std::size_t ctSize) {
  NegateBoard<FieldT> bd;
  const std::size_t total_vars = ctSize * N;
  bd.a.allocate(pb, total_vars, "a");
  bd.c.allocate(pb, total_vars, "c");
  pb.set_input_sizes(2 * total_vars);
  for (std::size_t i = 0; i < total_vars; ++i)
    pb.add_r1cs_constraint(
        libsnark::r1cs_constraint<FieldT>(bd.a[i] + bd.c[i], 1, 0), "");
  return bd;
}

template <typename FieldT>
ModswitchBoard<FieldT> gen_board_modswitch(libsnark::protoboard<FieldT> &pb,
                                           std::size_t N, std::size_t ctSize) {
  ModswitchBoard<FieldT> bd;
  const std::size_t total_vars = ctSize * N;
  bd.a.allocate(pb, total_vars, "a");
  bd.c.allocate(pb, total_vars, "c");
  pb.set_input_sizes(2 * total_vars);
  for (std::size_t i = 0; i < total_vars; ++i)
    pb.add_r1cs_constraint(
        libsnark::r1cs_constraint<FieldT>(bd.a[i] - bd.c[i], 1, 0), "");
  return bd;
}

template <typename FieldT>
PlainOpBoard<FieldT> gen_board_plainop(libsnark::protoboard<FieldT> &pb,
                                       std::size_t N, std::size_t ctSize,
                                       bool is_mul_op) {
  PlainOpBoard<FieldT> bd;
  const std::size_t ct_vars = ctSize * N;
  bd.a.allocate(pb, ct_vars, "a");
  bd.pt.allocate(pb, N, "pt");
  bd.c.allocate(pb, ct_vars, "c");
  pb.set_input_sizes(2 * ct_vars + N);
  if (is_mul_op) {
    for (std::size_t p = 0; p < ctSize; ++p)
      for (std::size_t i = 0; i < N; ++i)
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(bd.a[p * N + i], bd.pt[i],
                                              bd.c[p * N + i]),
            "");
  } else {
    for (std::size_t i = 0; i < N; ++i)
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(bd.a[i] + bd.pt[i], 1, bd.c[i]), "");
    for (std::size_t p = 1; p < ctSize; ++p)
      for (std::size_t i = 0; i < N; ++i)
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(bd.a[p * N + i], 1, bd.c[p * N + i]),
            "");
  }
  return bd;
}
template <typename FieldT>
PlainOpBoard<FieldT> gen_board_mulcp(libsnark::protoboard<FieldT> &pb,
                                     std::size_t N, std::size_t ctSize) {
  return gen_board_plainop<FieldT>(pb, N, ctSize, true);
}
template <typename FieldT>
PlainOpBoard<FieldT> gen_board_addcp(libsnark::protoboard<FieldT> &pb,
                                     std::size_t N, std::size_t ctSize) {
  return gen_board_plainop<FieldT>(pb, N, ctSize, false);
}

template <typename FieldT>
RescaleBoard<FieldT> gen_board_rescale(libsnark::protoboard<FieldT> &pb,
                                       std::size_t N, FieldT psi,
                                       std::uint64_t q_last, std::size_t u_bits) {
  return detail::gen_board_rescale<FieldT>(
      pb, N, psi, q_last, u_bits, "lattigo:DivRoundByLastModulusNTT");
}

template <typename FieldT>
RescaleDroppedBoard<FieldT> gen_board_rescale_dropped(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t ctSize,
    FieldT psi_inv, std::size_t u_bits, std::uint64_t q_last = 0) {
  return detail::gen_board_rescale_dropped<FieldT>(pb, N, ctSize, psi_inv,
                                                   u_bits, q_last);
}

template <typename FieldT>
RelinBoard<FieldT> gen_board_relin(libsnark::protoboard<FieldT> &pb,
                                   std::size_t N, std::size_t ctSize,
                                   std::size_t fi, bool is_p_factor,
                                   std::size_t Lq, std::uint64_t P_prime,
                                   FieldT psi, FieldT psi_inv,
                                   const std::uint64_t *digit_primes) {
  return detail::gen_board_relin<FieldT>(pb, N, ctSize, fi, is_p_factor, Lq,
                                         P_prime, psi, psi_inv, digit_primes,
                                         true,
                                         false, 0,
                                         nullptr,
                                         "lattigo:ModDownQPtoQ", "lattigo:DecomposeAndSplit.alpha1");
}

template <typename FieldT>
RelinBoard<FieldT> gen_board_rotate(libsnark::protoboard<FieldT> &pb,
                                    std::size_t N, std::size_t ctSize,
                                    std::size_t fi, bool is_p_factor,
                                    std::size_t Lq, std::uint64_t P_prime,
                                    FieldT psi, FieldT psi_inv,
                                    const std::uint64_t *digit_primes,
                                    const std::uint64_t *rot_idx) {
  return detail::gen_board_relin<FieldT>(pb, N, ctSize, fi, is_p_factor, Lq,
                                         P_prime, psi, psi_inv, digit_primes,
                                         true,
                                         false, 0,
                                         rot_idx,
                                         "lattigo:ModDownQPtoQ", "lattigo:DecomposeAndSplit.alpha1");
}

template <typename FieldT>
RelinBoard<FieldT> gen_board_rotate(libsnark::protoboard<FieldT> &pb,
                                    std::size_t N, std::size_t ctSize,
                                    std::size_t fi, bool is_p_factor,
                                    std::size_t Lq, std::uint64_t P_prime,
                                    FieldT psi, FieldT psi_inv,
                                    const std::uint64_t *digit_primes,
                                    std::int64_t rot_offset) {
  const std::vector<std::uint64_t> idx =
      is_p_factor ? std::vector<std::uint64_t>()
                  : pbgen::lattigo_rotate_index(N, rot_offset);
  return detail::gen_board_relin<FieldT>(pb, N, ctSize, fi, is_p_factor, Lq,
                                         P_prime, psi, psi_inv, digit_primes,
                                         true,
                                         false, 0,
                                         is_p_factor ? nullptr : idx.data(),
                                         "lattigo:ModDownQPtoQ", "lattigo:DecomposeAndSplit.alpha1");
}

template <typename FieldT>
struct SubBoard {
  libsnark::pb_variable_array<FieldT> a, b, c;
};

template <typename FieldT>
SubBoard<FieldT> gen_board_sub(libsnark::protoboard<FieldT> &pb, std::size_t N,
                               std::size_t ctSize) {
  SubBoard<FieldT> bd;
  const std::size_t total_vars = ctSize * N;
  bd.a.allocate(pb, total_vars, "a");
  bd.b.allocate(pb, total_vars, "b");
  bd.c.allocate(pb, total_vars, "c");
  pb.set_input_sizes(3 * total_vars);
  for (std::size_t i = 0; i < total_vars; ++i)
    pb.add_r1cs_constraint(
        libsnark::r1cs_constraint<FieldT>(bd.a[i] - bd.b[i], 1, bd.c[i]), "");
  return bd;
}

template <typename FieldT>
struct InttBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> in, out;
  std::vector<std::shared_ptr<GS_INTT_gadget<FieldT>>> intt;
};

template <typename FieldT>
InttBoard<FieldT> gen_board_intt(libsnark::protoboard<FieldT> &pb, std::size_t N,
                                 std::size_t ctSize, FieldT psi_inv) {
  InttBoard<FieldT> bd;
  bd.in.resize(ctSize);
  bd.out.resize(ctSize);
  bd.intt.resize(ctSize);
  for (std::size_t p = 0; p < ctSize; ++p) bd.in[p].allocate(pb, N, "intt_in");
  for (std::size_t p = 0; p < ctSize; ++p) bd.out[p].allocate(pb, N, "intt_out");
  pb.set_input_sizes(pb.num_variables());
  for (std::size_t p = 0; p < ctSize; ++p) {
    bd.intt[p] = std::make_shared<GS_INTT_gadget<FieldT>>(pb, bd.in[p], bd.out[p],
                                                          psi_inv, "intt");
    bd.intt[p]->generate_r1cs_constraints();
  }
  return bd;
}

template <typename FieldT>
struct ModUpBoard {
  libsnark::pb_variable_array<FieldT> val, eval;
  std::shared_ptr<RnsDigitBinding_gadget<FieldT>> bind;
  std::shared_ptr<CT_NTT_gadget<FieldT>> ntt_gadget;
  bool producing = false;
  // Which ciphertext component this board lifts (V[0] = 0, V[1] = 1). It names the
  // ports: every board of one ModUp shares a sub-op now, so the two components'
  // shared bits and outputs must not land on one net.
  std::size_t comp = 0;
};

// `psi` is the 2N-th root of THIS board's field: q_i's for a consuming board, q0's
// for the producing one.
//
// The PRODUCING board (F_q0) now carries the NTT too: eval = NTT(a) mod q0 is the
// lifted ciphertext's limb 0 -- a ModUp leaves the bottom limb as it was -- and it
// is published as out.<comp> at limb 0, next to the consuming boards' out.<comp> at
// their limbs. Without it the lifted ciphertext had no producer at limb 0, and every
// key-switch reading it had an unobservable limb-0 hand-off.
template <typename FieldT>
ModUpBoard<FieldT> gen_board_modup(libsnark::protoboard<FieldT> &pb,
                                   std::size_t N, bool producing,
                                   std::uint64_t q0, FieldT psi,
                                   bool strict = false) {
  ModUpBoard<FieldT> bd;
  bd.producing = producing;
  bd.comp = strict ? 1 : 0;
  const std::size_t u_bits = static_cast<std::size_t>(
      64 - __builtin_clzll(q0 > 1 ? (q0 - 1) : 1ULL));
  const std::uint64_t threshold = (q0 >> 1) + (strict ? 1ULL : 0ULL);
  bd.val.allocate(pb, N, "modup_val");
  bd.eval.allocate(pb, N, "modup_eval");
  // Producing: value == a == Σ bits·2^k in F_q0 with no wrap, so the bits must be
  // bounded by q0 here as well -- bits = a + q0 fits in u_bits whenever a is small.
  // (The consuming boards already range-check the same shared bits; this makes the
  // producing proof sound on its own rather than by courtesy of its siblings.)
  bd.bind = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
      pb, bd.val, u_bits, producing ? 0 : q0, "modup_bind",
      false, threshold,
      !producing, true,
      (strict ? "lattigo:ModUpCentered.V1"
                          : "lattigo:ModUpCentered.V0"),
      producing ? q0 : 0);
  pb.set_input_sizes(pb.num_variables());
  bd.bind->generate_r1cs_constraints();
  bd.ntt_gadget = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.val, bd.eval,
                                                          psi, "modup_ntt");
  bd.ntt_gadget->generate_r1cs_constraints();
  return bd;
}

template <typename FieldT>
struct LinTransBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> in;
  std::vector<libsnark::pb_variable_array<FieldT>> w;
  libsnark::pb_variable_array<FieldT> out;
  std::vector<libsnark::pb_variable_array<FieldT>> prod;
  std::shared_ptr<LinearTransform_gadget<FieldT>> g;
};

template <typename FieldT>
LinTransBoard<FieldT> gen_board_lineartransform(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t ctSize,
    std::size_t K) {
  LinTransBoard<FieldT> bd;
  bd.in.resize(K);
  bd.w.resize(K);
  bd.prod.resize(K);
  for (std::size_t k = 0; k < K; ++k) bd.in[k].allocate(pb, ctSize * N, "lt_in");
  for (std::size_t k = 0; k < K; ++k) bd.w[k].allocate(pb, N, "lt_w");
  bd.out.allocate(pb, ctSize * N, "lt_out");
  pb.set_input_sizes(pb.num_variables());
  for (std::size_t k = 0; k < K; ++k) bd.prod[k].allocate(pb, ctSize * N, "lt_prod");
  bd.g = std::make_shared<LinearTransform_gadget<FieldT>>(pb, bd.in, bd.out, bd.w,
                                                          bd.prod, N, ctSize, "lt");
  bd.g->generate_r1cs_constraints();
  return bd;
}

template <typename FieldT>
struct LinTransFusedBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> modup_in;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> dbits;
  std::vector<std::vector<std::vector<libsnark::pb_variable_array<FieldT>>>> evk;
  std::vector<libsnark::pb_variable_array<FieldT>> w;
  std::vector<libsnark::pb_variable_array<FieldT>> out;
  std::vector<libsnark::pb_variable_array<FieldT>> operands;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> mac;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> wprod;
  std::vector<std::shared_ptr<CT_NTT_gadget<FieldT>>> ntt;
  std::vector<std::vector<std::shared_ptr<KeyswitchMAC_gadget<FieldT>>>> macg;
};

template <typename FieldT>
LinTransFusedBoard<FieldT> gen_board_lintrans_fused(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t K, std::size_t d,
    std::size_t ctOut, const std::vector<std::size_t> &Bd,
    const std::vector<std::vector<FieldT>> &pow2d,
    const std::vector<FieldT> &grpHalf_q, FieldT psi) {
  LinTransFusedBoard<FieldT> bd;
  libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
  bd.modup_in.resize(d); bd.dbits.resize(d); bd.evk.resize(K);
  bd.w.resize(K); bd.out.resize(ctOut);

  for (std::size_t i = 0; i < d; ++i) bd.modup_in[i].allocate(pb, N, "fl_modup_in");
  for (std::size_t i = 0; i < d; ++i) {
    bd.dbits[i].resize(N);
    for (std::size_t sIdx = 0; sIdx < N; ++sIdx)
      bd.dbits[i][sIdx].allocate(pb, Bd[i], "fl_dbits");
  }
  for (std::size_t k = 0; k < K; ++k) {
    bd.evk[k].resize(d);
    for (std::size_t i = 0; i < d; ++i) {
      bd.evk[k][i].resize(ctOut);
      for (std::size_t c = 0; c < ctOut; ++c) bd.evk[k][i][c].allocate(pb, N, "fl_evk");
    }
  }
  for (std::size_t k = 0; k < K; ++k) bd.w[k].allocate(pb, N, "fl_w");
  for (std::size_t c = 0; c < ctOut; ++c) bd.out[c].allocate(pb, N, "fl_out");
  pb.set_input_sizes(pb.num_variables());

  bd.operands.resize(d);
  for (std::size_t i = 0; i < d; ++i) bd.operands[i].allocate(pb, N, "fl_operands");
  bd.ntt.resize(d);
  for (std::size_t i = 0; i < d; ++i) {
    bd.ntt[i] = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.modup_in[i],
                                                        bd.operands[i], psi, "fl_ntt");
    bd.ntt[i]->generate_r1cs_constraints();
  }
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t sIdx = 0; sIdx < N; ++sIdx) {
      libsnark::linear_combination<FieldT> rec;
      for (std::size_t b = 0; b < Bd[i]; ++b) {
        libsnark::linear_combination<FieldT> lc;
        lc.add_term(bd.dbits[i][sIdx][b], FieldT::one());
        lc.add_term(ONE_VAR, -FieldT::one());
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(bd.dbits[i][sIdx][b], lc, {}), "");
        rec.add_term(bd.dbits[i][sIdx][b], pow2d[i][b]);
      }
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(
              rec - grpHalf_q[i] * ONE_VAR - bd.modup_in[i][sIdx], ONE_VAR, {}), "");
    }

  bd.mac.resize(K); bd.wprod.resize(K); bd.macg.resize(K);
  for (std::size_t k = 0; k < K; ++k) {
    bd.mac[k].resize(ctOut); bd.wprod[k].resize(ctOut); bd.macg[k].resize(ctOut);
    for (std::size_t c = 0; c < ctOut; ++c) {
      bd.mac[k][c].allocate(pb, N, "fl_mac");
      bd.wprod[k][c].allocate(pb, N, "fl_wprod");
      std::vector<libsnark::pb_variable_array<FieldT>> evk_kc(d);
      for (std::size_t i = 0; i < d; ++i) evk_kc[i] = bd.evk[k][i][c];
      bd.macg[k][c] = std::make_shared<KeyswitchMAC_gadget<FieldT>>(
          pb, bd.operands, evk_kc, bd.mac[k][c], d, N, "fl_mac");
      bd.macg[k][c]->generate_r1cs_constraints();
      for (std::size_t m = 0; m < N; ++m)
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(bd.mac[k][c][m], bd.w[k][m],
                                              bd.wprod[k][c][m]), "");
    }
  }
  for (std::size_t c = 0; c < ctOut; ++c)
    for (std::size_t m = 0; m < N; ++m) {
      libsnark::linear_combination<FieldT> acc;
      for (std::size_t k = 0; k < K; ++k) acc.add_term(bd.wprod[k][c][m], FieldT::one());
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(acc, ONE_VAR, bd.out[c][m]), "");
    }
  return bd;
}

template <typename FieldT>
struct PermAccumBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> in;
  libsnark::pb_variable_array<FieldT> out;
};

template <typename FieldT>
PermAccumBoard<FieldT> gen_board_permaccum(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t ctSize,
    std::size_t G, const std::vector<std::vector<std::size_t>> &idx) {
  PermAccumBoard<FieldT> bd;
  bd.in.resize(G);
  for (std::size_t g = 0; g < G; ++g) bd.in[g].allocate(pb, ctSize * N, "pa_in");
  bd.out.allocate(pb, ctSize * N, "pa_out");
  pb.set_input_sizes(pb.num_variables());
  PermuteAccumulate_gadget<FieldT> g(pb, bd.in, bd.out, idx, N, ctSize, "pa");
  g.generate_r1cs_constraints();
  return bd;
}

template <typename FieldT>
struct ModDownBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> prod, divr, ks, adv, ntt_back;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> xbits;
  std::vector<std::shared_ptr<CT_NTT_gadget<FieldT>>> ntt;
  // P factor only: adv == iNTT(prod), prod being this P prime's limb of the
  // mod-down's QP-basis INPUT. `p_index` is that prime's position in the P basis,
  // which names the operand slot its boundary port takes (see add_connect).
  std::vector<std::shared_ptr<GS_INTT_gadget<FieldT>>> pgs;
  int p_index = -1;
};

// P FACTOR (isQ == false). Used to be: adv public, `adv == Σ xbits·2^b − PHalf`,
// and nothing else -- adv was advice, the board had no boundary port at all, and
// the P factors were not even in the manifest. So nothing tied the X the Q factors
// divide by to the key-switch product it must come from: X was any number below P,
// and ks = (prod − X)·P^{-1} any of P values. Now the P factor publishes its limb of
// the INPUT (prod, NTT form) as a boundary operand and proves adv = iNTT(prod), the
// same tie RelinMultip/RelinMultipCombine make through INTT(prod).
template <typename FieldT>
ModDownBoard<FieldT> gen_board_moddown(libsnark::protoboard<FieldT> &pb,
                                       std::size_t N, std::size_t nComp,
                                       bool isQ, std::size_t B,
                                       const std::vector<FieldT> &pow2,
                                       FieldT PHalf_q, FieldT invP_q,
                                       FieldT psi, int p_index = -1) {
  ModDownBoard<FieldT> bd;
  bd.p_index = isQ ? -1 : p_index;
  bd.prod.resize(nComp); bd.divr.resize(nComp); bd.ks.resize(nComp);
  bd.adv.resize(nComp); bd.ntt_back.resize(nComp);
  bd.xbits.resize(nComp); bd.ntt.resize(nComp); bd.pgs.resize(nComp);
  for (std::size_t c = 0; c < nComp; ++c) {
    if (isQ) {
      bd.prod[c].allocate(pb, N, "md_prod");
      bd.divr[c].allocate(pb, N, "md_divr");
      bd.ks[c].allocate(pb, N, "md_ks");
    } else {
      bd.prod[c].allocate(pb, N, "md_prodP");
      bd.adv[c].allocate(pb, N, "md_adv");
    }
  }
  for (std::size_t c = 0; c < nComp; ++c) {
    bd.xbits[c].resize(N);
    for (std::size_t s = 0; s < N; ++s) bd.xbits[c][s].allocate(pb, B, "md_xbits");
  }
  pb.set_input_sizes(pb.num_variables());
  for (std::size_t c = 0; c < nComp; ++c)
    if (isQ) bd.ntt_back[c].allocate(pb, N, "md_ntt_back");
  for (std::size_t c = 0; c < nComp; ++c) {
    if (isQ) {
      bd.ntt[c] = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.divr[c],
                                                          bd.ntt_back[c], psi,
                                                          "mdntt");
      bd.ntt[c]->generate_r1cs_constraints();
      ModDownP_gadget<FieldT> md(pb, bd.xbits[c], bd.divr[c], pow2, PHalf_q, N, B,
                                 true, &bd.prod[c], &bd.ntt_back[c], &bd.ks[c],
                                 invP_q, "md");
      md.generate_r1cs_constraints();
    } else {
      bd.pgs[c] = std::make_shared<GS_INTT_gadget<FieldT>>(
          pb, bd.prod[c], bd.adv[c], psi.inverse(), "mdpgs");
      bd.pgs[c]->generate_r1cs_constraints();
      ModDownP_gadget<FieldT> md(pb, bd.xbits[c], bd.adv[c], pow2, PHalf_q, N, B,
                                 false, nullptr, nullptr, nullptr,
                                 FieldT::zero(), "md");
      md.generate_r1cs_constraints();
    }
  }
  return bd;
}

template <typename FieldT>
struct RelinMultipBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> modup_in, operands, prod_arr,
      divr_arr, cin_arr, res_arr, adv_arr, ntt_back, ks_arr;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> evk_arr;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> xbits;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> dbits;
  std::vector<std::shared_ptr<CT_NTT_gadget<FieldT>>> ntt, mdntt;
  std::vector<std::shared_ptr<KeyswitchMAC_gadget<FieldT>>> mac;
  std::vector<std::shared_ptr<GS_INTT_gadget<FieldT>>> pgs;
  // THE DIGIT THIS FACTOR IS NATIVE TO, or -1 (every P factor, and any Q factor
  // outside the digit groups). At an in-group factor the "base extension" is the
  // identity -- digit `diag_digit`'s residue mod q_fi IS the switched
  // polynomial's residue -- so `operands[diag_digit]` is that polynomial's limb in
  // NTT form and can be PUBLISHED, which is what ties the digit to the chain.
  // Same idea as gen_board_modup's `producing` side: the value is a boundary port
  // in the field where it is native, and advice everywhere else.
  int diag_digit = -1;
};

template <typename FieldT>
RelinMultipBoard<FieldT> gen_board_relin_multip(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t d,
    std::size_t ctOut, bool isQ, std::size_t B,
    const std::vector<FieldT> &pow2, FieldT PHalf_q, FieldT invP_q, FieldT psi,
    const std::vector<std::size_t> &Bd,
    const std::vector<std::vector<FieldT>> &pow2d,
    const std::vector<FieldT> &grpHalf_q, const std::uint64_t *idx,
    int diag_digit = -1) {
  RelinMultipBoard<FieldT> bd;
  bd.diag_digit = diag_digit;
  bd.modup_in.resize(d); bd.operands.resize(d);
  bd.evk_arr.assign(d, std::vector<libsnark::pb_variable_array<FieldT>>(ctOut));
  bd.prod_arr.resize(ctOut); bd.divr_arr.resize(ctOut); bd.cin_arr.resize(ctOut);
  bd.res_arr.resize(ctOut); bd.adv_arr.resize(ctOut); bd.ntt_back.resize(ctOut);
  bd.ks_arr.resize(ctOut); bd.xbits.resize(ctOut); bd.dbits.resize(d);
  bd.ntt.resize(d); bd.mdntt.resize(ctOut); bd.mac.resize(ctOut);
  bd.pgs.resize(ctOut);

  for (std::size_t i = 0; i < d; ++i) bd.modup_in[i].allocate(pb, N, "modup_in");
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t k = 0; k < ctOut; ++k) bd.evk_arr[i][k].allocate(pb, N, "evk");
  for (std::size_t k = 0; k < ctOut; ++k) bd.prod_arr[k].allocate(pb, N, "prod");
  for (std::size_t k = 0; k < ctOut; ++k) {
    bd.xbits[k].resize(N);
    for (std::size_t s = 0; s < N; ++s) bd.xbits[k][s].allocate(pb, B, "xbits");
  }
  if (isQ) {
    for (std::size_t k = 0; k < ctOut; ++k) {
      bd.divr_arr[k].allocate(pb, N, "divround");
      bd.cin_arr[k].allocate(pb, N, "c_in");
      bd.res_arr[k].allocate(pb, N, "result");
    }
  } else {
    for (std::size_t k = 0; k < ctOut; ++k) bd.adv_arr[k].allocate(pb, N, "advice");
  }
  for (std::size_t i = 0; i < d; ++i) {
    bd.dbits[i].resize(N);
    for (std::size_t s = 0; s < N; ++s) bd.dbits[i][s].allocate(pb, Bd[i], "dbits");
  }
  // PUBLIC, because this one is the switched polynomial and has to be compared
  // against the proof that produced it. Allocated BEFORE set_input_sizes for that
  // reason and for no other; the remaining operands stay auxiliary. It costs N
  // statement elements and NO constraints -- the CT_NTT that defines it is already
  // on the board.
  if (diag_digit >= 0 && static_cast<std::size_t>(diag_digit) < d)
    bd.operands[diag_digit].allocate(pb, N, "operands_diag");
  pb.set_input_sizes(pb.num_variables());

  for (std::size_t i = 0; i < d; ++i) {
    if (static_cast<int>(i) != diag_digit) bd.operands[i].allocate(pb, N, "operands");
    bd.ntt[i] = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.modup_in[i],
                                                        bd.operands[i], psi, "ntt");
    bd.ntt[i]->generate_r1cs_constraints();
  }
  for (std::size_t k = 0; k < ctOut; ++k) {
    std::vector<libsnark::pb_variable_array<FieldT>> evk_k(d);
    for (std::size_t i = 0; i < d; ++i) evk_k[i] = bd.evk_arr[i][k];
    bd.mac[k] = std::make_shared<KeyswitchMAC_gadget<FieldT>>(
        pb, bd.operands, evk_k, bd.prod_arr[k], d, N, "mac");
    bd.mac[k]->generate_r1cs_constraints();
  }

  if (isQ) {
    libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
    for (std::size_t k = 0; k < ctOut; ++k) {
      bd.ntt_back[k].allocate(pb, N, "ntt_back");
      bd.ks_arr[k].allocate(pb, N, "ks");
      bd.mdntt[k] = std::make_shared<CT_NTT_gadget<FieldT>>(
          pb, bd.divr_arr[k], bd.ntt_back[k], psi, "mdntt");
      bd.mdntt[k]->generate_r1cs_constraints();
      for (std::size_t s = 0; s < N; ++s) {
        libsnark::linear_combination<FieldT> rec;
        for (std::size_t b = 0; b < B; ++b) {
          libsnark::linear_combination<FieldT> lc;
          lc.add_term(bd.xbits[k][s][b], FieldT::one());
          lc.add_term(ONE_VAR, -FieldT::one());
          pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.xbits[k][s][b], lc, {}), "");
          rec.add_term(bd.xbits[k][s][b], pow2[b]);
        }
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(rec - PHalf_q * ONE_VAR - bd.divr_arr[k][s], ONE_VAR, {}), "");
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(invP_q, bd.prod_arr[k][s] - bd.ntt_back[k][s], bd.ks_arr[k][s]), "");
        const std::size_t p = (std::size_t)idx[s];
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(bd.cin_arr[k][p] + bd.ks_arr[k][p], ONE_VAR, bd.res_arr[k][s]), "");
      }
    }
  }

  {
    libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
    for (std::size_t i = 0; i < d; ++i)
      for (std::size_t s = 0; s < N; ++s) {
        libsnark::linear_combination<FieldT> rec;
        for (std::size_t b = 0; b < Bd[i]; ++b) {
          libsnark::linear_combination<FieldT> lc;
          lc.add_term(bd.dbits[i][s][b], FieldT::one());
          lc.add_term(ONE_VAR, -FieldT::one());
          pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.dbits[i][s][b], lc, {}), "");
          rec.add_term(bd.dbits[i][s][b], pow2d[i][b]);
        }
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(rec - grpHalf_q[i] * ONE_VAR - bd.modup_in[i][s], ONE_VAR, {}), "");
      }
  }

  if (!isQ) {
    libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
    const FieldT psi_inv = psi.inverse();
    for (std::size_t k = 0; k < ctOut; ++k) {
      bd.pgs[k] = std::make_shared<GS_INTT_gadget<FieldT>>(pb, bd.prod_arr[k], bd.adv_arr[k], psi_inv, "pgs");
      bd.pgs[k]->generate_r1cs_constraints();
      for (std::size_t s = 0; s < N; ++s) {
        libsnark::linear_combination<FieldT> rec;
        for (std::size_t b = 0; b < B; ++b) {
          libsnark::linear_combination<FieldT> lc;
          lc.add_term(bd.xbits[k][s][b], FieldT::one());
          lc.add_term(ONE_VAR, -FieldT::one());
          pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.xbits[k][s][b], lc, {}), "");
          rec.add_term(bd.xbits[k][s][b], pow2[b]);
        }
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(rec - PHalf_q * ONE_VAR - bd.adv_arr[k][s], ONE_VAR, {}), "");
      }
    }
  }
  return bd;
}

template <typename FieldT>
struct RelinMultipDigitBoard {
  libsnark::pb_variable_array<FieldT> modup_in, operands;
  std::vector<libsnark::pb_variable_array<FieldT>> evk_k, partial;
  std::vector<libsnark::pb_variable_array<FieldT>> dbits_s;
  std::shared_ptr<CT_NTT_gadget<FieldT>> ntt;
  // True when this board's factor lies in THIS digit's own prime group, i.e. the
  // base extension is the identity here and `operands` is the switched
  // polynomial's limb. See RelinMultipBoard::diag_digit.
  bool is_diag = false;
};

template <typename FieldT>
RelinMultipDigitBoard<FieldT> gen_board_relin_multip_digit(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t ctOut,
    std::size_t Bd, const std::vector<FieldT> &pow2d, FieldT grpHalf_q,
    FieldT psi, bool is_diag = false) {
  RelinMultipDigitBoard<FieldT> bd;
  bd.is_diag = is_diag;
  bd.evk_k.resize(ctOut); bd.partial.resize(ctOut); bd.dbits_s.resize(N);
  bd.modup_in.allocate(pb, N, "modup_in");
  for (std::size_t k = 0; k < ctOut; ++k) bd.evk_k[k].allocate(pb, N, "evk");
  for (std::size_t k = 0; k < ctOut; ++k) bd.partial[k].allocate(pb, N, "partial");
  for (std::size_t s = 0; s < N; ++s) bd.dbits_s[s].allocate(pb, Bd, "dbits");
  // Public only where it is the switched polynomial -- see gen_board_relin_multip.
  if (is_diag) bd.operands.allocate(pb, N, "operands_diag");
  pb.set_input_sizes(pb.num_variables());

  if (!is_diag) bd.operands.allocate(pb, N, "operands");
  bd.ntt = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.modup_in, bd.operands, psi, "ntt");
  bd.ntt->generate_r1cs_constraints();
  for (std::size_t k = 0; k < ctOut; ++k)
    for (std::size_t s = 0; s < N; ++s)
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(bd.operands[s], bd.evk_k[k][s], bd.partial[k][s]), "");
  {
    libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
    for (std::size_t s = 0; s < N; ++s) {
      libsnark::linear_combination<FieldT> rec;
      for (std::size_t b = 0; b < Bd; ++b) {
        libsnark::linear_combination<FieldT> lc;
        lc.add_term(bd.dbits_s[s][b], FieldT::one()); lc.add_term(ONE_VAR, -FieldT::one());
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.dbits_s[s][b], lc, {}), "");
        rec.add_term(bd.dbits_s[s][b], pow2d[b]);
      }
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(rec - grpHalf_q * ONE_VAR - bd.modup_in[s], ONE_VAR, {}), "");
    }
  }
  return bd;
}

template <typename FieldT>
struct RelinMultipCombineBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> partial;
  libsnark::pb_variable_array<FieldT> prod, divr, cin, res, adv, ntt_back, ks;
  std::vector<libsnark::pb_variable_array<FieldT>> xbits;
  std::shared_ptr<CT_NTT_gadget<FieldT>> mdntt;
  std::shared_ptr<GS_INTT_gadget<FieldT>> pgs;
};

template <typename FieldT>
RelinMultipCombineBoard<FieldT> gen_board_relin_multip_combine(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t d, bool isQ,
    std::size_t B, const std::vector<FieldT> &pow2, FieldT PHalf_q, FieldT invP_q,
    FieldT psi) {
  RelinMultipCombineBoard<FieldT> bd;
  libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
  bd.partial.resize(d); bd.xbits.resize(N);
  for (std::size_t i = 0; i < d; ++i) bd.partial[i].allocate(pb, N, "partial");
  bd.prod.allocate(pb, N, "prod");
  for (std::size_t s = 0; s < N; ++s) bd.xbits[s].allocate(pb, B, "xbits");
  if (isQ) { bd.divr.allocate(pb, N, "divround"); bd.cin.allocate(pb, N, "c_in"); bd.res.allocate(pb, N, "result"); }
  else { bd.adv.allocate(pb, N, "advice"); }
  pb.set_input_sizes(pb.num_variables());

  for (std::size_t s = 0; s < N; ++s) {
    libsnark::linear_combination<FieldT> lc;
    for (std::size_t i = 0; i < d; ++i) lc.add_term(bd.partial[i][s], FieldT::one());
    lc.add_term(bd.prod[s], -FieldT::one());
    pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(lc, ONE_VAR, {}), "");
  }
  if (isQ) {
    bd.ntt_back.allocate(pb, N, "ntt_back"); bd.ks.allocate(pb, N, "ks");
    bd.mdntt = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.divr, bd.ntt_back, psi, "mdntt");
    bd.mdntt->generate_r1cs_constraints();
    for (std::size_t s = 0; s < N; ++s) {
      libsnark::linear_combination<FieldT> rec;
      for (std::size_t b = 0; b < B; ++b) {
        libsnark::linear_combination<FieldT> lc;
        lc.add_term(bd.xbits[s][b], FieldT::one()); lc.add_term(ONE_VAR, -FieldT::one());
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.xbits[s][b], lc, {}), "");
        rec.add_term(bd.xbits[s][b], pow2[b]);
      }
      pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(rec - PHalf_q * ONE_VAR - bd.divr[s], ONE_VAR, {}), "");
      pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(invP_q, bd.prod[s] - bd.ntt_back[s], bd.ks[s]), "");
      pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.cin[s] + bd.ks[s], ONE_VAR, bd.res[s]), "");
    }
  } else {
    const FieldT psi_inv = psi.inverse();
    bd.pgs = std::make_shared<GS_INTT_gadget<FieldT>>(pb, bd.prod, bd.adv, psi_inv, "pgs");
    bd.pgs->generate_r1cs_constraints();
    for (std::size_t s = 0; s < N; ++s) {
      libsnark::linear_combination<FieldT> rec;
      for (std::size_t b = 0; b < B; ++b) {
        libsnark::linear_combination<FieldT> lc;
        lc.add_term(bd.xbits[s][b], FieldT::one()); lc.add_term(ONE_VAR, -FieldT::one());
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.xbits[s][b], lc, {}), "");
        rec.add_term(bd.xbits[s][b], pow2[b]);
      }
      pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(rec - PHalf_q * ONE_VAR - bd.adv[s], ONE_VAR, {}), "");
    }
  }
  return bd;
}

template <typename FieldT>
struct BabyCombineBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> partial;
  libsnark::pb_variable_array<FieldT> cin, out;
};

template <typename FieldT>
BabyCombineBoard<FieldT> gen_board_baby_combine(libsnark::protoboard<FieldT> &pb,
                                                std::size_t N, std::size_t d,
                                                bool with_cin, FieldT P_q) {
  BabyCombineBoard<FieldT> bd;
  libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
  bd.partial.resize(d);
  for (std::size_t i = 0; i < d; ++i) bd.partial[i].allocate(pb, N, "bc_partial");
  if (with_cin) bd.cin.allocate(pb, N, "bc_cin");
  bd.out.allocate(pb, N, "bc_out");
  pb.set_input_sizes(pb.num_variables());

  for (std::size_t m = 0; m < N; ++m) {
    libsnark::linear_combination<FieldT> lc;
    for (std::size_t i = 0; i < d; ++i) lc.add_term(bd.partial[i][m], FieldT::one());
    if (with_cin) lc.add_term(bd.cin[m], P_q);
    pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(lc, ONE_VAR, bd.out[m]), "");
  }
  return bd;
}

template <typename FieldT>
struct WideRangeBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> xb;
  // Prefix-comparator scratch, one chain per coefficient. Auxiliary: allocated
  // after set_input_sizes, so the published statement is the X bits alone -- which
  // is what keeps this board's port map (and therefore the Shared nets it lands on)
  // identical to the arithmetic version it replaces.
  std::vector<libsnark::pb_variable_array<FieldT>> eq;
};

// X < M, for every coefficient, BITWISE.
//
// The bits are Shared with the per-factor proofs, which pin the integer across the
// RNS factors; this board is what bounds it. The bound has to be bitwise because
// this board runs in ONE field -- the q0 slot, ~60 bits -- while M spans a whole
// special-prime product (~183 bits). The previous form asserted `X + Y == M-1`
// arithmetically with X and Y both M-wide, which over F_q0 is solvable for any X by
// choosing Y = M-1-X mod q0: it bounded nothing. See PrefixCompare.h.
//
// `mbit(k)` is bit k of M. Taking the constant as a bit accessor rather than a
// widened integer is what lets this share one comparator with RnsDigitBinding's
// 64-bit thresholds.
template <typename FieldT, typename BitFn>
WideRangeBoard<FieldT> gen_board_wide_range(libsnark::protoboard<FieldT> &pb,
                                            std::size_t n, std::size_t B,
                                            BitFn mbit) {
  WideRangeBoard<FieldT> bd;
  bd.xb.resize(n);
  bd.eq.resize(n);
  for (auto &x : bd.xb) x.allocate(pb, B, "xbits");
  pb.set_input_sizes(pb.num_variables());
  for (auto &e : bd.eq) e.allocate(pb, B, "range_eq");
  libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t b = 0; b < B; ++b) {
      libsnark::linear_combination<FieldT> bx;
      bx.add_term(bd.xb[j][b], FieldT::one());
      bx.add_term(ONE_VAR, -FieldT::one());
      pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(bd.xb[j][b], bx, {}), "");
    }
    // [X >= M] == 0.
    pb.add_r1cs_constraint(
        libsnark::r1cs_constraint<FieldT>(
            libsnark::linear_combination<FieldT>(), ONE_VAR,
            prefix_ge_constraints<FieldT>(pb, bd.xb[j], mbit, bd.eq[j], B)),
        "");
  }
  return bd;
}

}  // namespace lattigo

// ===========================================================================
// Bootstrap boards.
//
// These had no ports at all, which is why every bootstrap proof arrived at
// ChainVerifier with nothing to say: it could verify each one individually and
// still not know whether they were about the same ciphertext. The boards live in
// pbgen::lattigo but the overloads belong here, next to the other add_connect
// forms, so the port grammar stays in one file.
// ===========================================================================

// Big-field range closer (MPRANGEX / MPRANGED / MDRANGE): X[j] ∈ [0, M).
//
// The board's whole statement is the X BITS, and they are the SAME bits the
// per-factor proofs of this op already publish as Shared (mpks_nonboundary_ports'
// "xbits.<k>.<j>" and "dbits.<i>.<j>"). That naming is the entire mechanism here.
//
// WHY IT MATTERS MORE THAN ANY OTHER PORT MAP. A per-factor proof binds X mod q_i
// to those bits in its own small field; nothing in it says the bits describe an
// integer below M. Only X < M does, and no FHE prime field can range-check a
// ~nP·61-bit number, which is why this board exists in the big field at all. So if
// the range proof's bits are not tied to the factor proofs' bits, it ranges over a
// number nobody else used: every factor proof still verifies, the composition
// check still passes, and the base extension is unconstrained. The closer is the
// one proof whose whole value is in the tie.
//
// The board had NO ConnectSpec at all, so it published nothing, appeared in no
// net, and wrote no artifact -- and its bits did not meet the factor proofs
// in-process either, because a manifest line is one prover process and the range
// line is its own. It was a proof that some numbers were in range, connected to
// nothing in either direction.
//
// A Shared net is "s<op>:<port>" with no limb and no component, and every board of
// one dump buffer shares a sub-op index (bootstrap_sub_op), so these ports land on
// exactly the nets the factor lines already populate. Disagreement is a conflict;
// a range proof that never runs leaves the nets restated once, which the verifier
// reports as `shared > shared_bound` and rejects.
//
// ONE BOARD PER MANIFEST LINE, NOT PER GROUP. The values are laid out
// group-major -- group g occupies [g*per_group, (g+1)*per_group) -- so a
// key-switch's two ciphertext components, or a mod-down's nComp of them, are a
// single board with a single port map.
//
// Not a packing convenience. The port names are part of layout_fnv, which the key
// records at keygen and the verifier requires the artifact to match; the R1CS does
// not depend on which group a coefficient belongs to, so per-group boards would
// share one crs_id while presenting DIFFERENT port maps, and every group past the
// first would be rejected as `ports_unauth`. Splitting the key instead would mint
// identical multi-gigabyte big-field keys per component. One board is the only
// arrangement where the key, the layout and the proof agree.
//
// `group_base` offsets the group index: MPRANGED proves a single digit and must
// name it `dbits.<that digit>.<j>`, and each digit already has its own key (its
// "_I" token), so the differing layout is consistent with the differing crs_id.
//
// The coefficient index runs to per_group, which HECATE_MPRANGE_NCK may cut below
// N. The nets beyond it stay untied -- deliberately: that is how a capped run makes
// its own shortfall visible instead of looking complete.
template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::WideRangeBoard<FieldT> &bd,
                        const std::string &role, std::size_t per_group,
                        std::size_t group_base = 0) {
  ConnectSpec s;
  bool ok = !bd.xb.empty() && per_group != 0;
  for (std::size_t j = 0; ok && j < bd.xb.size(); ++j)
    ok &= port_of<FieldT>(s,
                          role + "." + std::to_string(group_base + j / per_group) +
                              "." + std::to_string(j % per_group),
                          PortDir::In, bd.xb[j], PortClass::Shared);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::ModUpBoard<FieldT> &bd,
                        std::size_t  = 0) {
  ConnectSpec s;
  bool ok;
  // Every board of one ModUp shares a sub-op (one dump buffer), so the names carry
  // the component: out.<comp> is the lifted ciphertext's component at this board's
  // limb, and c<comp>.bits.* are that component's shared bits.
  const std::string c = std::to_string(bd.comp);
  const std::string pre = "c" + c + ".";
  if (bd.producing) {
    ok = port_of<FieldT>(s, "in0." + c, PortDir::In, bd.val);
  } else {
    ok = port_of<FieldT>(s, pre + "lift", PortDir::In, bd.val, PortClass::Advice,
                         "CT_NTT on this board: eval == NTT(lift)");
  }
  ok &= port_of<FieldT>(s, "out." + c, PortDir::Out, bd.eval);
  if (bd.bind) {
    for (std::size_t j = 0; j < bd.bind->bits.size(); ++j)
      ok &= port_of<FieldT>(s, pre + "bits." + std::to_string(j), PortDir::In,
                            bd.bind->bits[j], PortClass::Shared);
    if (bd.bind->wrap.size())
      ok &= port_of<FieldT>(s, pre + "wrap", PortDir::In, bd.bind->wrap,
                            PortClass::Advice,
                            "RnsDigitBinding constrain_wrap on this board: "
                            "wrap == [bits >= centering threshold]");
  }
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::LinTransBoard<FieldT> &bd,
                        std::size_t N, const std::string &key_id) {
  ConnectSpec s;
  bool ok = N != 0;
  for (std::size_t k = 0; ok && k < bd.in.size(); ++k)
    ok &= port_polys<FieldT>(s, "in" + std::to_string(k), PortDir::In, bd.in[k], N);
  for (std::size_t k = 0; ok && k < bd.w.size(); ++k)
    ok &= port_of<FieldT>(s, "w[" + key_id + "]." + std::to_string(k), PortDir::In,
                          bd.w[k], PortClass::Global);
  ok &= port_polys<FieldT>(s, "out", PortDir::Out, bd.out, N);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::LinTransFusedBoard<FieldT> &bd,
                        std::size_t N, const std::string &key_id) {
  ConnectSpec s;
  // NOT DISPATCHABLE AS IT STANDS, and this refuses rather than letting it be.
  //
  // This board fuses the key-switch into the transform, and its only inputs are the
  // DIGITS (advice, pinned by their own bits), the evk and the diagonals (both
  // client-pinned Globals). It has no `in` port at all: nothing ties it to the
  // ciphertext it transforms, so a prover picks the digits and the output follows.
  // That is the same hole gen_board_relin_multip had, without even a `c_in` to
  // anchor half of it.
  //
  // It is currently unreachable -- LatticeZKSink dispatches gen_board_lineartransform
  // for LINTRANS and never this -- so the fix is not to guess its wiring but to make
  // the first attempt to use it fail closed. Give it the `in1.0` diagonal port that
  // gen_board_relin_multip now carries, and declare the edge, before removing this.
  (void)N;
  bool ok = false;
  for (std::size_t i = 0; i < bd.modup_in.size(); ++i)
    ok &= port_of<FieldT>(s, "modup_in." + std::to_string(i), PortDir::In,
                          bd.modup_in[i], PortClass::Advice,
                          "mod-up binding on this board: the digit recomposes from "
                          "its dbits");
  for (std::size_t i = 0; i < bd.dbits.size(); ++i)
    for (std::size_t sIdx = 0; sIdx < bd.dbits[i].size(); ++sIdx)
      ok &= port_of<FieldT>(
          s, "dbits." + std::to_string(i) + "." + std::to_string(sIdx), PortDir::In,
          bd.dbits[i][sIdx], PortClass::Shared);
  for (std::size_t k = 0; k < bd.evk.size(); ++k)
    for (std::size_t i = 0; i < bd.evk[k].size(); ++i)
      for (std::size_t c = 0; c < bd.evk[k][i].size(); ++c)
        ok &= port_of<FieldT>(s, "evk[" + key_id + "]." + std::to_string(k) + "." +
                                     std::to_string(i) + "." + std::to_string(c),
                              PortDir::In, bd.evk[k][i][c], PortClass::Global);
  for (std::size_t k = 0; k < bd.w.size(); ++k)
    ok &= port_of<FieldT>(s, "w[" + key_id + "]." + std::to_string(k), PortDir::In,
                          bd.w[k], PortClass::Global);
  for (std::size_t c = 0; c < bd.out.size(); ++c)
    ok &= port_of<FieldT>(s, port_name("out", c), PortDir::Out, bd.out[c]);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::BabyCombineBoard<FieldT> &bd,
                        std::size_t comp, const std::uint64_t *idx,
                        std::size_t  = 0) {
  ConnectSpec s;
  bool ok = !bd.partial.empty();
  for (std::size_t i = 0; i < bd.partial.size(); ++i)
    ok &= port_of<FieldT>(
        s, "t." + std::to_string(i) + "." + std::to_string(comp), PortDir::In,
        bd.partial[i]);
  if (bd.cin.size())
    ok &= port_of<FieldT>(s, port_name("in0", comp), PortDir::In, bd.cin);
  // `qp`, not `out`: this is the LAZY QP-basis key-switch value, a different
  // quantity from the Q-basis result the same buffer's split combine publishes as
  // `out` -- one net name covering both made every such pair a conflict on an
  // honest run (ChainVerifier renders `qp.<c>` on its own net family, `w<op>`).
  ok &= port_of<FieldT>(s, port_name("qp", comp), PortDir::Out, bd.out);
  if (ok && idx != nullptr) {
    ConnectPort &out = s.ports.back();
    out.perm.resize(bd.out.size());
    for (std::size_t m = 0; m < bd.out.size(); ++m)
      out.perm[m] = static_cast<std::uint32_t>(idx[m]);
  }
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::SubBoard<FieldT> &bd, std::size_t N) {
  ConnectSpec s;
  bool ok = port_polys<FieldT>(s, "in0", PortDir::In, bd.a, N);
  ok &= port_polys<FieldT>(s, "in1", PortDir::In, bd.b, N);
  ok &= port_polys<FieldT>(s, "out", PortDir::Out, bd.c, N);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::InttBoard<FieldT> &bd,
                        std::size_t  = 0) {
  ConnectSpec s;
  bool ok = !bd.in.empty();
  for (std::size_t p = 0; p < bd.in.size(); ++p)
    ok &= port_of<FieldT>(s, port_name("in0", p), PortDir::In, bd.in[p]);
  for (std::size_t p = 0; p < bd.out.size(); ++p)
    ok &= port_of<FieldT>(s, port_name("out", p), PortDir::Out, bd.out[p]);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
inline bool mpks_nonboundary_ports(ConnectSpec &s,
                                   const lattigo::RelinMultipBoard<FieldT> &bd,
                                   const std::string &key_id) {
  bool ok = true;
  for (std::size_t i = 0; i < bd.evk_arr.size(); ++i)
    for (std::size_t k = 0; k < bd.evk_arr[i].size(); ++k)
      ok &= port_of<FieldT>(s, "evk[" + key_id + "]." + std::to_string(i) + "." +
                                   std::to_string(k),
                            PortDir::In, bd.evk_arr[i][k], PortClass::Global);
  auto advise = [&](const char *role, const char *why,
                    const std::vector<libsnark::pb_variable_array<FieldT>> &v) {
    for (std::size_t i = 0; i < v.size(); ++i)
      if (v[i].size())
        ok &= port_of<FieldT>(s, std::string(role) + "." + std::to_string(i),
                              PortDir::In, v[i], PortClass::Advice, why);
  };
  advise("modup_in", "RnsDigitBinding on this board: the digit recomposes from "
                     "its dbits, which every sibling factor restates", bd.modup_in);
  advise("prod", "KeyswitchMAC on this board: prod == sum_i NTT(digit_i)*evk_i",
         bd.prod_arr);
  advise("divr", "ModDownP on this board: divround recomposes from the shared "
                 "X bits", bd.divr_arr);
  advise("adv", "ModDownP on this board: the P-side residue recomposes from the "
                "shared X bits", bd.adv_arr);
  for (std::size_t k = 0; k < bd.xbits.size(); ++k)
    for (std::size_t sIdx = 0; sIdx < bd.xbits[k].size(); ++sIdx)
      ok &= port_of<FieldT>(
          s, "xbits." + std::to_string(k) + "." + std::to_string(sIdx), PortDir::In,
          bd.xbits[k][sIdx], PortClass::Shared);
  for (std::size_t i = 0; i < bd.dbits.size(); ++i)
    for (std::size_t sIdx = 0; sIdx < bd.dbits[i].size(); ++sIdx)
      ok &= port_of<FieldT>(
          s, "dbits." + std::to_string(i) + "." + std::to_string(sIdx), PortDir::In,
          bd.dbits[i][sIdx], PortClass::Shared);
  return ok;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::RelinMultipBoard<FieldT> &bd,
                        std::size_t N, const std::string &key_id) {
  ConnectSpec s;
  const bool p_factor = bd.res_arr.empty() || bd.res_arr[0].size() == 0;
  if (p_factor || N == 0) {
    mpks_nonboundary_ports<FieldT>(s, bd, key_id);
    connect_finalize(s, pb.num_inputs());
    if (N == 0) s.valid = false;
    return s;
  }
  bool ok = true;
  for (std::size_t k = 0; k < bd.cin_arr.size(); ++k)
    ok &= port_of<FieldT>(s, port_name("in0", k), PortDir::In, bd.cin_arr[k]);
  for (std::size_t k = 0; k < bd.res_arr.size(); ++k)
    ok &= port_of<FieldT>(s, port_name("out", k), PortDir::Out, bd.res_arr[k]);
  // OPERAND 2: the polynomial this key-switch decomposes. `in0` is the additive
  // input (c0 for a rotation, (c0,c1) for a relin) and is a different value, so the
  // switched polynomial gets its own slot. It is ONE polynomial, hence `.0`; which
  // component of the PRODUCER it is varies per dispatch and travels on the edge
  // (ChainEdge::producer_component), not in this name -- the map is per key.
  if (bd.diag_digit >= 0 &&
      static_cast<std::size_t>(bd.diag_digit) < bd.operands.size())
    ok &= port_of<FieldT>(s, "in1.0", PortDir::In,
                          bd.operands[bd.diag_digit]);
  ok &= mpks_nonboundary_ports<FieldT>(s, bd, key_id);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::RelinMultipDigitBoard<FieldT> &bd,
                        std::size_t di, const std::string &key_id,
                        std::size_t  = 0, bool fused_tensor = false) {
  ConnectSpec s;
  bool ok = !bd.partial.empty();
  for (std::size_t k = 0; k < bd.partial.size(); ++k)
    ok &= port_of<FieldT>(
        s, "t." + std::to_string(di) + "." + std::to_string(k), PortDir::Out,
        bd.partial[k]);
  for (std::size_t k = 0; k < bd.evk_k.size(); ++k)
    ok &= port_of<FieldT>(s, "evk[" + key_id + "].d" + std::to_string(di) + "." +
                                 std::to_string(k),
                          PortDir::In, bd.evk_k[k], PortClass::Global);
  // The digit itself stays advice: on a board where the base extension is real, the
  // only thing pinning it is its own bits. On the DIAGONAL board it is the switched
  // polynomial, and `in1.0` below is what ties it -- and therefore what ties the
  // shared bits every other factor restates.
  ok &= port_of<FieldT>(s, "modup_in", PortDir::In, bd.modup_in, PortClass::Advice,
                        bd.is_diag ? "in1.0 on this board: operands == NTT(modup_in), "
                                     "and in1.0 is the producer's own value"
                                   : "mod-up binding on this board: the digit "
                                     "recomposes from its dbits");
  // A program relin fused onto its multiply (CrsPlan.h mp_fused_tensor) switches
  // the multiply's own c2: the tensor's `t.2`, not an operand edge.
  if (bd.is_diag)
    ok &= port_of<FieldT>(s, fused_tensor ? "t.2" : "in1.0", PortDir::In,
                          bd.operands);
  // "dbits.<digit>.<coeff>": the SAME names the monolithic board
  // (mpks_nonboundary_ports) and the digit range closer (MPRANGED,
  // add_connect(WideRangeBoard, "dbits", N, di)) give these bits. They were
  // "dbits.<coeff>" here, which (a) put every digit of one key-switch on one net --
  // d different integers restating one name, a conflict on an honest run -- and (b)
  // never met the closer's nets at all, so nothing bounded the digit the split
  // boards actually used: the range proof ranged over a number no digit board read.
  for (std::size_t sIdx = 0; sIdx < bd.dbits_s.size(); ++sIdx)
    ok &= port_of<FieldT>(s,
                          "dbits." + std::to_string(di) + "." + std::to_string(sIdx),
                          PortDir::In, bd.dbits_s[sIdx], PortClass::Shared);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::RelinMultipCombineBoard<FieldT> &bd,
                        std::size_t comp, const std::uint64_t *idx,
                        std::size_t  = 0, bool fused_tensor = false) {
  ConnectSpec s;
  const bool p_factor = bd.res.size() == 0;
  bool ok = !bd.partial.empty();
  for (std::size_t i = 0; i < bd.partial.size(); ++i)
    ok &= port_of<FieldT>(
        s, "t." + std::to_string(i) + "." + std::to_string(comp), PortDir::In,
        bd.partial[i]);
  if (!p_factor) {
    // Fused program relin: the additive input is the multiply's tensor component.
    ok &= port_of<FieldT>(s, port_name(fused_tensor ? "t" : "in0", comp), PortDir::In,
                          bd.cin);
    ok &= port_of<FieldT>(s, port_name("out", comp), PortDir::Out, bd.res);
    if (ok && idx != nullptr) {
      ConnectPort &out = s.ports.back();
      out.perm.resize(bd.res.size());
      for (std::size_t m = 0; m < bd.res.size(); ++m)
        out.perm[m] = static_cast<std::uint32_t>(idx[m]);
    }
    if (bd.divr.size())
      ok &= port_of<FieldT>(s, "divr", PortDir::In, bd.divr, PortClass::Advice,
                            "ModDownP on this board: divround recomposes from the "
                            "shared X bits");
  } else if (bd.adv.size()) {
    ok &= port_of<FieldT>(s, "adv", PortDir::In, bd.adv, PortClass::Advice,
                          "ModDownP on this board: the P-side residue recomposes "
                          "from the shared X bits");
  }
  if (bd.prod.size())
    ok &= port_of<FieldT>(s, "prod", PortDir::In, bd.prod, PortClass::Advice,
                          "this board: prod == sum_i partial_i");
  // "xbits.<comp>.<coeff>", as the monolithic board and the X<P closer (MPRANGEX,
  // one group per component) name them. "xbits.<coeff>" put both components' CRT
  // integers on one net and matched no closer net, so X was bounded by nothing.
  for (std::size_t sIdx = 0; sIdx < bd.xbits.size(); ++sIdx)
    ok &= port_of<FieldT>(s,
                          "xbits." + std::to_string(comp) + "." + std::to_string(sIdx),
                          PortDir::In, bd.xbits[sIdx], PortClass::Shared);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::ModDownBoard<FieldT> &bd,
                        std::size_t  = 0) {
  ConnectSpec s;
  const bool p_factor = bd.ks.empty() || bd.ks[0].size() == 0;
  bool ok = true;
  auto advise = [&](const char *role, const char *why,
                    const std::vector<libsnark::pb_variable_array<FieldT>> &v) {
    for (std::size_t c = 0; c < v.size(); ++c)
      if (v[c].size())
        ok &= port_of<FieldT>(s, std::string(role) + "." + std::to_string(c),
                              PortDir::In, v[c], PortClass::Advice, why);
  };
  advise("divr", "ModDownP on this board: divround recomposes from the shared "
                 "X bits", bd.divr);
  advise("adv", "this board: adv == iNTT(in<1+p>.c), and ModDownP recomposes it "
                "from the shared X bits", bd.adv);
  for (std::size_t c = 0; c < bd.xbits.size(); ++c)
    for (std::size_t sIdx = 0; sIdx < bd.xbits[c].size(); ++sIdx)
      ok &= port_of<FieldT>(
          s, "xbits." + std::to_string(c) + "." + std::to_string(sIdx), PortDir::In,
          bd.xbits[c][sIdx], PortClass::Shared);
  if (p_factor) {
    // THE P-SIDE OPERAND: the P-basis limb of the SAME QP value the Q factors read
    // as in0, at this factor's own limb. The inner sum and the giant-step
    // accumulate that produce it are one multi-limb board each (one sub-op, every
    // factor at its real limb), so the Q and P halves of the operand have one
    // producer and one port name. (It used to be in<1+p>.c@0, because those
    // producers were dumped one buffer per prime and observed at limb 0.)
    if (bd.p_index < 0) ok = false;
    for (std::size_t c = 0; ok && c < bd.prod.size(); ++c)
      ok &= port_of<FieldT>(s, port_name("in0", c), PortDir::In, bd.prod[c]);
    connect_finalize(s, pb.num_inputs());
    if (!ok) s.valid = false;
    return s;
  }
  for (std::size_t c = 0; c < bd.prod.size(); ++c)
    ok &= port_of<FieldT>(s, port_name("in0", c), PortDir::In, bd.prod[c]);
  for (std::size_t c = 0; c < bd.ks.size(); ++c)
    ok &= port_of<FieldT>(s, port_name("out", c), PortDir::Out, bd.ks[c]);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const lattigo::PermAccumBoard<FieldT> &bd,
                        std::size_t N) {
  ConnectSpec s;
  bool ok = N != 0;
  for (std::size_t g = 0; ok && g < bd.in.size(); ++g)
    ok &= port_polys<FieldT>(s, "in" + std::to_string(g), PortDir::In, bd.in[g], N);
  ok &= port_polys<FieldT>(s, "out", PortDir::Out, bd.out, N);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

}
}

#endif
