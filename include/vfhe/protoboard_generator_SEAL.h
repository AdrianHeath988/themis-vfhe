// R1CS "board" generators for the SEAL backend

#ifndef VFHE_PROTOBOARD_GENERATOR_SEAL_H
#define VFHE_PROTOBOARD_GENERATOR_SEAL_H

#include "libsnark/gadgetlib1/pb_variable.hpp"
#include "libsnark/gadgetlib1/protoboard.hpp"
#include "vfhe/gadgets/CT_NTT_gadget.h"
#include "vfhe/gadgets/GS_INTT_gadget.h"
#include "vfhe/gadgets/KeyswitchMAC_gadget.h"
#include "vfhe/ConnectSpec.h"
#include "vfhe/gadgets/RnsDigitBinding_gadget.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace vfhe {
namespace pbgen {

inline std::uint32_t reverse_bits32(std::uint32_t x, int n) {
  std::uint32_t r = 0;
  for (int b = 0; b < n; ++b) { r = (r << 1) | (x & 1u); x >>= 1; }
  return r;
}
inline std::size_t galois_gamma(std::size_t i, std::uint64_t galois_elt,
                                std::size_t Ndeg) {
  int logN = 0;
  while ((std::size_t(1) << logN) < Ndeg) ++logN;
  std::uint32_t reversed =
      reverse_bits32(static_cast<std::uint32_t>(i + Ndeg), logN + 1);
  std::uint64_t index_raw =
      (galois_elt * static_cast<std::uint64_t>(reversed)) >> 1;
  index_raw &= (Ndeg - 1);
  return reverse_bits32(static_cast<std::uint32_t>(index_raw), logN);
}

inline std::uint64_t lattigo_modexp(std::uint64_t x, std::uint64_t e,
                                    std::uint64_t p) {
  if (p <= 1) return 0;
  std::uint64_t r = 1 % p;
  x %= p;
  while (e > 0) {
    if (e & 1u)
      r = static_cast<std::uint64_t>((static_cast<__uint128_t>(r) * x) % p);
    x = static_cast<std::uint64_t>((static_cast<__uint128_t>(x) * x) % p);
    e >>= 1;
  }
  return r;
}

inline std::uint64_t lattigo_galois_element(std::int64_t offset,
                                            std::size_t Ndeg) {
  const std::uint64_t M = static_cast<std::uint64_t>(Ndeg) * 2;
  const std::uint64_t e = static_cast<std::uint64_t>(offset) & (M - 1);
  return lattigo_modexp(5, e, M);
}

inline std::uint64_t lattigo_auto_ntt_index(std::size_t i,
                                            std::uint64_t galois_elt,
                                            std::size_t Ndeg) {
  const std::uint64_t M = static_cast<std::uint64_t>(Ndeg) * 2;
  int logNthRoot = 0;
  for (std::uint64_t t = M - 1; t; t >>= 1) ++logNthRoot;
  --logNthRoot;
  const std::uint64_t mask = M - 1;
  const std::uint64_t t1 =
      2ull * reverse_bits32(static_cast<std::uint32_t>(i), logNthRoot) + 1ull;
  const std::uint64_t t2 = (((galois_elt * t1) & mask) - 1ull) >> 1;
  return reverse_bits32(static_cast<std::uint32_t>(t2), logNthRoot);
}

inline std::vector<std::uint64_t> lattigo_rotate_index(std::size_t Ndeg,
                                                       std::int64_t offset) {
  const std::uint64_t galEl = lattigo_galois_element(offset, Ndeg);
  std::vector<std::uint64_t> idx(Ndeg);
  for (std::size_t i = 0; i < Ndeg; ++i)
    idx[i] = lattigo_auto_ntt_index(i, galEl, Ndeg);
  return idx;
}

template <typename FieldT>
struct AddBoard {
  libsnark::pb_variable_array<FieldT> a, b, c;
};

template <typename FieldT>
struct MulBoard {
  libsnark::pb_variable_array<FieldT> a0, a1, b0, b1, c0, c1, c2, t01, t10;
};

template <typename FieldT>
struct PlainOpBoard {
  libsnark::pb_variable_array<FieldT> a, pt, c;
};

template <typename FieldT>
struct NegateBoard {
  libsnark::pb_variable_array<FieldT> a, c;
};

template <typename FieldT>
struct ModswitchBoard {
  libsnark::pb_variable_array<FieldT> a, c;
};

template <typename FieldT>
struct RescaleBoard {
  libsnark::pb_variable_array<FieldT> delta0, delta1, op0, op1, res0, res1, ntt0,
      ntt1;
  libsnark::pb_variable<FieldT> inv_q;
  std::shared_ptr<RnsDigitBinding_gadget<FieldT>> bind0, bind1;
  std::shared_ptr<CT_NTT_gadget<FieldT>> g0, g1;
};

template <typename FieldT>
struct RescaleDroppedBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> opl_v, out_v;
  std::vector<std::shared_ptr<RnsDigitBinding_gadget<FieldT>>> binds;
  std::vector<std::shared_ptr<GS_INTT_gadget<FieldT>>> gs;
};

template <typename FieldT>
struct RelinBoard {
  std::vector<libsnark::pb_variable_array<FieldT>> operands, modup_in;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> evk_arr;
  std::vector<libsnark::pb_variable_array<FieldT>> prod_arr, divr_arr, cin_arr,
      res_arr, ks_arr, cP_arr, ntt_back;
  libsnark::pb_variable<FieldT> inv_p;
  libsnark::pb_variable_array<FieldT> c2_diag, in_c0, in_c1;
  std::vector<std::shared_ptr<CT_NTT_gadget<FieldT>>> modup_g, md_g;
  std::vector<std::shared_ptr<KeyswitchMAC_gadget<FieldT>>> mac_g;
  std::vector<std::shared_ptr<GS_INTT_gadget<FieldT>>> md_gs;
  std::vector<std::shared_ptr<RnsDigitBinding_gadget<FieldT>>> md_bind, mu_bind;
  std::shared_ptr<RnsDigitBinding_gadget<FieldT>> mu_bind_diag;
  std::shared_ptr<GS_INTT_gadget<FieldT>> mu_gs_diag;
  bool do_perm = false;
  // Output-permutation rotate (Lattigo): c_in[1] is constrained to zero on the board.
  bool rot_c1_zero = false;
};

namespace detail {

// `divround_mirror`/`moddown_mirror` name the BACKEND routine whose centering the
// bindings on this board transcribe. They are PARAMETERS, not constants, because
// these cores are shared between backends: SEAL rescales with
// divide_and_round_q_last_ntt_inplace and centers its key-switch mod-down on
// qk_half = qk >> 1 (evaluator.cpp), while Lattigo uses DivRoundByLastModulusNTT and
// ModDownQPtoQ. A single hard-coded name makes one of the two boards claim to mirror
// a routine it has never executed -- and a WRONG `mirrors` is worse than none, because
// it asserts a correspondence and sends the probe registry off to measure the wrong
// function and report agreement.
template <typename FieldT>
RescaleBoard<FieldT> gen_board_rescale(libsnark::protoboard<FieldT> &pb,
                                       std::size_t N, FieldT psi,
                                       std::uint64_t q_last, std::size_t u_bits,
                                       const std::string &divround_mirror) {
  RescaleBoard<FieldT> bd;
  bd.delta0.allocate(pb, N, "delta0");
  bd.delta1.allocate(pb, N, "delta1");
  bd.op0.allocate(pb, N, "op0");
  bd.op1.allocate(pb, N, "op1");
  bd.res0.allocate(pb, N, "res0");
  bd.res1.allocate(pb, N, "res1");
  bd.inv_q.allocate(pb, "inv_q");
  const std::uint64_t rescale_thr = q_last - (q_last >> 1);
  // THE WRAP IS CONSTRAINED, NOT FREE. Every surviving limb's proof recomposes the
  // SAME shared bits (c_last, the dropped limb in coefficient form) and subtracts
  // wrap*q_last. With the wrap a free Boolean each limb could pick its own, and the
  // rescaled ciphertext would then be off by CRT(t_i) -- a different integer in
  // every limb, which no per-limb check sees. So wrap == [bits >= rescale_thr] (the
  // DivRoundByLastModulusNTT centering, threshold_probe_test) and bits < q_last are
  // both enforced here: the shared bits then determine the wrap, and every limb
  // agrees on the one centered integer.
  bd.bind0 = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
      pb, bd.delta0, u_bits, q_last, "bind0", true, rescale_thr,
      true, true,
      divround_mirror);
  bd.bind1 = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
      pb, bd.delta1, u_bits, q_last, "bind1", true, rescale_thr,
      true, true,
      divround_mirror);
  pb.set_input_sizes(pb.num_variables());
  bd.ntt0.allocate(pb, N, "ntt0");
  bd.ntt1.allocate(pb, N, "ntt1");

  bd.g0 = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.delta0, bd.ntt0, psi,
                                                  "ntt0");
  bd.g1 = std::make_shared<CT_NTT_gadget<FieldT>>(pb, bd.delta1, bd.ntt1, psi,
                                                  "ntt1");
  bd.g0->generate_r1cs_constraints();
  bd.g1->generate_r1cs_constraints();
  bd.bind0->generate_r1cs_constraints();
  bd.bind1->generate_r1cs_constraints();
  for (std::size_t j = 0; j < N; ++j) {
    pb.add_r1cs_constraint(
        libsnark::r1cs_constraint<FieldT>(bd.inv_q, bd.op0[j] - bd.ntt0[j],
                                          bd.res0[j]),
        "");
    pb.add_r1cs_constraint(
        libsnark::r1cs_constraint<FieldT>(bd.inv_q, bd.op1[j] - bd.ntt1[j],
                                          bd.res1[j]),
        "");
  }
  return bd;
}

// `q_last` is the dropped prime, i.e. this board's own field. It bounds the shared
// bits (bits < q_last): the binding has no wrap term here, so without the range the
// recomposition only holds mod q_last and bits = c_last + q_last is a second
// witness whenever it fits in u_bits -- one the kept-limb proofs would then read as
// a different integer. 0 keeps the old unbounded board (tests only).
template <typename FieldT>
RescaleDroppedBoard<FieldT> gen_board_rescale_dropped(
    libsnark::protoboard<FieldT> &pb, std::size_t N, std::size_t ctSize,
    FieldT psi_inv, std::size_t u_bits, std::uint64_t q_last = 0) {
  RescaleDroppedBoard<FieldT> bd;
  bd.opl_v.resize(ctSize);
  bd.out_v.resize(ctSize);
  bd.binds.resize(ctSize);
  bd.gs.resize(ctSize);
  for (std::size_t p = 0; p < ctSize; ++p) bd.opl_v[p].allocate(pb, N, "opl");
  for (std::size_t p = 0; p < ctSize; ++p) {
    bd.out_v[p].allocate(pb, N, "clast");
    bd.binds[p] = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
        pb, bd.out_v[p], u_bits, 0, "drop_bind", false, 0, false,
        q_last != 0, "", q_last);
  }
  pb.set_input_sizes(pb.num_variables());
  for (std::size_t p = 0; p < ctSize; ++p) {
    bd.gs[p] = std::make_shared<GS_INTT_gadget<FieldT>>(pb, bd.opl_v[p],
                                                        bd.out_v[p], psi_inv,
                                                        "gsintt");
    bd.gs[p]->generate_r1cs_constraints();
    bd.binds[p]->generate_r1cs_constraints();
  }
  return bd;
}

template <typename FieldT>
RelinBoard<FieldT> gen_board_relin(libsnark::protoboard<FieldT> &pb,
                                   std::size_t N, std::size_t ctSize,
                                   std::size_t fi, bool is_p_factor,
                                   std::size_t Lq, std::uint64_t P_prime,
                                   FieldT psi, FieldT psi_inv,
                                   const std::uint64_t *digit_primes,
                                   bool centered_modup,
                                   bool do_perm, std::uint64_t galois_elt,
                                   const std::uint64_t *rot_idx,
                                   const std::string &moddown_mirror,
                                   const std::string &modup_mirror) {
  RelinBoard<FieldT> bd;
  bd.do_perm = do_perm;
  const std::size_t u_bits_P = static_cast<std::size_t>(
      64 - __builtin_clzll(P_prime > 1 ? (P_prime - 1) : 1ULL));

  bd.operands.resize(Lq);
  bd.modup_in.resize(Lq);
  bd.evk_arr.assign(Lq,
                    std::vector<libsnark::pb_variable_array<FieldT>>(ctSize));
  bd.prod_arr.resize(ctSize);
  bd.divr_arr.resize(ctSize);
  bd.cin_arr.resize(ctSize);
  bd.res_arr.resize(ctSize);
  bd.ks_arr.resize(ctSize);
  bd.cP_arr.resize(ctSize);
  bd.md_bind.resize(ctSize);
  bd.mu_bind.resize(Lq);
  bd.modup_g.resize(Lq);
  bd.md_g.resize(ctSize);
  bd.mac_g.resize(ctSize);
  bd.ntt_back.resize(ctSize);
  bd.md_gs.resize(ctSize);

  auto needs_ntt = [&](std::size_t J) { return is_p_factor || J != fi; };

  for (std::size_t J = 0; J < Lq; ++J) {
    if (needs_ntt(J))
      bd.modup_in[J].allocate(pb, N, "modup_in");
    else
      bd.operands[J].allocate(pb, N, "target");
  }
  for (std::size_t J = 0; J < Lq; ++J)
    for (std::size_t k = 0; k < ctSize; ++k)
      bd.evk_arr[J][k].allocate(pb, N, "evk");
  for (std::size_t k = 0; k < ctSize; ++k) bd.prod_arr[k].allocate(pb, N, "prod");
  if (!is_p_factor) {
    for (std::size_t k = 0; k < ctSize; ++k) {
      bd.divr_arr[k].allocate(pb, N, "divround");
      bd.cin_arr[k].allocate(pb, N, "c_in");
      bd.res_arr[k].allocate(pb, N, "result");
      bd.ks_arr[k].allocate(pb, N, "ks");
      // Constrained for the same reason as the rescale binding: the mod-down's
      // divide-and-round integer is the P limb's coefficient (shared bits), and a
      // free wrap would let each Q limb subtract its own multiple of P.
      bd.md_bind[k] = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
          pb, bd.divr_arr[k], u_bits_P, P_prime, "mdbind_b",
          false, P_prime - (P_prime >> 1),
          true, true,
          moddown_mirror);
    }
    bd.inv_p.allocate(pb, "inv_p");
  } else {
    for (std::size_t k = 0; k < ctSize; ++k) {
      bd.cP_arr[k].allocate(pb, N, "cP");
      // The P factor states the shared bits in P's own field with no wrap, so
      // it must also bound them: bits < P, or bits = c_P + P passes here and the
      // Q factors decompose a different integer.
      bd.md_bind[k] = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
          pb, bd.cP_arr[k], u_bits_P, 0, "mdbind_p", false, 0, false,
          P_prime != 0, "", P_prime);
    }
  }
  auto digit_bits = [&](std::size_t J) -> std::size_t {
    if (!digit_primes) return u_bits_P;
    const std::uint64_t qJ = digit_primes[J];
    return qJ > 1 ? static_cast<std::size_t>(64 - __builtin_clzll(qJ - 1)) : 1;
  };
  for (std::size_t J = 0; J < Lq; ++J)
    if (needs_ntt(J)) {
      const std::uint64_t mu_wrap = centered_modup ? digit_primes[J] : 0;
      bd.mu_bind[J] = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
          pb, bd.modup_in[J], digit_bits(J), mu_wrap, "mubind",
          false, mu_wrap >> 1,
          centered_modup,
          centered_modup,
          modup_mirror);
    }
  if (!is_p_factor) {
    bd.c2_diag.allocate(pb, N, "c2diag");
    bd.mu_bind_diag = std::make_shared<RnsDigitBinding_gadget<FieldT>>(
        pb, bd.c2_diag, digit_bits(fi), 0, "mubind_d");
  }
  if (do_perm) {
    bd.in_c0.allocate(pb, N, "in_c0");
    bd.in_c1.allocate(pb, N, "in_c1");
  }
  pb.set_input_sizes(pb.num_variables());

  for (std::size_t J = 0; J < Lq; ++J) {
    if (needs_ntt(J)) {
      bd.operands[J].allocate(pb, N, "ntt_out");
      bd.modup_g[J] = std::make_shared<CT_NTT_gadget<FieldT>>(
          pb, bd.modup_in[J], bd.operands[J], psi, "modup");
      bd.modup_g[J]->generate_r1cs_constraints();
    }
  }
  for (std::size_t k = 0; k < ctSize; ++k) {
    std::vector<libsnark::pb_variable_array<FieldT>> evk_k(Lq);
    for (std::size_t J = 0; J < Lq; ++J) evk_k[J] = bd.evk_arr[J][k];
    bd.mac_g[k] = std::make_shared<KeyswitchMAC_gadget<FieldT>>(
        pb, bd.operands, evk_k, bd.prod_arr[k], Lq, N, "mac");
    bd.mac_g[k]->generate_r1cs_constraints();
  }
  if (!is_p_factor) {
    for (std::size_t k = 0; k < ctSize; ++k) {
      bd.ntt_back[k].allocate(pb, N, "ntt_back");
      bd.md_g[k] = std::make_shared<CT_NTT_gadget<FieldT>>(
          pb, bd.divr_arr[k], bd.ntt_back[k], psi, "mdntt");
      bd.md_g[k]->generate_r1cs_constraints();
      for (std::size_t s = 0; s < N; ++s) {
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(
                bd.inv_p, bd.prod_arr[k][s] - bd.ntt_back[k][s], bd.ks_arr[k][s]),
            "");
        const std::size_t p = rot_idx ? static_cast<std::size_t>(rot_idx[s]) : s;
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(
                bd.cin_arr[k][p] + bd.ks_arr[k][p], 1, bd.res_arr[k][s]),
            "");
      }
      bd.md_bind[k]->generate_r1cs_constraints();
    }
    // OUTPUT-PERMUTATION ROTATE (Lattigo): the rotated ciphertext is
    // (phi(c0 + ks0), phi(ks1)) -- its c1 is the key-switch output ALONE. The
    // result constraint above reads res[1] = c_in[1] + ks[1] for relin's sake, so
    // c_in[1] must be pinned to zero here: it is published as Advice, which the
    // verifier never compares, and left free it lets the prover add any polynomial
    // to the rotated c1 in every limb. The SEAL input-permutation path (do_perm)
    // pins the same wire below.
    if (rot_idx && ctSize > 1) {
      bd.rot_c1_zero = true;
      libsnark::pb_variable<FieldT> ONE_VAR;
      ONE_VAR.index = 0;
      for (std::size_t s = 0; s < N; ++s)
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(
                bd.cin_arr[1][s], ONE_VAR, libsnark::linear_combination<FieldT>()),
            "");
    }
  }
  if (is_p_factor) {
    for (std::size_t k = 0; k < ctSize; ++k) {
      bd.md_gs[k] = std::make_shared<GS_INTT_gadget<FieldT>>(
          pb, bd.prod_arr[k], bd.cP_arr[k], psi_inv, "mdgsintt");
      bd.md_gs[k]->generate_r1cs_constraints();
      bd.md_bind[k]->generate_r1cs_constraints();
    }
  }
  for (std::size_t J = 0; J < Lq; ++J)
    if (needs_ntt(J)) bd.mu_bind[J]->generate_r1cs_constraints();
  if (!is_p_factor) {
    bd.mu_gs_diag = std::make_shared<GS_INTT_gadget<FieldT>>(
        pb, bd.operands[fi], bd.c2_diag, psi.inverse(), "mugsdiag");
    bd.mu_gs_diag->generate_r1cs_constraints();
    bd.mu_bind_diag->generate_r1cs_constraints();
  }
  if (do_perm) {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t g = galois_gamma(i, galois_elt, N);
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(bd.in_c1[g], ONE_VAR,
                                            bd.operands[fi][i]),
          "");
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(bd.in_c0[g], ONE_VAR,
                                            bd.cin_arr[0][i]),
          "");
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(
              bd.cin_arr[1][i], ONE_VAR, libsnark::linear_combination<FieldT>()),
          "");
    }
  }
  return bd;
}

}

namespace seal {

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
      pb, N, psi, q_last, u_bits, "seal:divide_and_round_q_last_ntt_inplace");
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
                                         P_prime, psi, psi_inv,
                                         digit_primes, false,
                                         false, 0,
                                         nullptr,
                                         "seal:switch_key_inplace.qk_half", "seal:switch_key_inplace.decompose");
}

template <typename FieldT>
RelinBoard<FieldT> gen_board_rotate(libsnark::protoboard<FieldT> &pb,
                                    std::size_t N, std::size_t ctSize,
                                    std::size_t fi, bool is_p_factor,
                                    std::size_t Lq, std::uint64_t P_prime,
                                    FieldT psi, FieldT psi_inv,
                                    std::uint64_t galois_elt,
                                    const std::uint64_t *digit_primes) {
  const bool do_perm = !is_p_factor;
  return detail::gen_board_relin<FieldT>(pb, N, ctSize, fi, is_p_factor, Lq,
                                         P_prime, psi, psi_inv,
                                         digit_primes, false,
                                         do_perm, galois_elt,
                                         nullptr,
                                         "seal:switch_key_inplace.qk_half", "seal:switch_key_inplace.decompose");
}

}

enum class RegionMember : std::uint8_t { Add, Mul, Mulcp, Addcp, Negate };

template <typename FieldT>
struct RegionBoard {
  struct Sub {
    RegionMember kind;
    libsnark::pb_variable_array<FieldT> v[9];
    int src[2] = {-1, -1};
  };
  std::vector<Sub> subs;
};

using RegionSrcMap = std::vector<std::vector<int>>;

template <typename FieldT>
RegionBoard<FieldT> gen_board_region(libsnark::protoboard<FieldT> &pb,
                                     std::size_t N, std::size_t ctSize,
                                     const std::vector<RegionMember> &members,
                                     const RegionSrcMap &srcs = RegionSrcMap()) {
  const std::size_t ctv = ctSize * N;
  RegionBoard<FieldT> board;
  board.subs.reserve(members.size());
  auto src_of = [&](std::size_t j, std::size_t slot) -> int {
    if (j >= srcs.size() || slot >= srcs[j].size()) return -1;
    const int p = srcs[j][slot];
    if (p < 0 || static_cast<std::size_t>(p) >= j) return -1;
    if (members[p] == RegionMember::Mul) return -1;
    if (members[j] == RegionMember::Mul && ctSize != 2) return -1;
    return p;
  };
  auto res_slice = [&](int p, std::size_t off, std::size_t len) {
    const libsnark::pb_variable_array<FieldT> &r =
        board.subs[static_cast<std::size_t>(p)].v[2];
    return libsnark::pb_variable_array<FieldT>(r.begin() + off,
                                               r.begin() + off + len);
  };
  std::size_t total_vars = 0;
  for (std::size_t j = 0; j < members.size(); ++j) {
    const RegionMember m = members[j];
    typename RegionBoard<FieldT>::Sub s;
    s.kind = m;
    const int p0 = src_of(j, 0), p1 = src_of(j, 1);
    s.src[0] = p0;
    s.src[1] = p1;
    if (m == RegionMember::Mul) {
      if (p0 >= 0) { s.v[0] = res_slice(p0, 0, N); s.v[1] = res_slice(p0, N, N); }
      else { s.v[0].allocate(pb, N, "mul"); s.v[1].allocate(pb, N, "mul");
             total_vars += 2 * N; }
      if (p1 >= 0) { s.v[2] = res_slice(p1, 0, N); s.v[3] = res_slice(p1, N, N); }
      else { s.v[2].allocate(pb, N, "mul"); s.v[3].allocate(pb, N, "mul");
             total_vars += 2 * N; }
      for (int k = 4; k < 9; ++k) s.v[k].allocate(pb, N, "mul");
      total_vars += 5 * N;
    } else if (m == RegionMember::Add) {
      if (p0 >= 0) { s.v[0] = res_slice(p0, 0, ctv); }
      else { s.v[0].allocate(pb, ctv, "a"); total_vars += ctv; }
      if (p1 >= 0) { s.v[1] = res_slice(p1, 0, ctv); }
      else { s.v[1].allocate(pb, ctv, "b"); total_vars += ctv; }
      s.v[2].allocate(pb, ctv, "c");
      total_vars += ctv;
    } else if (m == RegionMember::Negate) {
      if (p0 >= 0) { s.v[0] = res_slice(p0, 0, ctv); }
      else { s.v[0].allocate(pb, ctv, "a"); total_vars += ctv; }
      s.v[2].allocate(pb, ctv, "c");
      total_vars += ctv;
    } else {
      if (p0 >= 0) { s.v[0] = res_slice(p0, 0, ctv); }
      else { s.v[0].allocate(pb, ctv, "a"); total_vars += ctv; }
      s.v[1].allocate(pb, N, "pt");
      s.v[2].allocate(pb, ctv, "c");
      total_vars += ctv + N;
    }
    board.subs.push_back(std::move(s));
  }
  pb.set_input_sizes(total_vars);
  for (const typename RegionBoard<FieldT>::Sub &s : board.subs) {
    if (s.kind == RegionMember::Mul) {
      const auto &a0 = s.v[0], &a1 = s.v[1], &b0 = s.v[2], &b1 = s.v[3],
                 &c0 = s.v[4], &c1 = s.v[5], &c2 = s.v[6], &t01 = s.v[7],
                 &t10 = s.v[8];
      for (std::size_t i = 0; i < N; ++i) {
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a0[i], b0[i], c0[i]), "");
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a1[i], b1[i], c2[i]), "");
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a0[i], b1[i], t01[i]), "");
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a1[i], b0[i], t10[i]), "");
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(t01[i] + t10[i], 1, c1[i]), "");
      }
    } else if (s.kind == RegionMember::Add) {
      const auto &a = s.v[0], &b = s.v[1], &c = s.v[2];
      for (std::size_t i = 0; i < ctv; ++i)
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a[i] + b[i], 1, c[i]), "");
    } else if (s.kind == RegionMember::Negate) {
      const auto &a = s.v[0], &c = s.v[2];
      for (std::size_t i = 0; i < ctv; ++i)
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a[i] + c[i], 1, 0), "");
    } else if (s.kind == RegionMember::Mulcp) {
      const auto &a = s.v[0], &pt = s.v[1], &c = s.v[2];
      for (std::size_t p = 0; p < ctSize; ++p)
        for (std::size_t i = 0; i < N; ++i)
          pb.add_r1cs_constraint(
              libsnark::r1cs_constraint<FieldT>(a[p * N + i], pt[i], c[p * N + i]), "");
    } else {
      const auto &a = s.v[0], &pt = s.v[1], &c = s.v[2];
      for (std::size_t i = 0; i < N; ++i)
        pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a[i] + pt[i], 1, c[i]), "");
      for (std::size_t p = 1; p < ctSize; ++p)
        for (std::size_t i = 0; i < N; ++i)
          pb.add_r1cs_constraint(
              libsnark::r1cs_constraint<FieldT>(a[p * N + i], 1, c[p * N + i]), "");
    }
  }
  return board;
}

template <typename FieldT>
RegionBoard<FieldT> gen_board_universal(libsnark::protoboard<FieldT> &pb,
                                        std::size_t N, std::size_t ctSize) {
  return gen_board_region<FieldT>(
      pb, N, ctSize,
      {RegionMember::Add, RegionMember::Mul, RegionMember::Mulcp,
       RegionMember::Addcp, RegionMember::Negate});
}

struct RegionSpec {
  std::vector<RegionMember> members;
  RegionSrcMap srcs;
};

inline std::string port_name(const std::string &role, std::size_t comp) {
  return role + "." + std::to_string(comp);
}

template <typename FieldT>
inline bool port_of(ConnectSpec &spec, const std::string &name, PortDir dir,
                    const libsnark::pb_variable_array<FieldT> &v,
                    PortClass cls = PortClass::Boundary,
                    const std::string &pinned_by = "") {
  if (v.size() == 0) return false;
  ConnectPort p;
  p.name = name;
  p.dir = dir;
  p.cls = cls;
  p.pinned_by = pinned_by;
  p.offset = static_cast<std::size_t>(v[0].index) - 1;
  p.length = v.size();
  spec.ports.push_back(std::move(p));
  return true;
}

template <typename FieldT>
inline bool in_statement(const libsnark::pb_variable_array<FieldT> &v,
                         std::size_t primary_input_size) {
  if (v.size() == 0) return false;
  const std::size_t off = static_cast<std::size_t>(v[0].index) - 1;
  return off + v.size() <= primary_input_size;
}

template <typename FieldT>
inline bool port_var(ConnectSpec &spec, const std::string &name, PortDir dir,
                     const libsnark::pb_variable<FieldT> &v,
                     PortClass cls = PortClass::Boundary,
                     const std::string &pinned_by = "") {
  ConnectPort p;
  p.name = name;
  p.dir = dir;
  p.cls = cls;
  p.pinned_by = pinned_by;
  p.offset = static_cast<std::size_t>(v.index) - 1;
  p.length = 1;
  spec.ports.push_back(std::move(p));
  return true;
}

template <typename FieldT>
inline bool port_slice(ConnectSpec &spec, const std::string &name, PortDir dir,
                       const libsnark::pb_variable_array<FieldT> &v,
                       std::size_t comp, std::size_t N,
                       PortClass cls = PortClass::Boundary,
                       const std::string &pinned_by = "") {
  if (N == 0 || (comp + 1) * N > v.size()) return false;
  ConnectPort p;
  p.name = name;
  p.dir = dir;
  p.cls = cls;
  p.pinned_by = pinned_by;
  p.offset = static_cast<std::size_t>(v[comp * N].index) - 1;
  p.length = N;
  spec.ports.push_back(std::move(p));
  return true;
}

template <typename FieldT>
inline bool port_polys(ConnectSpec &spec, const std::string &role, PortDir dir,
                       const libsnark::pb_variable_array<FieldT> &v, std::size_t N,
                       PortClass cls = PortClass::Boundary,
                       const std::string &pinned_by = "") {
  if (N == 0 || v.size() % N != 0 || v.size() == 0) return false;
  bool ok = true;
  for (std::size_t c = 0; c < v.size() / N; ++c)
    ok &= port_slice<FieldT>(spec, port_name(role, c), dir, v, c, N, cls,
                             pinned_by);
  return ok;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const AddBoard<FieldT> &bd, std::size_t N) {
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
                        const MulBoard<FieldT> &bd, std::size_t  = 0) {
  ConnectSpec s;
  bool ok = port_of<FieldT>(s, "in0.0", PortDir::In, bd.a0);
  ok &= port_of<FieldT>(s, "in0.1", PortDir::In, bd.a1);
  ok &= port_of<FieldT>(s, "in1.0", PortDir::In, bd.b0);
  ok &= port_of<FieldT>(s, "in1.1", PortDir::In, bd.b1);
  ok &= port_of<FieldT>(s, "t.0", PortDir::Out, bd.c0);
  ok &= port_of<FieldT>(s, "t.1", PortDir::Out, bd.c1);
  ok &= port_of<FieldT>(s, "t.2", PortDir::Out, bd.c2);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const PlainOpBoard<FieldT> &bd, std::size_t N) {
  ConnectSpec s;
  bool ok = port_polys<FieldT>(s, "in0", PortDir::In, bd.a, N);
  ok &= port_polys<FieldT>(s, "out", PortDir::Out, bd.c, N);
  ok &= port_of<FieldT>(s, "pt", PortDir::In, bd.pt);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const NegateBoard<FieldT> &bd, std::size_t N) {
  ConnectSpec s;
  bool ok = port_polys<FieldT>(s, "in0", PortDir::In, bd.a, N);
  ok &= port_polys<FieldT>(s, "out", PortDir::Out, bd.c, N);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const ModswitchBoard<FieldT> &bd, std::size_t N) {
  ConnectSpec s;
  bool ok = port_polys<FieldT>(s, "in0", PortDir::In, bd.a, N);
  ok &= port_polys<FieldT>(s, "out", PortDir::Out, bd.c, N);
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const RescaleBoard<FieldT> &bd, std::size_t  = 0) {
  ConnectSpec s;
  bool ok = port_of<FieldT>(s, "in0.0", PortDir::In, bd.op0);
  ok &= port_of<FieldT>(s, "in0.1", PortDir::In, bd.op1);
  ok &= port_of<FieldT>(s, "out.0", PortDir::Out, bd.res0);
  ok &= port_of<FieldT>(s, "out.1", PortDir::Out, bd.res1);
  ok &= port_var<FieldT>(s, "invq", PortDir::In, bd.inv_q, PortClass::Constant);
  ok &= port_of<FieldT>(s, "delta.0", PortDir::In, bd.delta0, PortClass::Advice,
                        "CT_NTT ties it to ntt.0; its bits are shared with the "
                        "producing-side proof");
  ok &= port_of<FieldT>(s, "delta.1", PortDir::In, bd.delta1, PortClass::Advice,
                        "CT_NTT ties it to ntt.1; its bits are shared with the "
                        "producing-side proof");
  for (int k = 0; k < 2; ++k) {
    const auto &b = k ? bd.bind1 : bd.bind0;
    const std::string pre = k ? "bind1." : "bind0.";
    if (!b) { ok = false; continue; }
    if (b->public_wrap)
      ok &= port_var<FieldT>(s, pre + "qlast", PortDir::In, b->wrap_mod,
                             PortClass::Constant);
    for (std::size_t j = 0; j < b->bits.size(); ++j)
      ok &= port_of<FieldT>(s, pre + "bits." + std::to_string(j), PortDir::In,
                            b->bits[j], PortClass::Shared);
    if (b->wrap.size())
      ok &= port_of<FieldT>(s, pre + "wrap", PortDir::In, b->wrap,
                            PortClass::Advice,
                            b->constrain_wrap
                                ? "constrained: wrap == [bits >= q_last - "
                                  "(q_last>>1)] by this board's prefix "
                                  "comparator, with bits < q_last enforced too"
                                : "booleanity + the binding constraint over the "
                                  "shared bits");
  }
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const RescaleDroppedBoard<FieldT> &bd,
                        std::size_t  = 0) {
  ConnectSpec s;
  const std::size_t pis = pb.num_inputs();
  bool ok = !bd.opl_v.empty();
  for (std::size_t p = 0; p < bd.opl_v.size(); ++p)
    ok &= port_of<FieldT>(s, port_name("in0", p), PortDir::In, bd.opl_v[p]);
  for (std::size_t p = 0; p < bd.out_v.size(); ++p)
    if (in_statement<FieldT>(bd.out_v[p], pis))
      ok &= port_of<FieldT>(s, "coeff." + std::to_string(p), PortDir::In,
                            bd.out_v[p], PortClass::Advice,
                            "GS_INTT constrains it against the operand");
  for (std::size_t p = 0; p < bd.binds.size(); ++p) {
    const auto &b = bd.binds[p];
    if (!b) continue;
    const std::string pre = "bind" + std::to_string(p);
    if (b->public_wrap && in_statement<FieldT>(b->bits.empty()
                                                   ? bd.opl_v[p]
                                                   : b->bits[0], pis))
      ok &= port_var<FieldT>(s, pre + ".wrapmod", PortDir::In, b->wrap_mod,
                             PortClass::Constant);
    for (std::size_t j = 0; j < b->bits.size(); ++j)
      if (in_statement<FieldT>(b->bits[j], pis))
        ok &= port_of<FieldT>(s, pre + ".bits." + std::to_string(j), PortDir::In,
                              b->bits[j], PortClass::Shared);
    if (in_statement<FieldT>(b->wrap, pis))
      ok &= port_of<FieldT>(s, pre + ".wrap", PortDir::In, b->wrap,
                            PortClass::Advice, "booleanity + the binding");
  }
  connect_finalize(s, pis);
  if (!ok) s.valid = false;
  return s;
}

enum class KsIn : std::uint8_t {
  FusedTensor,
  Relin,
  Rotate,
};

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const RelinBoard<FieldT> &bd, std::size_t fi, KsIn ks,
                        const std::string &key_id,
                        std::size_t ) {
  ConnectSpec s;
  const bool p_factor = bd.res_arr.empty() || bd.res_arr[0].size() == 0;
  const std::string in = ks == KsIn::FusedTensor ? "t" : "in0";
  bool ok = true;

  const std::size_t pis = pb.num_inputs();
  auto pub = [&](const libsnark::pb_variable_array<FieldT> &v) {
    return in_statement<FieldT>(v, pis);
  };
  auto declare_non_boundary = [&]() {
    for (std::size_t J = 0; J < bd.evk_arr.size(); ++J)
      for (std::size_t k = 0; k < bd.evk_arr[J].size(); ++k)
        if (pub(bd.evk_arr[J][k]))
          ok &= port_of<FieldT>(
              s, "evk[" + key_id + "]." + std::to_string(J) + "." +
                     std::to_string(k),
              PortDir::In, bd.evk_arr[J][k], PortClass::Global);
    if (bd.inv_p.index != 0)
      ok &= port_var<FieldT>(s, "invp", PortDir::In, bd.inv_p,
                             PortClass::Constant);
    for (std::size_t J = 0; J < bd.modup_in.size(); ++J)
      if (pub(bd.modup_in[J]))
        ok &= port_of<FieldT>(s, "modup_in." + std::to_string(J), PortDir::In,
                              bd.modup_in[J], PortClass::Advice,
                              "mubind." + std::to_string(J) +
                                  " shared bits pin the digit across factors");
    for (std::size_t J = 0; J < bd.operands.size(); ++J)
      if (J != fi && pub(bd.operands[J]))
        ok &= port_of<FieldT>(s, "target." + std::to_string(J), PortDir::In,
                              bd.operands[J], PortClass::Advice,
                              "CT_NTT against modup_in." + std::to_string(J));
    for (std::size_t k = 0; k < bd.prod_arr.size(); ++k)
      if (pub(bd.prod_arr[k]))
        ok &= port_of<FieldT>(s, "prod." + std::to_string(k), PortDir::In,
                              bd.prod_arr[k], PortClass::Advice,
                              "KeyswitchMAC constrains it to sum(digit*evk)");
    for (std::size_t k = 0; k < bd.divr_arr.size(); ++k)
      if (pub(bd.divr_arr[k]))
        ok &= port_of<FieldT>(s, "divround." + std::to_string(k), PortDir::In,
                              bd.divr_arr[k], PortClass::Advice,
                              "mdbind." + std::to_string(k) +
                                  " shared bits pin it against the P factor");
    for (std::size_t k = 0; k < bd.ks_arr.size(); ++k)
      if (pub(bd.ks_arr[k]))
        ok &= port_of<FieldT>(s, "ks." + std::to_string(k), PortDir::In,
                              bd.ks_arr[k], PortClass::Advice,
                              "invp*(prod - ntt_back) mod-down constraint");
    for (std::size_t k = 0; k < bd.cP_arr.size(); ++k)
      if (pub(bd.cP_arr[k]))
        ok &= port_of<FieldT>(s, "cP." + std::to_string(k), PortDir::In,
                              bd.cP_arr[k], PortClass::Advice,
                              "mdbind." + std::to_string(k) +
                                  " binds it; shared with the Q factors");
    if (pub(bd.c2_diag))
      ok &= port_of<FieldT>(s, "c2diag", PortDir::In, bd.c2_diag,
                            PortClass::Advice,
                            "mu_gs_diag against operands[fi]; its bits are the "
                            "shared mubind." + std::to_string(fi));
    auto bind_ports = [&](const std::shared_ptr<RnsDigitBinding_gadget<FieldT>> &b,
                          const std::string &pre, bool shared,
                          const std::string &why) {
      if (!b) return;
      if (b->public_wrap)
        ok &= port_var<FieldT>(s, pre + ".wrapmod", PortDir::In, b->wrap_mod,
                               PortClass::Constant);
      for (std::size_t j = 0; j < b->bits.size(); ++j)
        if (pub(b->bits[j]))
          ok &= port_of<FieldT>(s, pre + ".bits." + std::to_string(j),
                                PortDir::In, b->bits[j],
                                shared ? PortClass::Shared : PortClass::Advice,
                                shared ? std::string() : why);
      if (pub(b->wrap))
        ok &= port_of<FieldT>(
            s, pre + ".wrap", PortDir::In, b->wrap, PortClass::Advice,
            b->constrain_wrap
                ? "constrained: wrap == [bits >= threshold] by this board's "
                  "prefix comparator, with bits < wrap_modulus enforced too"
                : "booleanity + the binding over the shared bits");
    };
    auto ported = [&](const libsnark::pb_variable_array<FieldT> &v) {
      if (v.size() == 0) return true;
      const std::size_t off = static_cast<std::size_t>(v[0].index) - 1;
      for (const auto &p : s.ports)
        if (p.offset == off) return true;
      return false;
    };
    for (std::size_t k = 0; k < bd.cin_arr.size(); ++k)
      if (pub(bd.cin_arr[k]) && !ported(bd.cin_arr[k]))
        ok &= port_of<FieldT>(
            s, "cin." + std::to_string(k), PortDir::In, bd.cin_arr[k],
            PortClass::Advice,
            k == 1 && (bd.rot_c1_zero || bd.do_perm)
                ? "constrained to zero on this board: a rotation's c1 is the "
                  "key-switch output alone"
                : "automorphism permutation against in_c0/in_c1");
    if (fi < bd.operands.size() && pub(bd.operands[fi]) &&
        !ported(bd.operands[fi]))
      ok &= port_of<FieldT>(s, "target." + std::to_string(fi), PortDir::In,
                            bd.operands[fi], PortClass::Advice,
                            "automorphism permutation against in_c1");

    for (std::size_t k = 0; k < bd.md_bind.size(); ++k)
      bind_ports(bd.md_bind[k], "mdbind." + std::to_string(k), true, "");
    for (std::size_t J = 0; J < bd.mu_bind.size(); ++J)
      bind_ports(bd.mu_bind[J], "mubind." + std::to_string(J), true, "");
    bind_ports(bd.mu_bind_diag, "mubind." + std::to_string(fi), true, "");
  };

  if (p_factor) {
    declare_non_boundary();
    connect_finalize(s, pb.num_inputs());
    if (!ok) s.valid = false;
    return s;
  }
  if (bd.in_c0.size() != 0) {
    ok &= port_of<FieldT>(s, port_name(in, 0), PortDir::In, bd.in_c0);
    ok &= port_of<FieldT>(s, port_name(in, 1), PortDir::In, bd.in_c1);
  } else if (ks == KsIn::Rotate) {
    ok &= port_of<FieldT>(s, port_name(in, 0), PortDir::In, bd.cin_arr[0]);
    ok &= fi < bd.operands.size() &&
          port_of<FieldT>(s, port_name(in, 1), PortDir::In, bd.operands[fi]);
  } else {
    for (std::size_t k = 0; k < bd.cin_arr.size(); ++k)
      ok &= port_of<FieldT>(s, port_name(in, k), PortDir::In, bd.cin_arr[k]);
    ok &= fi < bd.operands.size() &&
          port_of<FieldT>(s, port_name(in, bd.cin_arr.size()), PortDir::In,
                          bd.operands[fi]);
  }
  for (std::size_t k = 0; k < bd.res_arr.size(); ++k)
    ok &= port_of<FieldT>(s, port_name("out", k), PortDir::Out, bd.res_arr[k]);
  declare_non_boundary();
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

template <typename FieldT>
ConnectSpec add_connect(const libsnark::protoboard<FieldT> &pb,
                        const RegionBoard<FieldT> &board, std::size_t N) {
  ConnectSpec s;
  bool ok = !board.subs.empty();
  for (std::size_t j = 0; j < board.subs.size(); ++j) {
    const auto &sub = board.subs[j];
    const std::string pre = "m" + std::to_string(j) + ".";
    if (sub.kind == RegionMember::Mul) {
      if (sub.src[0] < 0) {
        ok &= port_of<FieldT>(s, pre + "in0.0", PortDir::In, sub.v[0]);
        ok &= port_of<FieldT>(s, pre + "in0.1", PortDir::In, sub.v[1]);
      }
      if (sub.src[1] < 0) {
        ok &= port_of<FieldT>(s, pre + "in1.0", PortDir::In, sub.v[2]);
        ok &= port_of<FieldT>(s, pre + "in1.1", PortDir::In, sub.v[3]);
      }
      ok &= port_of<FieldT>(s, pre + "t.0", PortDir::Out, sub.v[4]);
      ok &= port_of<FieldT>(s, pre + "t.1", PortDir::Out, sub.v[5]);
      ok &= port_of<FieldT>(s, pre + "t.2", PortDir::Out, sub.v[6]);
      ok &= port_of<FieldT>(s, pre + "interm.0", PortDir::In, sub.v[7],
                            PortClass::Advice,
                            "this board's own tensor cross-product constraint");
      ok &= port_of<FieldT>(s, pre + "interm.1", PortDir::In, sub.v[8],
                            PortClass::Advice,
                            "this board's own tensor cross-product constraint");
      continue;
    }
    if (sub.src[0] < 0)
      ok &= port_polys<FieldT>(s, pre + "in0", PortDir::In, sub.v[0], N);
    if (sub.kind == RegionMember::Add && sub.src[1] < 0)
      ok &= port_polys<FieldT>(s, pre + "in1", PortDir::In, sub.v[1], N);
    if (sub.kind == RegionMember::Mulcp || sub.kind == RegionMember::Addcp)
      ok &= port_of<FieldT>(s, pre + "pt", PortDir::In, sub.v[1],
                            PortClass::Constant);
    ok &= port_polys<FieldT>(s, pre + "out", PortDir::Out, sub.v[2], N);
  }
  connect_finalize(s, pb.num_inputs());
  if (!ok) s.valid = false;
  return s;
}

inline RegionSpec parse_region_spec(const std::string &topo) {
  RegionSpec out;
  const std::size_t kp = topo.find("_K_");
  if (kp == std::string::npos) return out;
  std::size_t i = kp + 3;
  const std::size_t end = topo.find("_LIMB_", i);
  const std::size_t stop = end == std::string::npos ? topo.size() : end;
  while (i < stop) {
    std::size_t j = topo.find('-', i);
    if (j == std::string::npos || j > stop) j = stop;
    const std::string tok = topo.substr(i, j - i);
    const std::size_t cp = tok.find(':');
    const std::string kind = tok.substr(0, cp);
    bool known = true;
    if (kind == "add") out.members.push_back(RegionMember::Add);
    else if (kind == "mul") out.members.push_back(RegionMember::Mul);
    else if (kind == "mulcp") out.members.push_back(RegionMember::Mulcp);
    else if (kind == "addcp") out.members.push_back(RegionMember::Addcp);
    else if (kind == "negate") out.members.push_back(RegionMember::Negate);
    else known = false;
    if (known) {
      std::vector<int> row;
      if (cp != std::string::npos) {
        std::size_t s = cp + 1;
        while (s <= tok.size()) {
          std::size_t d = tok.find('.', s);
          if (d == std::string::npos) d = tok.size();
          const std::string f = tok.substr(s, d - s);
          row.push_back(f.empty() || f == "x" ? -1 : std::atoi(f.c_str()));
          if (d == tok.size()) break;
          s = d + 1;
        }
      }
      out.srcs.push_back(std::move(row));
    }
    i = j + 1;
  }
  return out;
}

inline std::vector<RegionMember> parse_region_members(const std::string &topo) {
  return parse_region_spec(topo).members;
}

}
}

#endif
