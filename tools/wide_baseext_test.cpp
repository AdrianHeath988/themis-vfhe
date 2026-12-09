// Isolated unit test for vfhe::WideBaseExtend_gadget — the multi-special-prime
// key-switch mod-down base-extension binding. Builds the gadget over the big-int
// SNARK field with random data (nP=2 source primes ~61-bit, a few 28-bit target
// primes). Two modes:
//   default      : pb.is_satisfied() honest + negtest (fast, large N).
//   RUN_SNARK=1  : a full lattice-zkSNARK round-trip (CRS gen + prove + verify) at
//                  small N — confirms the new gadget produces a VERIFYING proof in
//                  the real prover (the core of prove_relin_multip's mod-down), not
//                  just an R1CS-satisfiable system. No HEVM; pure prover.

#include "vfhe/gadgets/WideBaseExtend_gadget.h"
#include "vfhe/gadgets/WideRangeP_gadget.h"
#include "vfhe/TraceLayout.h"

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

using BigFp = Fp_b60_template_pp<LWE::B60FpParamsBase>;
using BigRing = Ring_common_big_pp<LWE::B60Cbig::q_log>;
using FieldT = libff::Fr<BigFp>;

static const std::vector<std::uint64_t> Pv = {2305843009213693951ULL,
                                              2305843009213693967ULL};
static const std::vector<std::uint64_t> qi = {268435399ULL, 268435367ULL,
                                              268435361ULL};

// Builds a protoboard with the wide base-extension gadget over n coefficients of
// random X ∈ [0,P). Returns the gadget (kept alive by caller via shared_ptr) so
// primary/auxiliary inputs stay valid. `public_bits=false` puts the bits/quotients
// in the auxiliary (private) region (set_input_sizes before the gadget ctor).
static std::shared_ptr<vfhe::WideBaseExtend_gadget<FieldT>> build(
    libsnark::protoboard<FieldT> &pb, std::size_t n, bool public_bits) {
  unsigned __int128 P = (unsigned __int128)Pv[0] * (unsigned __int128)Pv[1];
  std::mt19937_64 rng(0xC0FFEEULL);
  std::vector<unsigned __int128> X(n);
  for (std::size_t j = 0; j < n; ++j) {
    unsigned __int128 hi = rng(), lo = rng();
    X[j] = ((hi << 64) | lo) % P;
  }
  std::vector<std::vector<std::uint64_t>> advice(Pv.size(), std::vector<std::uint64_t>(n));
  std::vector<std::vector<std::uint64_t>> xq(qi.size(), std::vector<std::uint64_t>(n));
  for (std::size_t j = 0; j < n; ++j) {
    for (std::size_t v = 0; v < Pv.size(); ++v)
      advice[v][j] = (std::uint64_t)(X[j] % (unsigned __int128)Pv[v]);
    for (std::size_t i = 0; i < qi.size(); ++i)
      xq[i][j] = (std::uint64_t)(X[j] % (unsigned __int128)qi[i]);
  }

  std::vector<libsnark::pb_variable_array<FieldT>> xmodP(Pv.size()), xmodq(qi.size());
  for (auto &a : xmodP) a.allocate(pb, n, "xmodP");
  for (auto &a : xmodq) a.allocate(pb, n, "xmodq");
  if (!public_bits) pb.set_input_sizes((Pv.size() + qi.size()) * n);

  auto g = std::make_shared<vfhe::WideBaseExtend_gadget<FieldT>>(
      pb, xmodP, xmodq, Pv, qi, n, "wbe");
  if (public_bits) pb.set_input_sizes((Pv.size() + qi.size()) * n);
  g->generate_r1cs_constraints();

  for (std::size_t v = 0; v < Pv.size(); ++v)
    for (std::size_t j = 0; j < n; ++j)
      pb.val(xmodP[v][j]) = FieldT((unsigned long)advice[v][j]);
  for (std::size_t i = 0; i < qi.size(); ++i)
    for (std::size_t j = 0; j < n; ++j)
      pb.val(xmodq[i][j]) = FieldT((unsigned long)xq[i][j]);
  g->generate_r1cs_witness(advice);
  return g;  // gadget exposes xmodq (public member) for the negtest
}

int main() {
  auto prg = std::make_unique<LWERandomness::PseudoRandomGenerator>();
  auto dg = std::make_unique<LWERandomness::DiscreteGaussian>(
      LWE::B60Cbig::width, LWE::expand, *prg);
  libsnark::public_params_init<BigFp, BigRing>(prg.get(), dg.get());

  // ---- is_satisfied + negtest (n=64) ----
  {
    libsnark::protoboard<FieldT> pb;
    auto g = build(pb, 64, /*public_bits=*/false);
    std::cout << "[wide-baseext] B=" << g->B << " constraints=" << pb.num_constraints()
              << " vars=" << pb.num_variables() << "\n";
    const bool ok = pb.is_satisfied();
    std::cout << "[wide-baseext] honest is_satisfied=" << ok << " (want 1)\n";
    pb.val(g->xmodq[0][0]) = pb.val(g->xmodq[0][0]) + FieldT::one();
    const bool neg = pb.is_satisfied();
    std::cout << "[wide-baseext] negtest is_satisfied=" << neg << " (want 0)\n";
    if (!ok || neg) {
      std::cout << "[wide-baseext] FAIL\n";
      return 1;
    }
  }

  // ---- full lattice-zkSNARK round-trip (small N), gated (heavy-ish CRS) ----
  if (std::getenv("RUN_SNARK")) {
    libsnark::protoboard<FieldT> pb;
    auto g = build(pb, 4, /*public_bits=*/true);
    std::cout << "[wide-baseext] SNARK: constraints=" << pb.num_constraints()
              << " primary=" << pb.primary_input().size() << "\n";
    using CRS = libsnark::r1cs_lattice_snark_crs<BigFp, BigRing, LWE::B60Cbig>;
    using VK = libsnark::r1cs_lattice_snark_verification_key<BigFp, BigRing, LWE::B60Cbig>;
    auto crs = std::make_unique<CRS>();
    auto vk = std::make_unique<VK>();
    libsnark::r1cs_lattice_snark_generator<BigFp, BigRing, LWE::B60Cbig>(
        pb.get_constraint_system(), *crs, *vk);
    auto proof = libsnark::r1cs_lattice_snark_prove<BigFp, BigRing, LWE::B60Cbig>(
        *crs, pb.primary_input(), pb.auxiliary_input());
    const bool ok = libsnark::r1cs_lattice_snark_verify<BigFp, BigRing, LWE::B60Cbig>(
        *vk, pb.primary_input(), proof);
    std::cout << "[wide-baseext] SNARK verify=" << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) {
      std::cout << "[wide-baseext] FAIL\n";
      return 1;
    }
  }

  // ---- WideRangeP: the per-prime split's big-field X<P range proof ----
  // (the per-prime residue bindings reuse the production RnsDigitBinding with
  // wrap=0 in F_{q_i}/F_{Pᵥ}, sharing these xbits — validated in the single-P path.)
  {
    const std::size_t n = 64;
    unsigned __int128 P = (unsigned __int128)Pv[0] * (unsigned __int128)Pv[1];
    std::size_t B = vfhe::WideRangeP_gadget<FieldT>::bitlen(P);
    std::mt19937_64 rng(0x1234ULL);
    std::vector<unsigned __int128> X(n);
    for (std::size_t j = 0; j < n; ++j) {
      unsigned __int128 hi = rng(), lo = rng();
      X[j] = ((hi << 64) | lo) % P;
    }
    libsnark::protoboard<FieldT> pb;
    std::vector<libsnark::pb_variable_array<FieldT>> xbits(n);
    for (auto &xb : xbits) xb.allocate(pb, B, "xbits");
    pb.set_input_sizes(n * B);  // xbits public (shared with per-prime proofs)
    vfhe::WideRangeP_gadget<FieldT> g(pb, xbits, P, n, "wrp");
    g.generate_r1cs_constraints();
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t k = 0; k < B; ++k)
        pb.val(xbits[j][k]) = ((X[j] >> k) & 1) ? FieldT::one() : FieldT::zero();
    g.generate_r1cs_witness(X);
    std::cout << "[wide-rangeP] B=" << B << " constraints=" << pb.num_constraints() << "\n";
    const bool ok = pb.is_satisfied();
    std::cout << "[wide-rangeP] honest is_satisfied=" << ok << " (want 1)\n";
    // negtest: flip a bit of X (Y now inconsistent ⇒ X+Y != P-1).
    pb.val(xbits[0][0]) = (pb.val(xbits[0][0]) == FieldT::zero()) ? FieldT::one() : FieldT::zero();
    const bool neg = pb.is_satisfied();
    std::cout << "[wide-rangeP] negtest is_satisfied=" << neg << " (want 0)\n";
    if (!ok || neg) {
      std::cout << "[wide-rangeP] FAIL\n";
      return 1;
    }
    if (std::getenv("RUN_SNARK")) {
      libsnark::protoboard<FieldT> pb2;
      std::vector<libsnark::pb_variable_array<FieldT>> xb2(4);
      for (auto &xb : xb2) xb.allocate(pb2, B, "xbits");
      pb2.set_input_sizes(4 * B);
      std::vector<unsigned __int128> X2(X.begin(), X.begin() + 4);
      vfhe::WideRangeP_gadget<FieldT> g2(pb2, xb2, P, 4, "wrp2");
      g2.generate_r1cs_constraints();
      for (std::size_t j = 0; j < 4; ++j)
        for (std::size_t k = 0; k < B; ++k)
          pb2.val(xb2[j][k]) = ((X2[j] >> k) & 1) ? FieldT::one() : FieldT::zero();
      g2.generate_r1cs_witness(X2);
      using CRS = libsnark::r1cs_lattice_snark_crs<BigFp, BigRing, LWE::B60Cbig>;
      using VK = libsnark::r1cs_lattice_snark_verification_key<BigFp, BigRing, LWE::B60Cbig>;
      auto crs = std::make_unique<CRS>();
      auto vk = std::make_unique<VK>();
      libsnark::r1cs_lattice_snark_generator<BigFp, BigRing, LWE::B60Cbig>(
          pb2.get_constraint_system(), *crs, *vk);
      auto proof = libsnark::r1cs_lattice_snark_prove<BigFp, BigRing, LWE::B60Cbig>(
          *crs, pb2.primary_input(), pb2.auxiliary_input());
      const bool sok = libsnark::r1cs_lattice_snark_verify<BigFp, BigRing, LWE::B60Cbig>(
          *vk, pb2.primary_input(), proof);
      std::cout << "[wide-rangeP] SNARK verify=" << (sok ? "PASS" : "FAIL") << "\n";
      if (!sok) {
        std::cout << "[wide-rangeP] FAIL\n";
        return 1;
      }
    }
  }

  // ---- REAL mod-down on a captured multi-P rotate (resolves the ±PHalf centring) ----
  // MODOWN_REAL=<dump from TestDumpRotateMultiP>. Extracts md_advice + md_divround,
  // forms X = c_P + PHalf (ModUpPtoQ's centring): xmodP_v = (advice_v+PHalf) mod Pᵥ,
  // xmodq_i = (divround_i+PHalf) mod q_i, and proves divround = base-extension(advice)
  // via WideBaseExtend on REAL residues. is_satisfied (all coeffs) + SNARK (subset).
  if (const char *path = std::getenv("MODOWN_REAL")) {
    std::ifstream f(path, std::ios::binary);
    std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(f)),
                                  std::istreambuf_iterator<char>());
    auto h = [&](std::size_t i) {
      std::uint64_t v;
      std::memcpy(&v, raw.data() + i * 8, 8);
      return v;
    };
    const std::size_t N = h(0), L = h(1), nP = h(2), d = h(3);
    std::vector<std::uint64_t> Qp(L), Pp(nP);
    for (std::size_t i = 0; i < L; ++i) Qp[i] = h(4 + i);
    for (std::size_t v = 0; v < nP; ++v) Pp[v] = h(4 + L + v);
    const std::uint8_t *buf = raw.data() + (4 + L + nP) * 8;
    auto g = vfhe::layout_relin_multip(N, L, nP, d, 2);
    auto adv = reinterpret_cast<const std::uint64_t *>(buf + g.md_advice_byte_offset);
    auto dvr = reinterpret_cast<const std::uint64_t *>(buf + g.md_divround_byte_offset);

    unsigned __int128 P = 1;
    for (std::size_t v = 0; v < nP; ++v) P *= (unsigned __int128)Pp[v];
    const unsigned __int128 PHalf = P >> 1;
    const std::size_t k = 0;  // one ciphertext component
    const std::size_t nbig = N < 256 ? N : 256;

    auto run_real = [&](std::size_t n, bool snark) -> bool {
      std::vector<std::vector<std::uint64_t>> xmodP(nP, std::vector<std::uint64_t>(n));
      std::vector<std::vector<std::uint64_t>> xmodq(L, std::vector<std::uint64_t>(n));
      for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t v = 0; v < nP; ++v) {
          std::uint64_t a = adv[(k * nP + v) * N + j];
          xmodP[v][j] = (std::uint64_t)(((unsigned __int128)a + PHalf) % (unsigned __int128)Pp[v]);
        }
        for (std::size_t i = 0; i < L; ++i) {
          std::uint64_t dr = dvr[(k * L + i) * N + j];
          xmodq[i][j] = (std::uint64_t)(((unsigned __int128)dr + PHalf) % (unsigned __int128)Qp[i]);
        }
      }
      libsnark::protoboard<FieldT> pb;
      std::vector<libsnark::pb_variable_array<FieldT>> xP(nP), xq(L);
      for (auto &a : xP) a.allocate(pb, n, "xmodP");
      for (auto &a : xq) a.allocate(pb, n, "xmodq");
      if (snark) pb.set_input_sizes((nP + L) * n);
      vfhe::WideBaseExtend_gadget<FieldT> wbe(pb, xP, xq, Pp, Qp, n, "real");
      if (!snark) pb.set_input_sizes((nP + L) * n);
      wbe.generate_r1cs_constraints();
      for (std::size_t v = 0; v < nP; ++v)
        for (std::size_t j = 0; j < n; ++j) pb.val(xP[v][j]) = FieldT((unsigned long)xmodP[v][j]);
      for (std::size_t i = 0; i < L; ++i)
        for (std::size_t j = 0; j < n; ++j) pb.val(xq[i][j]) = FieldT((unsigned long)xmodq[i][j]);
      wbe.generate_r1cs_witness(xmodP);
      if (!snark) return pb.is_satisfied();
      using CRS = libsnark::r1cs_lattice_snark_crs<BigFp, BigRing, LWE::B60Cbig>;
      using VK = libsnark::r1cs_lattice_snark_verification_key<BigFp, BigRing, LWE::B60Cbig>;
      auto crs = std::make_unique<CRS>();
      auto vk = std::make_unique<VK>();
      libsnark::r1cs_lattice_snark_generator<BigFp, BigRing, LWE::B60Cbig>(
          pb.get_constraint_system(), *crs, *vk);
      auto proof = libsnark::r1cs_lattice_snark_prove<BigFp, BigRing, LWE::B60Cbig>(
          *crs, pb.primary_input(), pb.auxiliary_input());
      return libsnark::r1cs_lattice_snark_verify<BigFp, BigRing, LWE::B60Cbig>(
          *vk, pb.primary_input(), proof);
    };

    std::cout << "[modown-real] N=" << N << " L=" << L << " nP=" << nP << " d=" << d
              << " (checking " << nbig << " coeffs)\n";
    const bool ok = run_real(nbig, false);
    std::cout << "[modown-real] is_satisfied=" << ok << " (want 1)\n";
    if (!ok) {
      std::cout << "[modown-real] FAIL (PHalf centring mismatch?)\n";
      return 1;
    }
    if (std::getenv("RUN_SNARK")) {
      const bool sok = run_real(4, true);
      std::cout << "[modown-real] SNARK verify=" << (sok ? "PASS" : "FAIL") << "\n";
      if (!sok) return 1;
    }

    // ---- mod-UP grouped base extension on the SAME real data ----
    // Digit i covers in-group Q-factors [i*nP,(i+1)*nP); its integer base-extends
    // into every OTHER factor (other Q + all P). Same gadget, source=in-group
    // modup_coeff (the input residues), target=out-of-group modup_coeff. Resolves
    // the mod-up centring (try non-centred wrap=0 then centred wrap=group/2).
    auto mc = reinterpret_cast<const std::uint64_t *>(buf + g.modup_coeff_byte_offset);
    auto coeff = [&](std::size_t fi, std::size_t i, std::size_t j) {
      return mc[(fi * d + i) * N + j];
    };
    const std::size_t nm = N < 256 ? N : 256;
    auto run_modup = [&](std::size_t i, unsigned __int128 phalf) -> bool {
      std::vector<std::uint64_t> sp, tp;       // source / target primes
      std::vector<std::size_t> sf, tf;         // source / target factor indices
      for (std::size_t fi = 0; fi < L + nP; ++fi) {
        const bool ingrp = fi >= i * nP && fi < (i + 1) * nP && fi < L;
        std::uint64_t prime = fi < L ? Qp[fi] : Pp[fi - L];
        if (ingrp) { sp.push_back(prime); sf.push_back(fi); }
        else { tp.push_back(prime); tf.push_back(fi); }
      }
      std::vector<std::vector<std::uint64_t>> xP(sp.size(), std::vector<std::uint64_t>(nm));
      std::vector<std::vector<std::uint64_t>> xq(tp.size(), std::vector<std::uint64_t>(nm));
      for (std::size_t j = 0; j < nm; ++j) {
        for (std::size_t s = 0; s < sp.size(); ++s)
          xP[s][j] = (std::uint64_t)(((unsigned __int128)coeff(sf[s], i, j) + phalf) % (unsigned __int128)sp[s]);
        for (std::size_t t = 0; t < tp.size(); ++t)
          xq[t][j] = (std::uint64_t)(((unsigned __int128)coeff(tf[t], i, j) + phalf) % (unsigned __int128)tp[t]);
      }
      libsnark::protoboard<FieldT> pb;
      std::vector<libsnark::pb_variable_array<FieldT>> aP(sp.size()), aq(tp.size());
      for (auto &a : aP) a.allocate(pb, nm, "xmodP");
      for (auto &a : aq) a.allocate(pb, nm, "xmodq");
      vfhe::WideBaseExtend_gadget<FieldT> wbe(pb, aP, aq, sp, tp, nm, "modup");
      pb.set_input_sizes((sp.size() + tp.size()) * nm);
      wbe.generate_r1cs_constraints();
      for (std::size_t s = 0; s < sp.size(); ++s)
        for (std::size_t j = 0; j < nm; ++j) pb.val(aP[s][j]) = FieldT((unsigned long)xP[s][j]);
      for (std::size_t t = 0; t < tp.size(); ++t)
        for (std::size_t j = 0; j < nm; ++j) pb.val(aq[t][j]) = FieldT((unsigned long)xq[t][j]);
      wbe.generate_r1cs_witness(xP);
      return pb.is_satisfied();
    };
    bool allup = true;
    for (std::size_t i = 0; i < d; ++i) {
      unsigned __int128 grp = 1;
      for (std::size_t fi = i * nP; fi < (i + 1) * nP && fi < L; ++fi) grp *= (unsigned __int128)Qp[fi];
      bool z = run_modup(i, 0), c = run_modup(i, grp >> 1);
      std::cout << "[modup-real] digit " << i << " wrap=0:" << z << " wrap=grp/2:" << c << "\n";
      allup = allup && (z || c);
    }
    if (!allup) {
      std::cout << "[modup-real] FAIL (no centring matched)\n";
      return 1;
    }
  }

  std::cout << "[wide-baseext] PASS\n";
  return 0;
}
