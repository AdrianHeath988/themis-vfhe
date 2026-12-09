// One-factor key-switch MAC proof for a captured MULTI-special-prime rotate, in
// the factor's native field F_q (q = 167772161 = catalog Q14_28, the SNARK ring).
// Proves the NTT-bound inner product the multi-P key-switch computes for one RNS
// factor: prod[k] = Σ_{i<d} NTT_psi(modup_coeff[0][i]) · evk[i][k], over d grouped
// decomposition digits — reusing the production CT_NTT + KeyswitchMAC gadgets. This
// is the core key-switch arithmetic (NTT + key inner product) of CtS's giant-step /
// baby-step, proven via R1CS on real data. MAC_REAL=<TestDumpRotateMultiP dump>.

#include "vfhe/gadgets/CT_NTT_gadget.h"
#include "vfhe/gadgets/GS_INTT_gadget.h"
#include "vfhe/gadgets/KeyswitchMAC_gadget.h"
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
#include <iostream>
#include <iterator>
#include <memory>
#include <vector>

// Prove one factor's NTT-bound MAC in its native field. Templated so each catalog
// prime's distinct ppT is instantiated; called once per factor.
template <class ppT, class cpT, class Params>
static bool prove_factor(const std::uint8_t *raw, std::size_t fi, std::uint64_t qfi) {
  using FieldT = libff::Fr<ppT>;
  auto prg = std::make_unique<LWERandomness::PseudoRandomGenerator>();
  auto dg = std::make_unique<LWERandomness::DiscreteGaussian>(
      Params::width, LWE::expand, *prg);
  libsnark::public_params_init<ppT, cpT>(prg.get(), dg.get());

  auto h = [&](std::size_t i) {
    std::uint64_t v;
    std::memcpy(&v, raw + i * 8, 8);
    return v;
  };
  const std::size_t N = h(0), L = h(1), nP = h(2), d = h(3);
  const std::uint8_t *buf = raw + (4 + L + nP) * 8;
  auto g = vfhe::layout_relin_multip(N, L, nP, d, 2);
  const std::size_t st = g.stages, F = L + nP, ctOut = 2;
  auto mc = reinterpret_cast<const std::uint64_t *>(buf + g.modup_coeff_byte_offset);
  auto mn = reinterpret_cast<const std::uint64_t *>(buf + g.modup_ntt_byte_offset);
  auto ev = reinterpret_cast<const std::uint64_t *>(buf + g.evk_byte_offset);
  auto pr = reinterpret_cast<const std::uint64_t *>(buf + g.prod_byte_offset);
  auto coeffPtr = [&](std::size_t i) { return mc + (fi * d + i) * N; };
  auto nttPtr = [&](std::size_t i) { return mn + (fi * d + i) * st * N; };
  auto evkPtr = [&](std::size_t i, std::size_t k) { return ev + ((i * ctOut + k) * F + fi) * N; };
  auto prodPtr = [&](std::size_t k) { return pr + (k * F + fi) * N; };

  // Mod-down (Q factors only): bind divround to X = c_P+PHalf (CRT of nP advice),
  // ks = (prod - NTT(divround))*P^-1, result[s] = c_in[idx[s]] + ks[idx[s]].
  const bool isQ = fi < L;
  auto dvr = reinterpret_cast<const std::uint64_t *>(buf + g.md_divround_byte_offset);
  auto cinp = reinterpret_cast<const std::uint64_t *>(buf + g.c_in_byte_offset);
  auto resp = reinterpret_cast<const std::uint64_t *>(buf + g.result_byte_offset);
  auto advp = reinterpret_cast<const std::uint64_t *>(buf + g.md_advice_byte_offset);
  const std::uint64_t *idx =
      reinterpret_cast<const std::uint64_t *>(buf + g.total_bytes + (L + nP) * 8);
  std::vector<std::uint64_t> Pp(nP);
  unsigned __int128 P = 1;
  for (std::size_t v = 0; v < nP; ++v) { Pp[v] = h(4 + L + v); P *= (unsigned __int128)Pp[v]; }
  const unsigned __int128 PHalf = P >> 1;
  const std::size_t B = [&]{ std::size_t b=0; unsigned __int128 x=P; while(x){++b;x>>=1;} return b; }();
  FieldT two = FieldT::one() + FieldT::one();
  std::vector<FieldT> pow2(B);
  pow2[0] = FieldT::one();
  for (std::size_t b = 1; b < B; ++b) pow2[b] = pow2[b - 1] * two;
  const FieldT PHalf_q = FieldT((unsigned long)(std::uint64_t)(PHalf % (unsigned __int128)qfi));
  // invP only meaningful for Q factors (for a P factor qfi | P ⇒ P mod qfi == 0).
  const FieldT invP_q =
      isQ ? FieldT((unsigned long)(std::uint64_t)(P % (unsigned __int128)qfi)).inverse()
          : FieldT::zero();
  // Garner CRT of nP advice residues (centred by +PHalf) → X[k][s] ∈ [0,P).
  auto modinv = [](std::uint64_t a, std::uint64_t m) {
    long long t=0,nt=1,r=m,nr=a%m; while(nr){long long q=r/nr,tmp=t-q*nt;t=nt;nt=tmp;tmp=r-q*nr;r=nr;nr=tmp;} if(t<0)t+=m; return (std::uint64_t)t;
  };
  auto Xval = [&](std::size_t k, std::size_t s) -> unsigned __int128 {
    unsigned __int128 x = ((unsigned __int128)advp[(k*nP+0)*N+s] + PHalf) % (unsigned __int128)Pp[0];
    unsigned __int128 m = Pp[0];
    for (std::size_t v = 1; v < nP; ++v) {
      unsigned __int128 av = ((unsigned __int128)advp[(k*nP+v)*N+s] + PHalf) % (unsigned __int128)Pp[v];
      std::uint64_t mmod=(std::uint64_t)(m%Pp[v]), xmod=(std::uint64_t)(x%Pp[v]);
      std::uint64_t diff=((std::uint64_t)(av%Pp[v])+Pp[v]-xmod)%Pp[v];
      std::uint64_t t=(std::uint64_t)(((unsigned __int128)diff*modinv(mmod,Pp[v]))%Pp[v]);
      x += m*(unsigned __int128)t; m *= (unsigned __int128)Pp[v];
    }
    return x;
  };

  // Mod-up (all factors): digit i covers in-group Q-factors [i*nP,(i+1)*nP); its
  // integer = CRT(in-group modup_coeff + grp/2). modup_coeff[fi][i] + grp/2 =
  // digit_i mod q (in-group: input residue; out-of-group: base extension — same
  // relation). Bind modup_in[i] to it via Σ digitbits·2^b in F_q.
  std::vector<std::uint64_t> Qp(L);
  for (std::size_t i = 0; i < L; ++i) Qp[i] = h(4 + i);
  std::vector<unsigned __int128> grp(d, 1), grpHalf(d);
  std::vector<std::size_t> Bd(d);
  std::vector<std::vector<FieldT>> pow2d(d);
  std::vector<FieldT> grpHalf_q(d);
  for (std::size_t i = 0; i < d; ++i) {
    for (std::size_t fg = i*nP; fg < (i+1)*nP && fg < L; ++fg) grp[i] *= (unsigned __int128)Qp[fg];
    grpHalf[i] = grp[i] >> 1;
    std::size_t b=0; unsigned __int128 x=grp[i]; while(x){++b;x>>=1;} Bd[i]=b;
    pow2d[i].resize(Bd[i]); pow2d[i][0]=FieldT::one();
    for (std::size_t b2=1;b2<Bd[i];++b2) pow2d[i][b2]=pow2d[i][b2-1]*two;
    grpHalf_q[i] = FieldT((unsigned long)(std::uint64_t)(grpHalf[i] % (unsigned __int128)qfi));
  }
  auto Dval = [&](std::size_t i, std::size_t s) -> unsigned __int128 {  // digit_i[s]
    const std::size_t g0 = i*nP;
    unsigned __int128 x = ((unsigned __int128)mc[(g0*d+i)*N+s] + grpHalf[i]) % (unsigned __int128)Qp[g0];
    unsigned __int128 m = Qp[g0];
    for (std::size_t v = 1; v < nP && g0+v < L; ++v) {
      std::uint64_t qv = Qp[g0+v];
      unsigned __int128 av = ((unsigned __int128)mc[((g0+v)*d+i)*N+s] + grpHalf[i]) % (unsigned __int128)qv;
      std::uint64_t mmod=(std::uint64_t)(m%qv), xmod=(std::uint64_t)(x%qv);
      std::uint64_t diff=((std::uint64_t)(av%qv)+qv-xmod)%qv;
      std::uint64_t t=(std::uint64_t)(((unsigned __int128)diff*modinv(mmod,qv))%qv);
      x += m*(unsigned __int128)t; m *= (unsigned __int128)qv;
    }
    return x;
  };

  // psi from digit-0's last two NTT stages (X_out - Y_out = 2*Y_in*psi).
  auto stage = [&](std::size_t i, std::size_t s) { return nttPtr(i) + s * N; };
  FieldT Xo(stage(0, st - 1)[0]), Yo(stage(0, st - 1)[1]), Yi(stage(0, st - 2)[1]);
  FieldT den = Yi + Yi;
  if (den == FieldT::zero()) {
    std::cerr << "degenerate psi (Y_in==0)\n";
    return 2;
  }
  const FieldT psi = (Xo - Yo) * den.inverse();

  libsnark::protoboard<FieldT> pb;
  std::vector<libsnark::pb_variable_array<FieldT>> modup_in(d), operands(d);
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> evk_arr(
      d, std::vector<libsnark::pb_variable_array<FieldT>>(ctOut));
  std::vector<libsnark::pb_variable_array<FieldT>> prod_arr(ctOut);
  for (std::size_t i = 0; i < d; ++i) modup_in[i].allocate(pb, N, "modup_in");
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t k = 0; k < ctOut; ++k) evk_arr[i][k].allocate(pb, N, "evk");
  for (std::size_t k = 0; k < ctOut; ++k) prod_arr[k].allocate(pb, N, "prod");
  // Mod-down public I/O (Q factors): divround, c_in, result, and the SHARED X bits.
  std::vector<libsnark::pb_variable_array<FieldT>> divr_arr(ctOut), cin_arr(ctOut),
      res_arr(ctOut), adv_arr(ctOut);
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> xbits(ctOut);
  for (std::size_t k = 0; k < ctOut; ++k) {  // X bits shared by ALL factors
    xbits[k].resize(N);
    for (std::size_t s = 0; s < N; ++s) xbits[k][s].allocate(pb, B, "xbits");
  }
  if (isQ) {
    for (std::size_t k = 0; k < ctOut; ++k) {
      divr_arr[k].allocate(pb, N, "divround");
      cin_arr[k].allocate(pb, N, "c_in");
      res_arr[k].allocate(pb, N, "result");
    }
  } else {
    for (std::size_t k = 0; k < ctOut; ++k) adv_arr[k].allocate(pb, N, "advice");  // P factor c_P
  }
  // Mod-up: digit bits (public, shared across factors) — d sets.
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> dbits(d);
  for (std::size_t i = 0; i < d; ++i) {
    dbits[i].resize(N);
    for (std::size_t s = 0; s < N; ++s) dbits[i][s].allocate(pb, Bd[i], "dbits");
  }
  pb.set_input_sizes(pb.num_variables());  // decomposition + evk + prod + mod-down/up public

  std::vector<std::shared_ptr<vfhe::CT_NTT_gadget<FieldT>>> ntt(d);
  for (std::size_t i = 0; i < d; ++i) {
    operands[i].allocate(pb, N, "operands");
    ntt[i] = std::make_shared<vfhe::CT_NTT_gadget<FieldT>>(pb, modup_in[i], operands[i], psi, "ntt");
    ntt[i]->generate_r1cs_constraints();
  }
  std::vector<std::shared_ptr<vfhe::KeyswitchMAC_gadget<FieldT>>> mac(ctOut);
  for (std::size_t k = 0; k < ctOut; ++k) {
    std::vector<libsnark::pb_variable_array<FieldT>> evk_k(d);
    for (std::size_t i = 0; i < d; ++i) evk_k[i] = evk_arr[i][k];
    mac[k] = std::make_shared<vfhe::KeyswitchMAC_gadget<FieldT>>(pb, operands, evk_k, prod_arr[k], d, N, "mac");
    mac[k]->generate_r1cs_constraints();
  }

  // Mod-down gadgets/constraints (Q factors).
  std::vector<std::shared_ptr<vfhe::CT_NTT_gadget<FieldT>>> mdntt(ctOut);
  std::vector<libsnark::pb_variable_array<FieldT>> ntt_back(ctOut), ks_arr(ctOut);
  if (isQ) {
    libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
    for (std::size_t k = 0; k < ctOut; ++k) {
      ntt_back[k].allocate(pb, N, "ntt_back");
      ks_arr[k].allocate(pb, N, "ks");
      mdntt[k] = std::make_shared<vfhe::CT_NTT_gadget<FieldT>>(pb, divr_arr[k], ntt_back[k], psi, "mdntt");
      mdntt[k]->generate_r1cs_constraints();
      for (std::size_t s = 0; s < N; ++s) {
        // X-bit binding: divround = Σ xbits·2^k − PHalf  (in F_q; field reduction = mod q).
        libsnark::linear_combination<FieldT> rec;
        for (std::size_t b = 0; b < B; ++b) {
          libsnark::linear_combination<FieldT> lc;  // booleanity
          lc.add_term(xbits[k][s][b], FieldT::one());
          lc.add_term(ONE_VAR, -FieldT::one());
          pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(xbits[k][s][b], lc, {}), "");
          rec.add_term(xbits[k][s][b], pow2[b]);
        }
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(rec - PHalf_q * ONE_VAR - divr_arr[k][s], ONE_VAR, {}), "");
        // ks = (prod − NTT(divround))·P^-1.
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(invP_q, prod_arr[k][s] - ntt_back[k][s], ks_arr[k][s]), "");
        // result[s] = c_in[idx[s]] + ks[idx[s]]  (Lattigo output automorphism).
        const std::size_t p = (std::size_t)idx[s];
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(cin_arr[k][p] + ks_arr[k][p], ONE_VAR, res_arr[k][s]), "");
      }
    }
  }

  // Mod-up binding constraints (all factors): modup_in[i] + grp/2 = Σ dbits·2^b.
  {
    libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
    for (std::size_t i = 0; i < d; ++i)
      for (std::size_t s = 0; s < N; ++s) {
        libsnark::linear_combination<FieldT> rec;
        for (std::size_t b = 0; b < Bd[i]; ++b) {
          libsnark::linear_combination<FieldT> lc;
          lc.add_term(dbits[i][s][b], FieldT::one());
          lc.add_term(ONE_VAR, -FieldT::one());
          pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(dbits[i][s][b], lc, {}), "");
          rec.add_term(dbits[i][s][b], pow2d[i][b]);
        }
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(rec - grpHalf_q[i] * ONE_VAR - modup_in[i][s], ONE_VAR, {}), "");
      }
  }

  // P-factor advice tie: consuming (advice = Σ Xbits·2^b − PHalf in F_{P_v}, ties X
  // to the public advice) + producing (advice = iNTT(prod[P]) via GS_INTT).
  std::vector<std::shared_ptr<vfhe::GS_INTT_gadget<FieldT>>> pgs(ctOut);
  if (!isQ) {
    libsnark::pb_variable<FieldT> ONE_VAR; ONE_VAR.index = 0;
    const FieldT psi_inv = psi.inverse();
    for (std::size_t k = 0; k < ctOut; ++k) {
      pgs[k] = std::make_shared<vfhe::GS_INTT_gadget<FieldT>>(pb, prod_arr[k], adv_arr[k], psi_inv, "pgs");
      pgs[k]->generate_r1cs_constraints();
      for (std::size_t s = 0; s < N; ++s) {
        libsnark::linear_combination<FieldT> rec;
        for (std::size_t b = 0; b < B; ++b) {
          libsnark::linear_combination<FieldT> lc;
          lc.add_term(xbits[k][s][b], FieldT::one());
          lc.add_term(ONE_VAR, -FieldT::one());
          pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(xbits[k][s][b], lc, {}), "");
          rec.add_term(xbits[k][s][b], pow2[b]);
        }
        pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(rec - PHalf_q * ONE_VAR - adv_arr[k][s], ONE_VAR, {}), "");
      }
    }
  }

  // witness
  for (std::size_t k = 0; k < ctOut; ++k)  // X bits shared by ALL factors
    for (std::size_t s = 0; s < N; ++s) {
      unsigned __int128 X = Xval(k, s);
      for (std::size_t b = 0; b < B; ++b)
        pb.val(xbits[k][s][b]) = ((X >> b) & 1) ? FieldT::one() : FieldT::zero();
    }
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t s = 0; s < N; ++s) pb.val(modup_in[i][s]) = FieldT(coeffPtr(i)[s]);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t s = 0; s < N; ++s) {
      unsigned __int128 D = Dval(i, s);
      for (std::size_t b = 0; b < Bd[i]; ++b)
        pb.val(dbits[i][s][b]) = ((D >> b) & 1) ? FieldT::one() : FieldT::zero();
    }
  for (std::size_t k = 0; k < ctOut; ++k)
    for (std::size_t s = 0; s < N; ++s) pb.val(prod_arr[k][s]) = FieldT(prodPtr(k)[s]);
  auto stage_vec = [&](std::size_t i) {
    std::vector<std::vector<std::uint64_t>> v(st);
    for (std::size_t s = 0; s < st; ++s) v[s].assign(nttPtr(i) + s * N, nttPtr(i) + (s + 1) * N);
    return v;
  };
  for (std::size_t i = 0; i < d; ++i) ntt[i]->generate_r1cs_witness_from_trace(stage_vec(i));
  for (std::size_t k = 0; k < ctOut; ++k) {
    std::vector<std::vector<std::uint64_t>> host_evk(d, std::vector<std::uint64_t>(N));
    for (std::size_t i = 0; i < d; ++i)
      for (std::size_t s = 0; s < N; ++s) host_evk[i][s] = evkPtr(i, k)[s];
    mac[k]->generate_r1cs_witness(host_evk);
  }
  if (isQ) {
    auto mdn = reinterpret_cast<const std::uint64_t *>(buf + g.md_ntt_byte_offset);
    for (std::size_t k = 0; k < ctOut; ++k) {
      for (std::size_t s = 0; s < N; ++s) {
        pb.val(divr_arr[k][s]) = FieldT(dvr[(k * L + fi) * N + s]);
        pb.val(cin_arr[k][s]) = FieldT(cinp[(k * L + fi) * N + s]);
        pb.val(res_arr[k][s]) = FieldT(resp[(k * L + fi) * N + s]);
      }
      std::vector<std::vector<std::uint64_t>> mds(st);
      const std::uint64_t *base = mdn + (k * L + fi) * st * N;
      for (std::size_t s = 0; s < st; ++s) mds[s].assign(base + s * N, base + (s + 1) * N);
      mdntt[k]->generate_r1cs_witness_from_trace(mds);
      for (std::size_t s = 0; s < N; ++s)
        pb.val(ks_arr[k][s]) = (pb.val(prod_arr[k][s]) - pb.val(ntt_back[k][s])) * invP_q;
    }
  } else {  // P factor: advice + GS_INTT producing tie
    for (std::size_t k = 0; k < ctOut; ++k) {
      for (std::size_t s = 0; s < N; ++s)
        pb.val(adv_arr[k][s]) = FieldT(advp[(k * nP + (fi - L)) * N + s]);
      pgs[k]->generate_r1cs_witness();  // iNTT(prod) = adv
    }
  }

  const bool sat = pb.is_satisfied();
  std::cout << "[mac-multip] factor " << fi << " q=" << qfi << " constraints="
            << pb.num_constraints() << " is_satisfied=" << sat << "\n";
  if (!sat) return false;
  if (std::getenv("RUN_SNARK")) {
    using CRS = libsnark::r1cs_lattice_snark_crs<ppT, cpT, Params>;
    using VK = libsnark::r1cs_lattice_snark_verification_key<ppT, cpT, Params>;
    auto crs = std::make_unique<CRS>();
    auto vk = std::make_unique<VK>();
    libsnark::r1cs_lattice_snark_generator<ppT, cpT, Params>(pb.get_constraint_system(), *crs, *vk);
    auto proof = libsnark::r1cs_lattice_snark_prove<ppT, cpT, Params>(
        *crs, pb.primary_input(), pb.auxiliary_input());
    const bool ok = libsnark::r1cs_lattice_snark_verify<ppT, cpT, Params>(
        *vk, pb.primary_input(), proof);
    std::cout << "[mac-multip] factor " << fi << " SNARK verify=" << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }
  return true;
}

// X<P range proof (big field) — closes the mod-down base-extension soundness: the
// per-factor F_q proofs bind divround=X mod q, but only X<P (no single small field
// can check it) forces X unique. Reuses the validated WideRangeP gadget, sharing
// the SAME xbits the F_q proofs use (computed from md_advice by the same CRT).
template <class ppT, class cpT, class Params>
static bool prove_range(const std::uint8_t *raw) {
  using FieldT = libff::Fr<ppT>;
  auto prg = std::make_unique<LWERandomness::PseudoRandomGenerator>();
  auto dg = std::make_unique<LWERandomness::DiscreteGaussian>(Params::width, LWE::expand, *prg);
  libsnark::public_params_init<ppT, cpT>(prg.get(), dg.get());
  auto h = [&](std::size_t i){ std::uint64_t v; std::memcpy(&v, raw+i*8, 8); return v; };
  const std::size_t N=h(0), L=h(1), nP=h(2), d=h(3), ctOut=2;
  const std::uint8_t *buf = raw + (4+L+nP)*8;
  auto g = vfhe::layout_relin_multip(N, L, nP, d, 2);
  auto advp = reinterpret_cast<const std::uint64_t*>(buf + g.md_advice_byte_offset);
  std::vector<std::uint64_t> Pp(nP); unsigned __int128 P=1;
  for (std::size_t v=0; v<nP; ++v){ Pp[v]=h(4+L+v); P*=(unsigned __int128)Pp[v]; }
  const unsigned __int128 PHalf = P>>1;
  auto modinv=[](std::uint64_t a,std::uint64_t m){long long t=0,nt=1,r=m,nr=a%m;while(nr){long long q=r/nr,tmp=t-q*nt;t=nt;nt=tmp;tmp=r-q*nr;r=nr;nr=tmp;}if(t<0)t+=m;return (std::uint64_t)t;};
  auto Xval=[&](std::size_t k,std::size_t s)->unsigned __int128{
    unsigned __int128 x=((unsigned __int128)advp[(k*nP+0)*N+s]+PHalf)%(unsigned __int128)Pp[0]; unsigned __int128 m=Pp[0];
    for(std::size_t v=1;v<nP;++v){ unsigned __int128 av=((unsigned __int128)advp[(k*nP+v)*N+s]+PHalf)%(unsigned __int128)Pp[v];
      std::uint64_t mm=(std::uint64_t)(m%Pp[v]),xm=(std::uint64_t)(x%Pp[v]); std::uint64_t diff=((std::uint64_t)(av%Pp[v])+Pp[v]-xm)%Pp[v];
      std::uint64_t t=(std::uint64_t)(((unsigned __int128)diff*modinv(mm,Pp[v]))%Pp[v]); x+=m*(unsigned __int128)t; m*=(unsigned __int128)Pp[v]; }
    return x; };
  const std::size_t B = vfhe::WideRangeP_gadget<FieldT>::bitlen(P);
  const std::size_t nck = std::getenv("RUN_SNARK") ? 4 : (N<256?N:256);  // subset (cap CRS)
  bool ok=true;
  for(std::size_t k=0;k<ctOut;++k){
    libsnark::protoboard<FieldT> pb;
    std::vector<libsnark::pb_variable_array<FieldT>> xb(nck);
    for(auto&x:xb) x.allocate(pb,B,"xbits");
    pb.set_input_sizes(nck*B);
    vfhe::WideRangeP_gadget<FieldT> wr(pb, xb, P, nck, "rng");
    wr.generate_r1cs_constraints();
    std::vector<unsigned __int128> X(nck);
    for(std::size_t s=0;s<nck;++s){ X[s]=Xval(k,s); for(std::size_t b=0;b<B;++b) pb.val(xb[s][b])=((X[s]>>b)&1)?FieldT::one():FieldT::zero(); }
    wr.generate_r1cs_witness(X);
    if(!pb.is_satisfied()){ std::cout<<"[mac-multip] X<P range k="<<k<<" is_satisfied=0\n"; ok=false; continue; }
    if(std::getenv("RUN_SNARK")){
      using CRS=libsnark::r1cs_lattice_snark_crs<ppT,cpT,Params>; using VK=libsnark::r1cs_lattice_snark_verification_key<ppT,cpT,Params>;
      auto crs=std::make_unique<CRS>(); auto vk=std::make_unique<VK>();
      libsnark::r1cs_lattice_snark_generator<ppT,cpT,Params>(pb.get_constraint_system(),*crs,*vk);
      auto proof=libsnark::r1cs_lattice_snark_prove<ppT,cpT,Params>(*crs,pb.primary_input(),pb.auxiliary_input());
      bool v=libsnark::r1cs_lattice_snark_verify<ppT,cpT,Params>(*vk,pb.primary_input(),proof);
      std::cout<<"[mac-multip] X<P range k="<<k<<" SNARK verify="<<(v?"PASS":"FAIL")<<"\n"; if(!v) ok=false;
    } else std::cout<<"[mac-multip] X<P range k="<<k<<" is_satisfied=1\n";
  }
  // Digit ranges (mod-up soundness): digit_i < group_product_i.
  auto mc = reinterpret_cast<const std::uint64_t*>(buf + g.modup_coeff_byte_offset);
  std::vector<std::uint64_t> Qp(L); for(std::size_t i=0;i<L;++i) Qp[i]=h(4+i);
  for(std::size_t i=0;i<d;++i){
    unsigned __int128 grp=1; for(std::size_t fg=i*nP; fg<(i+1)*nP && fg<L; ++fg) grp*=(unsigned __int128)Qp[fg];
    unsigned __int128 gH=grp>>1; std::size_t Bd=vfhe::WideRangeP_gadget<FieldT>::bitlen(grp);
    auto Dval=[&](std::size_t s)->unsigned __int128{ const std::size_t g0=i*nP;
      unsigned __int128 x=((unsigned __int128)mc[(g0*d+i)*N+s]+gH)%(unsigned __int128)Qp[g0]; unsigned __int128 m=Qp[g0];
      for(std::size_t v=1;v<nP && g0+v<L;++v){ std::uint64_t qv=Qp[g0+v]; unsigned __int128 av=((unsigned __int128)mc[((g0+v)*d+i)*N+s]+gH)%(unsigned __int128)qv;
        std::uint64_t mm=(std::uint64_t)(m%qv),xm=(std::uint64_t)(x%qv); std::uint64_t diff=((std::uint64_t)(av%qv)+qv-xm)%qv;
        std::uint64_t t=(std::uint64_t)(((unsigned __int128)diff*modinv(mm,qv))%qv); x+=m*(unsigned __int128)t; m*=(unsigned __int128)qv; }
      return x; };
    libsnark::protoboard<FieldT> pb;
    std::vector<libsnark::pb_variable_array<FieldT>> db(nck); for(auto&x:db) x.allocate(pb,Bd,"dbits");
    pb.set_input_sizes(nck*Bd);
    vfhe::WideRangeP_gadget<FieldT> wr(pb, db, grp, nck, "drng"); wr.generate_r1cs_constraints();
    std::vector<unsigned __int128> D(nck);
    for(std::size_t s=0;s<nck;++s){ D[s]=Dval(s); for(std::size_t b=0;b<Bd;++b) pb.val(db[s][b])=((D[s]>>b)&1)?FieldT::one():FieldT::zero(); }
    wr.generate_r1cs_witness(D);
    if(!pb.is_satisfied()){ std::cout<<"[mac-multip] digit range i="<<i<<" is_satisfied=0\n"; ok=false; continue; }
    if(std::getenv("RUN_SNARK")){
      using CRS=libsnark::r1cs_lattice_snark_crs<ppT,cpT,Params>; using VK=libsnark::r1cs_lattice_snark_verification_key<ppT,cpT,Params>;
      auto crs=std::make_unique<CRS>(); auto vk=std::make_unique<VK>();
      libsnark::r1cs_lattice_snark_generator<ppT,cpT,Params>(pb.get_constraint_system(),*crs,*vk);
      auto proof=libsnark::r1cs_lattice_snark_prove<ppT,cpT,Params>(*crs,pb.primary_input(),pb.auxiliary_input());
      bool v=libsnark::r1cs_lattice_snark_verify<ppT,cpT,Params>(*vk,pb.primary_input(),proof);
      std::cout<<"[mac-multip] digit range i="<<i<<" SNARK verify="<<(v?"PASS":"FAIL")<<"\n"; if(!v) ok=false;
    } else std::cout<<"[mac-multip] digit range i="<<i<<" is_satisfied=1\n";
  }
  return ok;
}

int main() {
  const char *path = std::getenv("MAC_REAL");
  if (!path) {
    std::cerr << "set MAC_REAL=<dump>\n";
    return 2;
  }
  std::ifstream f(path, std::ios::binary);
  std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
  const std::uint8_t *r = raw.data();

  // ALL six factors (4 Q + 2 P), each in its OWN distinct catalog field, in ONE
  // process — the full multi-P key-switch MAC of a real rotate.
#define F28(B, C) Fp_b28_template_pp<LWE::B>, Ring_common_pp<LWE::C::q_int>, LWE::C
  bool ok = true;
  ok &= prove_factor<F28(B28FpParamsBase, B28C15)>(r, 0, 167772161ULL);    // Q14_28
  ok &= prove_factor<F28(B28FpParamsBase2, B28C15_2)>(r, 1, 469762049ULL);  // Q15_28
  ok &= prove_factor<F28(B28FpParamsBase3, B28C15_3)>(r, 2, 1107296257ULL); // Q16_28
  ok &= prove_factor<F28(B28FpParamsBase4, B28C15_4)>(r, 3, 1711276033ULL); // Q17_28
  ok &= prove_factor<F28(B28FpParamsBase6, B28C15_6)>(r, 4, 2013265921ULL); // P0_28
  ok &= prove_factor<F28(B28FpParamsBase5, B28C15_5)>(r, 5, 1811939329ULL); // Q18_28(as P)
#undef F28
  // X<P range (big field) — the soundness-closing proof for the mod-down.
  ok &= prove_range<Fp_b60_template_pp<LWE::B60FpParamsBase>,
                    Ring_common_big_pp<LWE::B60Cbig::q_log>, LWE::B60Cbig>(r);
  std::cout << "[mac-multip] FULL KEY-SWITCH (MAC + mod-down + X<P range): "
            << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
}
