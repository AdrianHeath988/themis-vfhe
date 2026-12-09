#ifndef VFHE_GADGETS_WIDE_BASE_EXTEND_GADGET_H
#define VFHE_GADGETS_WIDE_BASE_EXTEND_GADGET_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

template <typename FieldT>
class WideBaseExtend_gadget : public libsnark::gadget<FieldT> {
 public:
  std::size_t n;
  std::vector<std::uint64_t> Pv, qi;
  unsigned __int128 P;
  std::size_t B;
  std::vector<std::size_t> bP, bQ;

  std::vector<libsnark::pb_variable_array<FieldT>> xmodP;
  std::vector<libsnark::pb_variable_array<FieldT>> xmodq;

  std::vector<libsnark::pb_variable_array<FieldT>> xbits, ybits;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> qPbits;
  std::vector<std::vector<libsnark::pb_variable_array<FieldT>>> qQbits;

  std::vector<FieldT> pow2;

  static std::size_t bitlen(unsigned __int128 x) {
    std::size_t b = 0;
    while (x) { ++b; x >>= 1; }
    return b;
  }

  WideBaseExtend_gadget(libsnark::protoboard<FieldT> &pb,
                        const std::vector<libsnark::pb_variable_array<FieldT>> &xmodP_,
                        const std::vector<libsnark::pb_variable_array<FieldT>> &xmodq_,
                        const std::vector<std::uint64_t> &Pv_,
                        const std::vector<std::uint64_t> &qi_, std::size_t n_,
                        const std::string &ap = "")
      : libsnark::gadget<FieldT>(pb, ap),
        n(n_),
        Pv(Pv_),
        qi(qi_),
        xmodP(xmodP_),
        xmodq(xmodq_) {
    P = 1;
    for (std::uint64_t p : Pv) P *= (unsigned __int128)p;
    B = bitlen(P);
    for (std::uint64_t p : Pv) bP.push_back(bitlen((P - 1) / (unsigned __int128)p) + 1);
    for (std::uint64_t q : qi) bQ.push_back(bitlen((P - 1) / (unsigned __int128)q) + 1);

    FieldT two = FieldT::one() + FieldT::one();
    pow2.resize(B + 1);
    pow2[0] = FieldT::one();
    for (std::size_t k = 1; k <= B; ++k) pow2[k] = pow2[k - 1] * two;

    xbits.resize(n);
    ybits.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
      xbits[j].allocate(pb, B, "xbits");
      ybits[j].allocate(pb, B, "ybits");
    }
    qPbits.resize(Pv.size());
    for (std::size_t v = 0; v < Pv.size(); ++v) {
      qPbits[v].resize(n);
      for (std::size_t j = 0; j < n; ++j) qPbits[v][j].allocate(pb, bP[v], "qPbits");
    }
    qQbits.resize(qi.size());
    for (std::size_t i = 0; i < qi.size(); ++i) {
      qQbits[i].resize(n);
      for (std::size_t j = 0; j < n; ++j) qQbits[i][j].allocate(pb, bQ[i], "qQbits");
    }
  }

  void generate_r1cs_constraints() {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    auto boolean = [&](const libsnark::pb_variable<FieldT> &b) {
      libsnark::linear_combination<FieldT> lc;
      lc.add_term(b, FieldT::one());
      lc.add_term(ONE_VAR, -FieldT::one());
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(b, lc, libsnark::linear_combination<FieldT>()),
          "");
    };
    auto recomp = [&](const libsnark::pb_variable_array<FieldT> &bits, std::size_t nb) {
      libsnark::linear_combination<FieldT> lc;
      for (std::size_t k = 0; k < nb; ++k) {
        boolean(bits[k]);
        lc.add_term(bits[k], pow2[k]);
      }
      return lc;
    };
    FieldT Pm1 = FieldT::zero();
    {
      unsigned __int128 pp = P - 1;
      std::size_t k = 0;
      while (pp) {
        if (pp & 1) Pm1 += pow2[k];
        pp >>= 1;
        ++k;
      }
    }
    for (std::size_t j = 0; j < n; ++j) {
      libsnark::linear_combination<FieldT> X = recomp(xbits[j], B);
      libsnark::linear_combination<FieldT> Y = recomp(ybits[j], B);
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(X + Y - Pm1 * ONE_VAR, ONE_VAR,
                                            libsnark::linear_combination<FieldT>()),
          "");
      for (std::size_t v = 0; v < Pv.size(); ++v) {
        libsnark::linear_combination<FieldT> qP = recomp(qPbits[v][j], bP[v]);
        libsnark::linear_combination<FieldT> lhs =
            X - qP * FieldT(static_cast<unsigned long>(Pv[v])) - xmodP[v][j];
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(lhs, ONE_VAR,
                                              libsnark::linear_combination<FieldT>()),
            "");
      }
      for (std::size_t i = 0; i < qi.size(); ++i) {
        libsnark::linear_combination<FieldT> qQ = recomp(qQbits[i][j], bQ[i]);
        libsnark::linear_combination<FieldT> lhs =
            X - qQ * FieldT(static_cast<unsigned long>(qi[i])) - xmodq[i][j];
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(lhs, ONE_VAR,
                                              libsnark::linear_combination<FieldT>()),
            "");
      }
    }
  }

  void generate_r1cs_witness(const std::vector<std::vector<std::uint64_t>> &advice) {
    auto setbits = [&](libsnark::pb_variable_array<FieldT> &bits, std::size_t nb,
                       unsigned __int128 v) {
      for (std::size_t k = 0; k < nb; ++k)
        this->pb.val(bits[k]) = ((v >> k) & 1) ? FieldT::one() : FieldT::zero();
    };
    for (std::size_t j = 0; j < n; ++j) {
      unsigned __int128 X = crt(advice, j);
      setbits(xbits[j], B, X);
      setbits(ybits[j], B, P - 1 - X);
      for (std::size_t v = 0; v < Pv.size(); ++v)
        setbits(qPbits[v][j], bP[v], X / (unsigned __int128)Pv[v]);
      for (std::size_t i = 0; i < qi.size(); ++i)
        setbits(qQbits[i][j], bQ[i], X / (unsigned __int128)qi[i]);
    }
  }

  unsigned __int128 crt(const std::vector<std::vector<std::uint64_t>> &a, std::size_t j) {
    unsigned __int128 x = a[0][j];
    unsigned __int128 m = Pv[0];
    for (std::size_t v = 1; v < Pv.size(); ++v) {
      std::uint64_t p = Pv[v];
      std::uint64_t mmodp = (std::uint64_t)(m % p);
      std::uint64_t xmodp = (std::uint64_t)(x % p);
      std::uint64_t diff = (a[v][j] % p + p - xmodp) % p;
      std::uint64_t t = mulmod64(diff, modinv64(mmodp, p), p);
      x += m * (unsigned __int128)t;
      m *= (unsigned __int128)p;
    }
    return x;
  }

  static std::uint64_t mulmod64(std::uint64_t a, std::uint64_t b, std::uint64_t m) {
    return (std::uint64_t)(((unsigned __int128)a * b) % m);
  }
  static std::uint64_t modinv64(std::uint64_t a, std::uint64_t m) {
    long long t = 0, nt = 1;
    long long r = (long long)m, nr = (long long)(a % m);
    while (nr) {
      long long q = r / nr;
      long long tmp = t - q * nt;
      t = nt;
      nt = tmp;
      tmp = r - q * nr;
      r = nr;
      nr = tmp;
    }
    if (t < 0) t += (long long)m;
    return (std::uint64_t)t;
  }
};

}

#endif
