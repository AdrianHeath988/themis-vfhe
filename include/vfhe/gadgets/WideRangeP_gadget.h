// WideRangeP_gadget -- proves n values lie in [0, P) for a 128-bit modulus P.
#ifndef VFHE_GADGETS_WIDE_RANGE_P_GADGET_H
#define VFHE_GADGETS_WIDE_RANGE_P_GADGET_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

template <typename FieldT>
class WideRangeP_gadget : public libsnark::gadget<FieldT> {
 public:
  std::size_t n, B;
  unsigned __int128 P;
  std::vector<libsnark::pb_variable_array<FieldT>> xbits;
  std::vector<libsnark::pb_variable_array<FieldT>> ybits;
  std::vector<FieldT> pow2;
  FieldT Pm1;

  static std::size_t bitlen(unsigned __int128 x) {
    std::size_t b = 0;
    while (x) { ++b; x >>= 1; }
    return b;
  }

  WideRangeP_gadget(libsnark::protoboard<FieldT> &pb,
                    const std::vector<libsnark::pb_variable_array<FieldT>> &xbits_,
                    unsigned __int128 P_, std::size_t n_,
                    const std::string &ap = "")
      : libsnark::gadget<FieldT>(pb, ap), n(n_), P(P_), xbits(xbits_) {
    B = bitlen(P);
    FieldT two = FieldT::one() + FieldT::one();
    pow2.resize(B + 1);
    pow2[0] = FieldT::one();
    for (std::size_t k = 1; k <= B; ++k) pow2[k] = pow2[k - 1] * two;
    Pm1 = FieldT::zero();
    {
      unsigned __int128 pp = P - 1;
      std::size_t k = 0;
      while (pp) {
        if (pp & 1) Pm1 += pow2[k];
        pp >>= 1;
        ++k;
      }
    }
    ybits.resize(n);
    for (std::size_t j = 0; j < n; ++j) ybits[j].allocate(pb, B, "ybits");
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
    for (std::size_t j = 0; j < n; ++j) {
      libsnark::linear_combination<FieldT> X, Y;
      for (std::size_t k = 0; k < B; ++k) {
        boolean(xbits[j][k]);
        boolean(ybits[j][k]);
        X.add_term(xbits[j][k], pow2[k]);
        Y.add_term(ybits[j][k], pow2[k]);
      }
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(X + Y - Pm1 * ONE_VAR, ONE_VAR,
                                            libsnark::linear_combination<FieldT>()),
          "");
    }
  }

  void generate_r1cs_witness(const std::vector<unsigned __int128> &X) {
    for (std::size_t j = 0; j < n; ++j) {
      unsigned __int128 x = X[j], y = P - 1 - X[j];
      for (std::size_t k = 0; k < B; ++k) {
        this->pb.val(xbits[j][k]) = ((x >> k) & 1) ? FieldT::one() : FieldT::zero();
        this->pb.val(ybits[j][k]) = ((y >> k) & 1) ? FieldT::one() : FieldT::zero();
      }
    }
  }
};

}

#endif
