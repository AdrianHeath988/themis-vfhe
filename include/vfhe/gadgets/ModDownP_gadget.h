#ifndef VFHE_GADGETS_MODDOWN_P_GADGET_H
#define VFHE_GADGETS_MODDOWN_P_GADGET_H

#include <cstddef>
#include <string>
#include <vector>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

template <typename FieldT>
class ModDownP_gadget : public libsnark::gadget<FieldT> {
 public:
  const std::vector<libsnark::pb_variable_array<FieldT>> &xbits;
  const libsnark::pb_variable_array<FieldT> &residue;
  const std::vector<FieldT> &pow2;
  const FieldT offset;
  const std::size_t N, B;
  const bool isQ;
  const libsnark::pb_variable_array<FieldT> *prod;
  const libsnark::pb_variable_array<FieldT> *ntt_back;
  const libsnark::pb_variable_array<FieldT> *ks;
  const FieldT invP;

  ModDownP_gadget(libsnark::protoboard<FieldT> &pb,
                  const std::vector<libsnark::pb_variable_array<FieldT>> &xbits,
                  const libsnark::pb_variable_array<FieldT> &residue,
                  const std::vector<FieldT> &pow2, const FieldT &offset,
                  std::size_t N, std::size_t B, bool isQ,
                  const libsnark::pb_variable_array<FieldT> *prod,
                  const libsnark::pb_variable_array<FieldT> *ntt_back,
                  const libsnark::pb_variable_array<FieldT> *ks, const FieldT &invP,
                  const std::string &annotation_prefix = "")
      : libsnark::gadget<FieldT>(pb, annotation_prefix),
        xbits(xbits),
        residue(residue),
        pow2(pow2),
        offset(offset),
        N(N),
        B(B),
        isQ(isQ),
        prod(prod),
        ntt_back(ntt_back),
        ks(ks),
        invP(invP) {}

  void generate_r1cs_constraints() {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    for (std::size_t m = 0; m < N; ++m) {
      libsnark::linear_combination<FieldT> rec;
      for (std::size_t b = 0; b < B; ++b) {
        libsnark::linear_combination<FieldT> bl;
        bl.add_term(xbits[m][b], FieldT::one());
        bl.add_term(ONE_VAR, -FieldT::one());
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(xbits[m][b], bl, {}), "");
        rec.add_term(xbits[m][b], pow2[b]);
      }
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(rec - offset * ONE_VAR - residue[m],
                                            ONE_VAR, {}),
          "");
      if (isQ) {
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(invP, (*prod)[m] - (*ntt_back)[m],
                                              (*ks)[m]),
            "");
      }
    }
  }
};

}

#endif
