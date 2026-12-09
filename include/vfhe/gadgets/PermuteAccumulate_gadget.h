#ifndef VFHE_GADGETS_PERMUTE_ACCUMULATE_GADGET_H
#define VFHE_GADGETS_PERMUTE_ACCUMULATE_GADGET_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

template <typename FieldT>
class PermuteAccumulate_gadget : public libsnark::gadget<FieldT> {
 public:
  const std::vector<libsnark::pb_variable_array<FieldT>> &in;
  const libsnark::pb_variable_array<FieldT> &out;
  const std::vector<std::vector<std::size_t>> &idx;
  const std::size_t N;
  const std::size_t ct_size;

  PermuteAccumulate_gadget(libsnark::protoboard<FieldT> &pb,
                           const std::vector<libsnark::pb_variable_array<FieldT>> &in,
                           const libsnark::pb_variable_array<FieldT> &out,
                           const std::vector<std::vector<std::size_t>> &idx,
                           std::size_t N, std::size_t ct_size,
                           const std::string &annotation_prefix = "")
      : libsnark::gadget<FieldT>(pb, annotation_prefix),
        in(in),
        out(out),
        idx(idx),
        N(N),
        ct_size(ct_size) {}

  void generate_r1cs_constraints() {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    const std::size_t G = in.size();
    for (std::size_t c = 0; c < ct_size; ++c) {
      for (std::size_t m = 0; m < N; ++m) {
        libsnark::linear_combination<FieldT> lc;
        for (std::size_t g = 0; g < G; ++g)
          lc.add_term(in[g][c * N + idx[g][m]], FieldT::one());
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(lc, ONE_VAR, out[c * N + m]), "");
      }
    }
  }
};

}

#endif
