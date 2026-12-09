#ifndef VFHE_GADGETS_LINEAR_TRANSFORM_GADGET_H
#define VFHE_GADGETS_LINEAR_TRANSFORM_GADGET_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

template <typename FieldT>
class LinearTransform_gadget : public libsnark::gadget<FieldT> {
 public:
  const std::vector<libsnark::pb_variable_array<FieldT>> &in;
  const libsnark::pb_variable_array<FieldT> &out;
  const std::vector<libsnark::pb_variable_array<FieldT>> &w;
  const std::vector<libsnark::pb_variable_array<FieldT>> &prod;
  const std::size_t N;
  const std::size_t ct_size;

  LinearTransform_gadget(libsnark::protoboard<FieldT> &pb,
                         const std::vector<libsnark::pb_variable_array<FieldT>> &in,
                         const libsnark::pb_variable_array<FieldT> &out,
                         const std::vector<libsnark::pb_variable_array<FieldT>> &w,
                         const std::vector<libsnark::pb_variable_array<FieldT>> &prod,
                         std::size_t N, std::size_t ct_size,
                         const std::string &annotation_prefix = "")
      : libsnark::gadget<FieldT>(pb, annotation_prefix),
        in(in),
        out(out),
        w(w),
        prod(prod),
        N(N),
        ct_size(ct_size) {}

  void generate_r1cs_constraints() {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    const std::size_t K = in.size();
    for (std::size_t k = 0; k < K; ++k)
      for (std::size_t c = 0; c < ct_size; ++c)
        for (std::size_t m = 0; m < N; ++m)
          this->pb.add_r1cs_constraint(
              libsnark::r1cs_constraint<FieldT>(in[k][c * N + m], w[k][m],
                                                prod[k][c * N + m]),
              "");
    for (std::size_t c = 0; c < ct_size; ++c) {
      for (std::size_t m = 0; m < N; ++m) {
        libsnark::linear_combination<FieldT> lc;
        for (std::size_t k = 0; k < K; ++k) lc.add_term(prod[k][c * N + m], FieldT::one());
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(lc, ONE_VAR, out[c * N + m]), "");
      }
    }
  }

  void generate_r1cs_witness() {
    const std::size_t K = in.size();
    for (std::size_t k = 0; k < K; ++k)
      for (std::size_t c = 0; c < ct_size; ++c)
        for (std::size_t m = 0; m < N; ++m)
          this->pb.val(prod[k][c * N + m]) =
              this->pb.val(in[k][c * N + m]) * this->pb.val(w[k][m]);
  }
};

}

#endif
