#ifndef VFHE_GADGETS_GS_INTT_GADGET_H
#define VFHE_GADGETS_GS_INTT_GADGET_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <libff/common/utils.hpp>
#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

template <typename FieldT>
class GS_INTT_gadget : public libsnark::gadget<FieldT> {
 public:
  std::vector<libsnark::linear_combination<FieldT>> A, B, C;
  std::size_t n_ = 0;  // ring size: constraints per stage (2 per butterfly, n/2 butterflies)

  static FieldT safe_power(FieldT base, std::size_t exp) {
    FieldT res = FieldT::one();
    FieldT cur = base;
    while (exp > 0) {
      if (exp & 1) res = res * cur;
      cur = cur * cur;
      exp >>= 1;
    }
    return res;
  }

  GS_INTT_gadget(libsnark::protoboard<FieldT> &pb,
                 const libsnark::pb_variable_array<FieldT> &input,
                 const libsnark::pb_variable_array<FieldT> &output,
                 FieldT extracted_psi_inv,
                 const std::string &annotation_prefix = "")
      : libsnark::gadget<FieldT>(pb, annotation_prefix) {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    const std::size_t n = input.size();
    n_ = n;
    const FieldT psi_inv = extracted_psi_inv;

    libsnark::pb_variable_array<FieldT> prev = input;
    std::size_t t = 1;
    for (std::size_t m = n >> 1; m >= 1; m >>= 1) {
      libsnark::pb_variable_array<FieldT> next;
      if (m != 1) {
        next.allocate(this->pb, n, "intt_stage");
      } else {
        next = output;
      }
      const std::size_t logm = (m <= 1) ? 0 : static_cast<std::size_t>(libff::log2(m));
      for (std::size_t i = 0; i < m; ++i) {
        std::size_t brv_i = (m == 1) ? 0 : libff::bitreverse(i, logm);
        std::size_t power = (2 * brv_i + 1) * (n / (2 * m));
        FieldT W = safe_power(psi_inv, power);
        const FieldT n_factor = (m == 1) ? FieldT(static_cast<unsigned long>(n))
                                         : FieldT::one();
        for (std::size_t j = 0; j < t; ++j) {
          std::size_t idx_X = 2 * i * t + j;
          std::size_t idx_Y = idx_X + t;
          {
            A.emplace_back(ONE_VAR);
            libsnark::linear_combination<FieldT> lcB;
            lcB.add_term(prev[idx_X], FieldT::one());
            lcB.add_term(prev[idx_Y], FieldT::one());
            B.emplace_back(lcB);
            libsnark::linear_combination<FieldT> lcC;
            lcC.add_term(next[idx_X], n_factor);
            C.emplace_back(lcC);
          }
          {
            libsnark::linear_combination<FieldT> lcA;
            lcA.add_term(prev[idx_X], FieldT::one());
            lcA.add_term(prev[idx_Y], -FieldT::one());
            A.emplace_back(lcA);
            libsnark::linear_combination<FieldT> lcB;
            lcB.add_term(ONE_VAR, W);
            B.emplace_back(lcB);
            libsnark::linear_combination<FieldT> lcC;
            lcC.add_term(next[idx_Y], n_factor);
            C.emplace_back(lcC);
          }
        }
      }
      prev = next;
      t <<= 1;
    }
  }

  void generate_r1cs_constraints() {
    for (std::size_t i = 0; i < A.size(); ++i)
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(A[i], B[i], C[i]), "");
  }

  FieldT manual_evaluate(const libsnark::linear_combination<FieldT> &lc) const {
    FieldT total = FieldT::zero();
    for (const auto &term : lc.terms)
      total += term.coeff *
               this->pb.val(libsnark::pb_variable<FieldT>(term.index));
    return total;
  }

  void generate_r1cs_witness() {
    // Constraints within one NTT stage read only variables written by earlier
    // stages, so the stage's constraints are independent of each other; walk
    // stage by stage and parallelise inside. Stage s occupies constraints
    // [s*n, (s+1)*n) with n = 2 * (butterflies per stage).
    const std::size_t total = A.size();
    const std::size_t per_stage = n_ ? n_ : total;
    for (std::size_t s0 = 0; s0 < total; s0 += per_stage) {
      const std::size_t s1 = std::min(total, s0 + per_stage);
      #pragma omp parallel for schedule(static)
      for (std::size_t i = s0; i < s1; ++i) {
        FieldT valC = manual_evaluate(A[i]) * manual_evaluate(B[i]);
        const auto &term = C[i].terms.front();
        this->pb.val(libsnark::pb_variable<FieldT>(term.index)) =
            valC * term.coeff.inverse();
      }
    }
  }

  void generate_r1cs_witness_from_trace(
      const std::vector<std::vector<std::uint64_t>> &gpu_trace) {
    const std::size_t n = gpu_trace[0].size();
    std::size_t t = 1;
    std::size_t stage_idx = 0;
    // As in CT_NTT: constraint_idx = stage*n + 2*(i*t + j), so the butterflies
    // of a stage are independent and the loop is parallel over them.
    for (std::size_t m = n >> 1; m >= 1; m >>= 1) {
      const std::vector<std::uint64_t> &stage = gpu_trace[stage_idx];
      const std::size_t base = stage_idx * n;
      const std::size_t bf = m * t;
      #pragma omp parallel for schedule(static)
      for (std::size_t b = 0; b < bf; ++b) {
        const std::size_t i = b / t, j = b % t;
        const std::size_t idx_X = 2 * i * t + j;
        const std::size_t idx_Y = idx_X + t;
        const std::size_t constraint_idx = base + 2 * b;
        const auto &term_X = C[constraint_idx].terms.front();
        this->pb.val(libsnark::pb_variable<FieldT>(term_X.index)) =
            FieldT(stage[idx_X]);
        const auto &term_Y = C[constraint_idx + 1].terms.front();
        this->pb.val(libsnark::pb_variable<FieldT>(term_Y.index)) =
            FieldT(stage[idx_Y]);
      }
      ++stage_idx;
      t <<= 1;
    }
  }
};

}

#endif
