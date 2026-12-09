#ifndef VFHE_GADGETS_CT_NTT_GADGET_H
#define VFHE_GADGETS_CT_NTT_GADGET_H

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
class CT_NTT_gadget : public libsnark::gadget<FieldT> {
 public:
  std::vector<libsnark::linear_combination<FieldT>> A, B, C;
  std::size_t n_ = 0;  // ring size: constraints per stage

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

  CT_NTT_gadget(libsnark::protoboard<FieldT> &pb,
                const libsnark::pb_variable_array<FieldT> &input,
                const libsnark::pb_variable_array<FieldT> &output,
                FieldT extracted_psi,
                const std::string &annotation_prefix = "")
      : libsnark::gadget<FieldT>(pb, annotation_prefix) {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    const std::size_t n = input.size();
    n_ = n;
    const std::size_t logn = static_cast<std::size_t>(libff::log2(n));
    const FieldT psi = extracted_psi;

    libsnark::pb_variable_array<FieldT> prev = input;
    std::size_t t = n >> 1;
    for (std::size_t m = 1; m < n; m <<= 1) {
      libsnark::pb_variable_array<FieldT> next;
      if (m != (n >> 1)) {
        next.allocate(this->pb, n, "ntt_stage");
      } else {
        next = output;
      }
      for (std::size_t i = 0; i < m; ++i) {
        std::size_t brv_idx = libff::bitreverse(m + i, logn);
        FieldT W = safe_power(psi, brv_idx);
        for (std::size_t j = 0; j < t; ++j) {
          std::size_t idx_X = 2 * i * t + j;
          std::size_t idx_Y = idx_X + t;
          {
            A.emplace_back(ONE_VAR);
            libsnark::linear_combination<FieldT> lcB;
            lcB.add_term(next[idx_X], FieldT::one());
            lcB.add_term(next[idx_Y], FieldT::one());
            B.emplace_back(lcB);
            libsnark::linear_combination<FieldT> lcC;
            lcC.add_term(prev[idx_X], FieldT(2));
            C.emplace_back(lcC);
          }
          {
            libsnark::linear_combination<FieldT> lcA;
            lcA.add_term(prev[idx_Y], FieldT(2));
            A.emplace_back(lcA);
            libsnark::linear_combination<FieldT> lcB;
            lcB.add_term(ONE_VAR, W);
            B.emplace_back(lcB);
            libsnark::linear_combination<FieldT> lcC;
            lcC.add_term(next[idx_X], FieldT::one());
            lcC.add_term(next[idx_Y], -FieldT::one());
            C.emplace_back(lcC);
          }
        }
      }
      prev = next;
      t >>= 1;
    }
  }

  void generate_r1cs_constraints() {
    for (std::size_t i = 0; i < A.size(); ++i) {
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(A[i], B[i], C[i]), "");
    }
  }

  // Computes the stage variables (and the output) from the INPUT alone, for a board
  // whose NTT has no captured trace (ModUp's producing board: its NTT(a) is the
  // lifted ciphertext's limb 0, which the engine never recomputes). Butterfly b of
  // a stage is the constraint pair (2b, 2b+1):
  //   1 * (X' + Y') = 2X        (2Y) * W = X' - Y'
  // so X' = X + W*Y and Y' = X - W*Y, with X, Y read off C[2b] / A[2b+1] and W off
  // B[2b+1]. A stage reads only the previous one, so it is parallel inside.
  void generate_r1cs_witness() {
    const std::size_t total = A.size();
    if (total == 0 || n_ == 0) return;
    // Every stage holds n/2 butterflies at 2 constraints each: n per stage.
    const std::size_t per_stage = n_;
    for (std::size_t s0 = 0; s0 < total; s0 += per_stage) {
      const std::size_t bf = per_stage / 2;
      #pragma omp parallel for schedule(static)
      for (std::size_t b = 0; b < bf; ++b) {
        const std::size_t c0 = s0 + 2 * b, c1 = c0 + 1;
        const FieldT X = this->pb.val(
            libsnark::pb_variable<FieldT>(C[c0].terms.front().index));
        const FieldT Y = this->pb.val(
            libsnark::pb_variable<FieldT>(A[c1].terms.front().index));
        const FieldT W = B[c1].terms.front().coeff;
        const FieldT WY = W * Y;
        this->pb.val(libsnark::pb_variable<FieldT>(B[c0].terms.front().index)) =
            X + WY;
        this->pb.val(libsnark::pb_variable<FieldT>(B[c0].terms.back().index)) =
            X - WY;
      }
    }
  }

  void generate_r1cs_witness_from_trace(
      const std::vector<std::vector<std::uint64_t>> &gpu_trace) {
    const std::size_t n = gpu_trace[0].size();
    std::size_t t = n >> 1;
    std::size_t stage_idx = 0;
    // Every stage holds m*t = n/2 butterflies at 2 constraints each, so the
    // running constraint_idx of the serial version is stage*n + 2*(i*t + j):
    // computable per butterfly, which makes the (i, j) loop data-parallel. The
    // stores go to disjoint variables; the trace is read-only.
    for (std::size_t m = 1; m < n; m <<= 1) {
      const std::vector<std::uint64_t> &stage = gpu_trace[stage_idx];
      const std::size_t base = stage_idx * n;
      const std::size_t bf = m * t;  // butterflies in this stage
      #pragma omp parallel for schedule(static)
      for (std::size_t b = 0; b < bf; ++b) {
        const std::size_t i = b / t, j = b % t;
        const std::size_t idx_X = 2 * i * t + j;
        const std::size_t idx_Y = idx_X + t;
        const std::size_t constraint_idx = base + 2 * b;
        const auto &term_X = B[constraint_idx].terms.front();
        this->pb.val(libsnark::pb_variable<FieldT>(term_X.index)) =
            FieldT(stage[idx_X]);
        const auto &term_Y = B[constraint_idx].terms.back();
        this->pb.val(libsnark::pb_variable<FieldT>(term_Y.index)) =
            FieldT(stage[idx_Y]);
      }
      ++stage_idx;
      t >>= 1;
    }
  }
};

}

#endif
