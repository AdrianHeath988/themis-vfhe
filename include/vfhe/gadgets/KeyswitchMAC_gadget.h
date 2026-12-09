#ifndef VFHE_GADGETS_KEYSWITCH_MAC_GADGET_H
#define VFHE_GADGETS_KEYSWITCH_MAC_GADGET_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

template <typename FieldT>
class KeyswitchMAC_gadget : public libsnark::gadget<FieldT> {
 public:
  std::size_t d;
  std::size_t N;
  std::vector<libsnark::pb_variable_array<FieldT>> operands;
  std::vector<libsnark::pb_variable_array<FieldT>> evk;
  libsnark::pb_variable_array<FieldT> mac_out;
  std::vector<libsnark::pb_variable_array<FieldT>> interm;

  KeyswitchMAC_gadget(libsnark::protoboard<FieldT> &pb,
                      const std::vector<libsnark::pb_variable_array<FieldT>> &operands,
                      const std::vector<libsnark::pb_variable_array<FieldT>> &evk,
                      const libsnark::pb_variable_array<FieldT> &mac_out,
                      std::size_t d, std::size_t N,
                      const std::string &annotation_prefix = "")
      : libsnark::gadget<FieldT>(pb, annotation_prefix),
        d(d), N(N), operands(operands), evk(evk), mac_out(mac_out) {
    interm.resize(d);
    for (std::size_t j = 0; j < d; ++j) {
      interm[j].allocate(pb, N, "ks_mac_interm");
    }
  }

  void generate_r1cs_constraints() {
    for (std::size_t j = 0; j < d; ++j) {
      for (std::size_t i = 0; i < N; ++i) {
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(operands[j][i], evk[j][i], interm[j][i]),
            "");
      }
    }
    for (std::size_t i = 0; i < N; ++i) {
      libsnark::linear_combination<FieldT> sum;
      for (std::size_t j = 0; j < d; ++j) sum = sum + interm[j][i];
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(sum, 1, mac_out[i]), "");
    }
  }

  void generate_r1cs_witness(const std::vector<std::vector<std::uint64_t>> &host_evk) {
    for (std::size_t j = 0; j < d; ++j) {
      #pragma omp parallel for schedule(static)
      for (std::size_t i = 0; i < N; ++i) {
        FieldT ev = FieldT(host_evk[j][i]);
        this->pb.val(evk[j][i]) = ev;
        this->pb.val(interm[j][i]) = this->pb.val(operands[j][i]) * ev;
      }
    }
  }
};

}

#endif
