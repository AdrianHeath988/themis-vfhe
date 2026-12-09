#ifndef VFHE_GADGETS_PREFIX_COMPARE_H
#define VFHE_GADGETS_PREFIX_COMPARE_H

#include <cstddef>
#include <cstdint>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

namespace vfhe {

// [value >= C] where `value` is given by its BITS and C is a compile-time constant.
//
// WHY BITWISE, AND NOT ARITHMETICALLY. Every board that needs a bound lives in a
// field NARROWER than the integer it is bounding -- a 28- or 60-bit chain prime
// against a shared integer that spans a whole digit group or the special-prime
// product. Recomposing the bits into a field element and comparing arithmetically
// therefore compares RESIDUES: many values share one, so the prover picks whichever
// satisfies the bound and the constraint says nothing. Concretely, `X + Y == M-1`
// over F_p with X, Y wider than p is solvable for ANY X -- pick Y = M-1-X mod p.
//
// A prefix comparator touches only Boolean variables and constant bits, so it is
// correct in any field however narrow. That is the whole reason it exists.
//
// The distinction worth keeping: modular recomposition is fine when you are DEFINING
// a residue (RnsDigitBinding's `recomp - wrap*mod == value`, ModDownP's
// `rec - offset == residue`) -- those are meant to hold mod the field. It is vacuous
// when you are asserting an INEQUALITY. Every bound must come through here.
//
// The chain, MSB -> LSB, with e_k = [bits at and above k equal C's] and g
// accumulating [strictly greater]:
//     C_k = 1:  e_k = e_{k+1}*b_k
//     C_k = 0:  e_k = e_{k+1}*(1-b_k),   g += e_{k+1} - e_k
//     result  = g + e_0
// One multiplication and one auxiliary per bit, plus the caller's own use of the
// returned combination.
//
// `eq` must be a length-`n_bits` array the caller allocated AFTER set_input_sizes,
// so the scratch stays out of the public statement. `cbit(k)` yields bit k of C,
// which lets the same comparator serve a uint64 threshold and a several-hundred-bit
// modulus without either caller widening to the other's type.
template <typename FieldT, typename BitFn>
libsnark::linear_combination<FieldT> prefix_ge_constraints(
    libsnark::protoboard<FieldT> &pb,
    const libsnark::pb_variable_array<FieldT> &bits, BitFn cbit,
    const libsnark::pb_variable_array<FieldT> &eq, std::size_t n_bits) {
  libsnark::pb_variable<FieldT> ONE_VAR;
  ONE_VAR.index = 0;
  libsnark::linear_combination<FieldT> gt;
  for (std::size_t k = n_bits; k-- > 0;) {
    libsnark::linear_combination<FieldT> prev;
    if (k + 1 == n_bits) prev.add_term(ONE_VAR, FieldT::one());
    else prev.add_term(eq[k + 1], FieldT::one());
    if (cbit(k)) {
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(prev, bits[k], eq[k]), "");
    } else {
      libsnark::linear_combination<FieldT> nb;
      nb.add_term(ONE_VAR, FieldT::one());
      nb.add_term(bits[k], -FieldT::one());
      pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(prev, nb, eq[k]), "");
      gt = gt + prev;
      gt.add_term(eq[k], -FieldT::one());
    }
  }
  libsnark::linear_combination<FieldT> ge = gt;
  ge.add_term(eq[0], FieldT::one());
  return ge;
}

// The witness half: e_k = [bits at and above k equal C's], MSB -> LSB.
// `vbit(k)` yields bit k of the value, `cbit(k)` bit k of the constant.
template <typename FieldT, typename ValFn, typename BitFn>
void prefix_ge_witness(libsnark::protoboard<FieldT> &pb,
                       const libsnark::pb_variable_array<FieldT> &eq,
                       ValFn vbit, BitFn cbit, std::size_t n_bits) {
  bool same = true;
  for (std::size_t k = n_bits; k-- > 0;) {
    same = same && (vbit(k) == cbit(k));
    pb.val(eq[k]) = same ? FieldT::one() : FieldT::zero();
  }
}

}  // namespace vfhe

#endif
