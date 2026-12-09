#ifndef VFHE_GADGETS_RNS_DIGIT_BINDING_GADGET_H
#define VFHE_GADGETS_RNS_DIGIT_BINDING_GADGET_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <libsnark/gadgetlib1/gadget.hpp>
#include <libsnark/gadgetlib1/pb_variable.hpp>
#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

#include "vfhe/gadgets/PrefixCompare.h"

// Binds a length-`n` coefficient vector `value` to a SHARED bit-witness:
//   value[j] = (Σ_k bits[j][k]·2^k) − wrap[j]·wrap_modulus,   wrap[j] ∈ {0,1}.
//
// THE WRAP MUST BE CONSTRAINED WHEREVER THE BITS ARE SHARED ACROSS LIMBS
// (constrain_wrap + constrain_range). This header used to sanction a FREE wrap for
// rescale and key-switch mod-down, as "±1-prime rounding slack" costing at most
// d*wrap_modulus of error. That bound is false: each limb's proof is separate, so
// each can pick its OWN wrap t_i, and the value the limbs jointly describe is then
// off by CRT(t_i)*wrap_modulus -- a different integer in every limb, not a bounded
// perturbation of one. Same for the width: without bits < wrap_modulus, bits = c +
// wrap_modulus is a second decomposition of the same residue. So every sharing
// binding now forces
//     wrap[j] = [bits[j] >= wrap_threshold]   and   bits[j] < range_modulus,
// with `bits[j]` read as the INTEGER Σ bits[j][k]·2^k and the threshold the
// centering cutoff of the backend routine the binding mirrors (threshold_probe_test
// measures it): the shared bits then DETERMINE every limb's wrap, and all limbs
// agree on the one centered integer. ModUp's `wrap` is the same decision, and
// there it is what delivers |centered(a)| < q0/2, the bound the whole base
// extension rests on.
//
// A binding with no wrap term (the producing side: a rescale drop board, a
// key-switch P factor, ModUp's producing board -- value == Σ bits·2^k in the
// shared integer's own field) passes `range_modulus` explicitly; without it
// bits = value + q satisfies the recomposition there whenever it fits in u_bits.
//
// The comparison is done BITWISE, not arithmetically (PrefixCompare.h).
// IMPORTANT: construct BEFORE `set_input_sizes(...)` so the bit (and wrap)
// variables land in the public region — that is what lets the verifier compare
// the shared bits across the separate per-limb CRS instances.
namespace vfhe {

template <typename FieldT>
class RnsDigitBinding_gadget : public libsnark::gadget<FieldT> {
 public:
  const libsnark::pb_variable_array<FieldT> value;
  const std::size_t u_bits;
  const std::uint64_t wrap_modulus;
  const bool public_wrap;
  const std::uint64_t wrap_threshold;
  const std::string mirrors;
  const bool constrain_wrap;
  const bool constrain_range;
  // The bound `constrain_range` enforces (bits < range_modulus). It is the wrap
  // modulus whenever there is one; a binding with NO wrap term (the producing side
  // of a rescale drop or a key-switch mod-down, where value == Σ bits·2^k in the
  // dropped prime's own field) passes it explicitly. Without it such a board lets
  // bits = value + q through whenever that still fits in u_bits -- and since the
  // bits are SHARED, every consuming limb then recomposes a different integer.
  const std::uint64_t range_modulus;
  libsnark::pb_variable<FieldT> wrap_mod;
  std::vector<libsnark::pb_variable_array<FieldT>> bits;
  libsnark::pb_variable_array<FieldT> wrap;
  std::vector<libsnark::pb_variable_array<FieldT>> cmp_eq;
  std::vector<libsnark::pb_variable_array<FieldT>> range_eq;

  RnsDigitBinding_gadget(libsnark::protoboard<FieldT> &pb,
                         const libsnark::pb_variable_array<FieldT> &value,
                         std::size_t u_bits, std::uint64_t wrap_modulus = 0,
                         const std::string &annotation_prefix = "",
                         bool public_wrap = false,
                         std::uint64_t wrap_threshold = 0,
                         bool constrain_wrap = false,
                         bool constrain_range = false,
                         const std::string &mirrors = "",
                         std::uint64_t range_modulus = 0)
      : libsnark::gadget<FieldT>(pb, annotation_prefix),
        value(value),
        u_bits(u_bits),
        wrap_modulus(wrap_modulus),
        public_wrap(public_wrap),
        wrap_threshold(wrap_threshold),
        mirrors(mirrors),
        constrain_wrap(constrain_wrap && (wrap_modulus || public_wrap)),
        constrain_range(constrain_range && (wrap_modulus != 0 || range_modulus != 0)),
        range_modulus(range_modulus != 0 ? range_modulus : wrap_modulus) {
    if ((wrap_modulus || public_wrap) && wrap_threshold == 0)
      throw std::invalid_argument(
          "RnsDigitBinding_gadget(" + annotation_prefix +
          "): a wrap term needs an explicit wrap_threshold — pass the centering "
          "cutoff of the backend routine this binding mirrors (Lattigo centers on "
          "wrap_modulus >> 1); 0 no longer selects a default");
    if ((wrap_modulus || public_wrap) && mirrors.empty())
      throw std::invalid_argument(
          "RnsDigitBinding_gadget(" + annotation_prefix +
          "): a wrap term needs `mirrors` — name the backend routine whose "
          "centering this threshold transcribes (e.g. "
          "\"lattigo:DecomposeAndSplit.alpha1\"), so threshold_probe_test can "
          "measure it; use \"test:synthetic\" for a board that mirrors nothing");
    if (public_wrap) wrap_mod.allocate(pb, "rns_wrap_mod");
    bits.resize(value.size());
    for (std::size_t j = 0; j < value.size(); ++j)
      bits[j].allocate(pb, u_bits, "rns_bits");
    if (wrap_modulus || public_wrap) wrap.allocate(pb, value.size(), "rns_wrap");
  }

  std::uint64_t effective_threshold() const { return wrap_threshold; }

  void check_shared_representable(const std::uint64_t *shared) const {
    const std::uint64_t width_max =
        u_bits >= 64 ? ~std::uint64_t(0)
                     : ((std::uint64_t(1) << u_bits) - std::uint64_t(1));
    std::size_t bad_width = 0, bad_range = 0;
    std::size_t first_width = 0, first_range = 0;
    for (std::size_t j = 0; j < bits.size(); ++j) {
      if (shared[j] > width_max) {
        if (!bad_width++) first_width = j;
      }
      if (constrain_range && shared[j] >= range_modulus) {
        if (!bad_range++) first_range = j;
      }
    }
    if (bad_width)
      std::fprintf(stderr,
                   "  [rnsbind] %s: %zu/%zu coefficient(s) do not fit in %zu "
                   "bits (first: j=%zu value=%llu, max=%llu) — the digit's bit "
                   "WIDTH is wrong for this prime; recomp(bits) != value and the "
                   "board is unsatisfiable\n",
                   this->annotation_prefix.c_str(), bad_width, bits.size(),
                   u_bits, first_width,
                   (unsigned long long)shared[first_width],
                   (unsigned long long)width_max);
    if (bad_range)
      std::fprintf(stderr,
                   "  [rnsbind] %s: %zu/%zu coefficient(s) are >= range modulus "
                   "%llu (first: j=%zu value=%llu, threshold=%llu) — the lift "
                   "handed to this board is not the representative its baked "
                   "centering threshold accepts; constrain_range will reject it\n",
                   this->annotation_prefix.c_str(), bad_range, bits.size(),
                   (unsigned long long)range_modulus, first_range,
                   (unsigned long long)shared[first_range],
                   (unsigned long long)effective_threshold());
  }

  void generate_r1cs_constraints() {
    libsnark::pb_variable<FieldT> ONE_VAR;
    ONE_VAR.index = 0;
    auto boolean = [&](const libsnark::pb_variable<FieldT> &b) {
      libsnark::linear_combination<FieldT> lcB;
      lcB.add_term(b, FieldT::one());
      lcB.add_term(ONE_VAR, -FieldT::one());
      this->pb.add_r1cs_constraint(
          libsnark::r1cs_constraint<FieldT>(
              b, lcB, libsnark::linear_combination<FieldT>()),
          "");
    };
    const std::uint64_t threshold = effective_threshold();
    if (constrain_wrap) {
      cmp_eq.resize(bits.size());
      for (std::size_t j = 0; j < bits.size(); ++j)
        cmp_eq[j].allocate(this->pb, u_bits, "rns_cmp_eq");
    }
    if (constrain_range) {
      range_eq.resize(bits.size());
      for (std::size_t j = 0; j < bits.size(); ++j)
        range_eq[j].allocate(this->pb, u_bits, "rns_range_eq");
    }

    // The comparison is emitted by the shared prefix comparator (PrefixCompare.h)
    // -- same chain, same order, so the constraint system is unchanged and the keys
    // already baked against it stay valid. It is shared because the big-field range
    // boards need exactly this and had an arithmetic comparison instead, which is
    // vacuous in a field narrower than the value; see that header.
    auto ge_against = [&](std::size_t j, std::uint64_t C,
                          libsnark::pb_variable_array<FieldT> &eq) {
      return prefix_ge_constraints<FieldT>(
          this->pb, bits[j], [C](std::size_t k) { return ((C >> k) & 1ULL) != 0; },
          eq, u_bits);
    };

    for (std::size_t j = 0; j < bits.size(); ++j) {
      libsnark::linear_combination<FieldT> recomp;
      for (std::size_t k = 0; k < u_bits; ++k) {
        boolean(bits[j][k]);
        recomp.add_term(bits[j][k], FieldT(static_cast<long>(1L << k)));
      }
      if (constrain_range) {
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(
                libsnark::linear_combination<FieldT>(),
                ONE_VAR, ge_against(j, range_modulus, range_eq[j])),
            "");
      }
      if (constrain_wrap) {
        libsnark::linear_combination<FieldT> ge =
            ge_against(j, threshold, cmp_eq[j]);
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(wrap[j], ONE_VAR, ge), "");
      }
      if (public_wrap) {
        boolean(wrap[j]);
        libsnark::linear_combination<FieldT> rhs = recomp;
        rhs.add_term(value[j], -FieldT::one());
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(wrap_mod, wrap[j], rhs), "");
      } else {
        if (wrap_modulus) {
          boolean(wrap[j]);
          recomp.add_term(wrap[j],
                          -FieldT(static_cast<unsigned long>(wrap_modulus)));
        }
        this->pb.add_r1cs_constraint(
            libsnark::r1cs_constraint<FieldT>(recomp, ONE_VAR, value[j]), "");
      }
    }
  }

  void assign_bits_from_shared(const std::uint64_t *shared) {
    check_shared_representable(shared);
    const std::size_t nj = bits.size();
    #pragma omp parallel for schedule(static)
    for (std::size_t j = 0; j < nj; ++j)
      for (std::size_t k = 0; k < u_bits; ++k)
        this->pb.val(bits[j][k]) =
            ((shared[j] >> k) & 1ULL) ? FieldT::one() : FieldT::zero();
    if (public_wrap)
      this->pb.val(wrap_mod) = FieldT(static_cast<unsigned long>(wrap_modulus));
    if (wrap_modulus || public_wrap) {
      const std::uint64_t threshold = effective_threshold();
      for (std::size_t j = 0; j < bits.size(); ++j)
        this->pb.val(wrap[j]) =
            (shared[j] >= threshold) ? FieldT::one() : FieldT::zero();
    }
    auto fill_eq = [&](std::vector<libsnark::pb_variable_array<FieldT>> &eqs,
                       std::uint64_t C) {
      const std::size_t ne = eqs.size();
      #pragma omp parallel for schedule(static)
      for (std::size_t j = 0; j < ne; ++j)
        prefix_ge_witness<FieldT>(
            this->pb, eqs[j],
            [&, j](std::size_t k) { return ((shared[j] >> k) & 1ULL) != 0; },
            [C](std::size_t k) { return ((C >> k) & 1ULL) != 0; }, u_bits);
    };
    if (constrain_wrap) fill_eq(cmp_eq, effective_threshold());
    if (constrain_range) fill_eq(range_eq, range_modulus);
  }
};

}

#endif
