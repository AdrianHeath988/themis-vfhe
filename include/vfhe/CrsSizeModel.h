// Compile-time predictor of a lattice-zkSNARK key's size, so the region-builder can
// weigh keys BEFORE any is generated: bytes = FIXED[field] + K[field]*constraints,
// fitted at N=2^13, ctSize=2. A pointwise op is 2*N constraints (5*N for mul), and a
// region board concatenates its members into one R1CS -- paying FIXED once instead of
// per member, which is the whole amortization the builder trades on. Field bucket
// comes from the slot's prover_field_bucket_bits (28 native, >=30 big-int).
//
// KNOWN WRONG IN FORM, not merely in slope. A key's size is a STEP function of the
// QAP's FFT domain -- constraints rounded UP to a power of two. Measured on Lattigo,
// ToyBoot ['mul'] (40960 cons) and ['addcp','add'] (32768 cons) are BYTE-IDENTICAL at
// 475,778,808, which no linear model can reproduce; bytes = 343.4 MB + 2020 B *
// domain(cons) fits all five measured boards within 0.2%, and its fixed term agrees
// with FIXED here to 2.4%, so only the variable term's SHAPE is wrong.
//
// The linear form stays because the step form breaks RegionGroupCostModel's pair-cost
// decomposition (dWaste = C_B*omega_A + C_A*omega_B), which needs waste additive in
// constraints -- a structural change to the grouping search, not a constant swap. A
// re-fit of K alone to 2479 was tried and REVERTED: it fits ToyRegionOnly to 1% but
// misses ToyBoot by 5-12% (different domain buckets), and the merge it enabled on
// ToyAllOps doubles a proof's FFT domain, measured at ~6.8 s of extra prove per proof
// against ~0.2 s of load saved. A linear model cannot see a bucket boundary, so it
// cannot tell a free merge from a ruinous one; 3615.9 is the conservative side of
// that error and matches shipped behaviour.

#ifndef VFHE_CRS_SIZE_MODEL_H
#define VFHE_CRS_SIZE_MODEL_H

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "vfhe/PrimeCatalogGenerated.h"

namespace vfhe {

enum class PointOp : std::uint8_t { Add, Mul, Mulcp, Addcp, Negate };

inline constexpr bool point_op_from_kind(std::string_view op_kind, PointOp &out) {
  if (op_kind == "add") { out = PointOp::Add; return true; }
  if (op_kind == "mul") { out = PointOp::Mul; return true; }
  if (op_kind == "mulcp") { out = PointOp::Mulcp; return true; }
  if (op_kind == "addcp") { out = PointOp::Addcp; return true; }
  if (op_kind == "negate") { out = PointOp::Negate; return true; }
  return false;
}

struct CrsSizeModel {
  static constexpr std::uint64_t kN = ActiveConfig::kPolyDegree;
  static constexpr std::uint64_t kCtSize = 2;

  static constexpr double kFixed_native = 351737237.0;
  static constexpr double kK_native = 3615.9;
  static constexpr double kFixed_big = 2210624956.0;
  static constexpr double kK_big = 6480.6;

  static constexpr std::uint64_t op_constraints(PointOp op) {
    return (op == PointOp::Mul) ? 5ull * kN : 2ull * kN;
  }

  static constexpr bool slot_is_big(const PrimeSlot &s) {
    return s.prover_field_bucket_bits >= 30;
  }
  static constexpr bool slot_is_big(std::string_view slot_id) {
    const PrimeSlot *s = find_slot(slot_id);
    return s ? slot_is_big(*s) : false;
  }

  static constexpr std::uint64_t key_bytes(bool big, std::uint64_t constraints) {
    const double F = big ? kFixed_big : kFixed_native;
    const double K = big ? kK_big : kK_native;
    return static_cast<std::uint64_t>(F + K * static_cast<double>(constraints));
  }

  static constexpr std::uint64_t single_op_bytes(PointOp op, bool big) {
    return key_bytes(big, op_constraints(op));
  }

  static constexpr std::uint64_t region_slot_bytes(bool big, std::uint32_t n_add,
                                                   std::uint32_t n_mul,
                                                   std::uint32_t n_mulcp,
                                                   std::uint32_t n_addcp,
                                                   std::uint32_t n_negate = 0) {
    const std::uint64_t con =
        (std::uint64_t(n_add) + n_mulcp + n_addcp + n_negate) * (2ull * kN) +
        std::uint64_t(n_mul) * (5ull * kN);
    return key_bytes(big, con);
  }

  static constexpr std::uint64_t universal_key_bytes(bool big) {
    return key_bytes(big, 13ull * kN);
  }

  static constexpr std::uint64_t mib(std::uint64_t bytes) {
    return bytes / (1024ull * 1024ull);
  }
};

}

#endif
