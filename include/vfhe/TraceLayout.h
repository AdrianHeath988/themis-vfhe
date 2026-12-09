// Byte layouts of the self-describing trace buffers -- the single description of where
// each op's operands, advice and results sit, shared by the runtime that writes a buffer
// and the prover that reads it. Everything is N*sizeof(uint64) polys laid end to end
// with offsets by running sum, so a layout change is a wire-format change on both sides
// at once.
//
// Shapes worth knowing:
//   modswitch  BOTH regions are sized at the RESULT limb count. The op is a pure limb
//              truncation, surviving limbs are byte-identical, and the dropped ones have
//              no consumer -- so only "the survivors are unchanged" is worth binding.
//   rescale    captures the divide-and-round output as well as the (i)NTT scratch, so
//              the prover never recomputes polynomial state: every (i)NTT input and
//              output is in the trace.
//   relin      phase C mirrors rescale's mod-down block with the special prime P dropped
//              instead of q_last, and phase B (rns_factors x digits forward NTTs) is by
//              far the largest region. The mod-up base extension is taken from the trace
//              as ADVICE (paper 4.2.2) rather than proved, so the target's iNTT stages
//              are not dumped. Base-diagonal modup slots exist but go unused.
//   multi-P    no `target` region (the grouped gadget has no diagonal reuse), digit count
//              d = ceil(L/nP), and nP advice residues per component. Its mod-down binding
//              divround_i = centered([c_P])_{q_i} still needs a WIDE-integer base
//              extension: RnsDigitBinding caps at ~62 bits with a single Boolean wrap,
//              but here w ∈ [0,P) is ~nP*61 bits and the per-residue quotients are large
//              integers, not 0/1.

#ifndef VFHE_TRACE_LAYOUT_H
#define VFHE_TRACE_LAYOUT_H
#include <cstddef>
#include <cstdint>

namespace vfhe {

struct TraceParams {
  std::size_t N;
  std::size_t mod_count;
  std::size_t d;
};

struct AddTraceLayout {
  std::size_t operand0_byte_offset;
  std::size_t operand1_byte_offset;
  std::size_t result_byte_offset;
  std::size_t per_operand_bytes;
  std::size_t total_bytes;
};

inline AddTraceLayout layout_add(const TraceParams &p,
                                 std::size_t max_ct_size) {
  AddTraceLayout layout{};
  const std::size_t bytes_per_poly =
      p.N * p.mod_count * sizeof(std::uint64_t);
  layout.per_operand_bytes = max_ct_size * bytes_per_poly;
  layout.operand0_byte_offset = 0;
  layout.operand1_byte_offset = layout.per_operand_bytes;
  layout.result_byte_offset = 2 * layout.per_operand_bytes;
  layout.total_bytes = 3 * layout.per_operand_bytes;
  return layout;
}

using SubTraceLayout = AddTraceLayout;
inline SubTraceLayout layout_sub(const TraceParams &p, std::size_t max_ct_size) {
  return layout_add(p, max_ct_size);
}

struct NegateTraceLayout {
  std::size_t operand_byte_offset;
  std::size_t result_byte_offset;
  std::size_t per_operand_bytes;
  std::size_t total_bytes;
};

inline NegateTraceLayout layout_negate(const TraceParams &p,
                                       std::size_t ct_size) {
  NegateTraceLayout layout{};
  const std::size_t bytes_per_poly = p.N * p.mod_count * sizeof(std::uint64_t);
  layout.per_operand_bytes = ct_size * bytes_per_poly;
  layout.operand_byte_offset = 0;
  layout.result_byte_offset = layout.per_operand_bytes;
  layout.total_bytes = 2 * layout.per_operand_bytes;
  return layout;
}

using InttTraceLayout = NegateTraceLayout;
inline InttTraceLayout layout_intt(const TraceParams &p, std::size_t ct_size) {
  return layout_negate(p, ct_size);
}

struct ModswitchTraceLayout {
  std::size_t operand_byte_offset;
  std::size_t result_byte_offset;
  std::size_t per_operand_bytes;
  std::size_t total_bytes;
};

inline ModswitchTraceLayout layout_modswitch(const TraceParams &p,
                                             std::size_t ct_size) {
  ModswitchTraceLayout layout{};
  const std::size_t bytes_per_poly = p.N * p.mod_count * sizeof(std::uint64_t);
  layout.per_operand_bytes = ct_size * bytes_per_poly;
  layout.operand_byte_offset = 0;
  layout.result_byte_offset = layout.per_operand_bytes;
  layout.total_bytes = 2 * layout.per_operand_bytes;
  return layout;
}

struct MulTraceLayout {
  std::size_t operand0_byte_offset;
  std::size_t operand1_byte_offset;
  std::size_t result_byte_offset;
  std::size_t operand0_bytes;
  std::size_t operand1_bytes;
  std::size_t result_bytes;
  std::size_t total_bytes;
};

inline MulTraceLayout layout_mul(const TraceParams &p,
                                 std::size_t encrypted1_size,
                                 std::size_t encrypted2_size) {
  MulTraceLayout layout{};
  const std::size_t bytes_per_poly =
      p.N * p.mod_count * sizeof(std::uint64_t);
  const std::size_t result_size = encrypted1_size + encrypted2_size - 1;
  layout.operand0_bytes = encrypted1_size * bytes_per_poly;
  layout.operand1_bytes = encrypted2_size * bytes_per_poly;
  layout.result_bytes = result_size * bytes_per_poly;
  layout.operand0_byte_offset = 0;
  layout.operand1_byte_offset = layout.operand0_bytes;
  layout.result_byte_offset = layout.operand0_bytes + layout.operand1_bytes;
  layout.total_bytes =
      layout.operand0_bytes + layout.operand1_bytes + layout.result_bytes;
  return layout;
}

struct PlainOpTraceLayout {
  std::size_t operand_byte_offset;
  std::size_t plaintext_byte_offset;
  std::size_t result_byte_offset;
  std::size_t bytes_per_poly;
  std::size_t total_bytes;
};

inline PlainOpTraceLayout layout_plainop(const TraceParams &p,
                                         std::size_t ct_size) {
  PlainOpTraceLayout layout{};
  layout.bytes_per_poly = p.N * p.mod_count * sizeof(std::uint64_t);
  layout.operand_byte_offset = 0;
  layout.plaintext_byte_offset = ct_size * layout.bytes_per_poly;
  layout.result_byte_offset = (ct_size + 1) * layout.bytes_per_poly;
  layout.total_bytes = (2 * ct_size + 1) * layout.bytes_per_poly;
  return layout;
}

inline std::size_t ntt_stage_count(std::size_t N) {
  std::size_t stages = 0;
  while ((std::size_t{1} << stages) < N)
    ++stages;
  return stages;
}

struct RescaleTraceLayout {
  std::size_t operand_byte_offset;
  std::size_t intt_scratch_byte_offset;
  std::size_t advice_byte_offset;
  std::size_t divround_coeff_byte_offset;
  std::size_t ntt_scratch_byte_offset;
  std::size_t result_byte_offset;

  std::size_t operand_bytes;
  std::size_t intt_scratch_bytes;
  std::size_t advice_bytes;
  std::size_t divround_coeff_bytes;
  std::size_t ntt_scratch_bytes;
  std::size_t result_bytes;

  std::size_t stages;
  std::size_t total_bytes;
};

inline RescaleTraceLayout layout_rescale(const TraceParams &p,
                                         std::size_t ct_size) {
  RescaleTraceLayout layout{};
  const std::size_t bytes_per_limb_poly = p.N * sizeof(std::uint64_t);
  const std::size_t in_limbs = p.mod_count;
  const std::size_t out_limbs = p.mod_count - 1;
  const std::size_t dropped_limbs = 1;
  layout.stages = ntt_stage_count(p.N);

  layout.operand_bytes = ct_size * in_limbs * bytes_per_limb_poly;
  layout.intt_scratch_bytes =
      layout.stages * ct_size * dropped_limbs * bytes_per_limb_poly;
  layout.advice_bytes = ct_size * dropped_limbs * bytes_per_limb_poly;
  layout.divround_coeff_bytes = ct_size * out_limbs * bytes_per_limb_poly;
  layout.ntt_scratch_bytes =
      layout.stages * ct_size * out_limbs * bytes_per_limb_poly;
  layout.result_bytes = ct_size * out_limbs * bytes_per_limb_poly;

  std::size_t off = 0;
  layout.operand_byte_offset = off;
  off += layout.operand_bytes;
  layout.intt_scratch_byte_offset = off;
  off += layout.intt_scratch_bytes;
  layout.advice_byte_offset = off;
  off += layout.advice_bytes;
  layout.divround_coeff_byte_offset = off;
  off += layout.divround_coeff_bytes;
  layout.ntt_scratch_byte_offset = off;
  off += layout.ntt_scratch_bytes;
  layout.result_byte_offset = off;
  off += layout.result_bytes;
  layout.total_bytes = off;
  return layout;
}

struct RelinTraceLayout {
  std::size_t target_byte_offset;
  std::size_t c_in_byte_offset;
  std::size_t modup_coeff_byte_offset;
  std::size_t modup_ntt_byte_offset;
  std::size_t evk_byte_offset;
  std::size_t prod_byte_offset;
  std::size_t md_intt_byte_offset;
  std::size_t md_advice_byte_offset;
  std::size_t md_divround_byte_offset;
  std::size_t md_ntt_byte_offset;
  std::size_t ks_byte_offset;
  std::size_t result_byte_offset;

  std::size_t target_bytes;
  std::size_t c_in_bytes;
  std::size_t modup_coeff_bytes;
  std::size_t modup_ntt_bytes;
  std::size_t evk_bytes;
  std::size_t prod_bytes;
  std::size_t md_intt_bytes;
  std::size_t md_advice_bytes;
  std::size_t md_divround_bytes;
  std::size_t md_ntt_bytes;
  std::size_t ks_bytes;
  std::size_t result_bytes;

  std::size_t stages;
  std::size_t digits;
  std::size_t special;
  std::size_t rns_factors;
  std::size_t total_bytes;
};

inline RelinTraceLayout layout_relin(const TraceParams &p, std::size_t ct_out) {
  RelinTraceLayout layout{};
  const std::size_t bytes_per_limb_poly = p.N * sizeof(std::uint64_t);
  const std::size_t L = p.mod_count;
  const std::size_t S = p.d ? p.d : 1;
  const std::size_t F = L + S;
  layout.stages = ntt_stage_count(p.N);
  layout.digits = L;
  layout.special = S;
  layout.rns_factors = F;

  layout.target_bytes = L * bytes_per_limb_poly;
  layout.c_in_bytes = ct_out * L * bytes_per_limb_poly;
  layout.modup_coeff_bytes = F * L * bytes_per_limb_poly;
  layout.modup_ntt_bytes = F * L * layout.stages * bytes_per_limb_poly;
  layout.evk_bytes = L * ct_out * F * bytes_per_limb_poly;
  layout.prod_bytes = ct_out * F * bytes_per_limb_poly;
  layout.md_intt_bytes = ct_out * S * layout.stages * bytes_per_limb_poly;
  layout.md_advice_bytes = ct_out * S * bytes_per_limb_poly;
  layout.md_divround_bytes = ct_out * L * bytes_per_limb_poly;
  layout.md_ntt_bytes = ct_out * L * layout.stages * bytes_per_limb_poly;
  layout.ks_bytes = ct_out * L * bytes_per_limb_poly;
  layout.result_bytes = ct_out * L * bytes_per_limb_poly;

  std::size_t off = 0;
  layout.target_byte_offset = off;
  off += layout.target_bytes;
  layout.c_in_byte_offset = off;
  off += layout.c_in_bytes;
  layout.modup_coeff_byte_offset = off;
  off += layout.modup_coeff_bytes;
  layout.modup_ntt_byte_offset = off;
  off += layout.modup_ntt_bytes;
  layout.evk_byte_offset = off;
  off += layout.evk_bytes;
  layout.prod_byte_offset = off;
  off += layout.prod_bytes;
  layout.md_intt_byte_offset = off;
  off += layout.md_intt_bytes;
  layout.md_advice_byte_offset = off;
  off += layout.md_advice_bytes;
  layout.md_divround_byte_offset = off;
  off += layout.md_divround_bytes;
  layout.md_ntt_byte_offset = off;
  off += layout.md_ntt_bytes;
  layout.ks_byte_offset = off;
  off += layout.ks_bytes;
  layout.result_byte_offset = off;
  off += layout.result_bytes;
  layout.total_bytes = off;
  return layout;
}

struct RelinMultiPLayout {
  std::size_t c_in_byte_offset, modup_coeff_byte_offset, modup_ntt_byte_offset;
  std::size_t evk_byte_offset, prod_byte_offset, md_intt_byte_offset;
  std::size_t md_advice_byte_offset, md_divround_byte_offset, md_ntt_byte_offset;
  std::size_t ks_byte_offset, result_byte_offset;
  std::size_t stages, L, nP, d, F, ct_out, total_bytes;
};

inline RelinMultiPLayout layout_relin_multip(std::size_t N, std::size_t L,
                                             std::size_t nP, std::size_t d,
                                             std::size_t ct_out) {
  RelinMultiPLayout g{};
  const std::size_t bpl = N * sizeof(std::uint64_t);
  const std::size_t F = L + nP;
  const std::size_t stages = ntt_stage_count(N);
  g.stages = stages;
  g.L = L;
  g.nP = nP;
  g.d = d;
  g.F = F;
  g.ct_out = ct_out;
  std::size_t off = 0;
  g.c_in_byte_offset = off;
  off += ct_out * L * bpl;
  g.modup_coeff_byte_offset = off;
  off += F * d * bpl;
  g.modup_ntt_byte_offset = off;
  off += F * d * stages * bpl;
  g.evk_byte_offset = off;
  off += d * ct_out * F * bpl;
  g.prod_byte_offset = off;
  off += ct_out * F * bpl;
  g.md_intt_byte_offset = off;
  off += ct_out * nP * stages * bpl;
  g.md_advice_byte_offset = off;
  off += ct_out * nP * bpl;
  g.md_divround_byte_offset = off;
  off += ct_out * L * bpl;
  g.md_ntt_byte_offset = off;
  off += ct_out * L * stages * bpl;
  g.ks_byte_offset = off;
  off += ct_out * L * bpl;
  g.result_byte_offset = off;
  off += ct_out * L * bpl;
  g.total_bytes = off;
  return g;
}

struct ModUpTraceLayout {
  std::size_t operand_byte_offset;
  std::size_t lift_byte_offset;
  std::size_t sign_byte_offset;
  std::size_t ntt_byte_offset;
  std::size_t bytes_per_poly;
  std::size_t stages;
  std::size_t total_bytes;
};

inline ModUpTraceLayout layout_modup(const TraceParams &p) {
  ModUpTraceLayout layout{};
  layout.bytes_per_poly = p.N * sizeof(std::uint64_t);
  layout.stages = ntt_stage_count(p.N);
  layout.operand_byte_offset = 0;
  layout.lift_byte_offset = layout.bytes_per_poly;
  layout.sign_byte_offset = 2 * layout.bytes_per_poly;
  layout.ntt_byte_offset = 3 * layout.bytes_per_poly;
  layout.total_bytes = (3 + layout.stages) * layout.bytes_per_poly;
  return layout;
}

// The MULTI-SECTION ModUp buffer: every proof of one ModUp (both components'
// producing boards and all their consuming boards) reads ONE buffer, so they share a
// sub-op and hence the Shared nets their bits land on. Layout:
//   [kModUpMultiMagic][n_limb]  then 2*n_limb layout_modup sections, comp-major:
//   section(comp, limb) at kModUpMultiHeader + (comp*n_limb + limb)*section_bytes.
// limb is the factor index the lift lands in (Q: i, P: n_q + v; the producing
// section sits at limb 0). Mirrors proveModUpSNARK (bootstrap_prove.go).
inline constexpr std::uint64_t kModUpMultiMagic = 0x325055444F4DULL;
inline constexpr std::size_t kModUpMultiHeader = 16;
inline std::size_t modup_multi_section_offset(std::size_t n_limb, std::size_t comp,
                                              std::size_t limb,
                                              std::size_t section_bytes) {
  return kModUpMultiHeader + (comp * n_limb + limb) * section_bytes;
}

// The PER-LIMB SECTION buffer: one buffer holds every limb's section of one logical
// op whose board is built one field at a time and reads a limb-independent layout
// (the BSGS inner sum and the giant-step accumulate). Every limb's board reads its
// own section of that ONE buffer, so the family is ONE sub-op whose boards sit at
// their real factor limbs -- the op's ports land on the same nets as the key-switch
// boards that produce and consume them (factor index = limb, Q then P). Layout:
//   [kLimbSectionsMagic][n_sections][section_bytes]  then n_sections sections,
//   section(limb) at kLimbSectionsHeader + limb*section_bytes.
// A section for a limb the op does not reach is present (zero-filled) so the
// addressing stays a single multiply. Mirrors writeLimbSections (bootstrap_prove.go).
inline constexpr std::uint64_t kLimbSectionsMagic = 0x534345534232494CULL;  // "LI2BSECS"
inline constexpr std::size_t kLimbSectionsHeader = 24;

struct LinTransTraceLayout {
  std::size_t in_byte_offset;
  std::size_t w_byte_offset;
  std::size_t out_byte_offset;
  std::size_t bytes_per_poly;
  std::size_t k_diagonals;
  std::size_t ct_size;
  std::size_t total_bytes;
};

inline LinTransTraceLayout layout_lineartransform(const TraceParams &p,
                                                  std::size_t k_diagonals,
                                                  std::size_t ct_size) {
  LinTransTraceLayout layout{};
  layout.bytes_per_poly = p.N * sizeof(std::uint64_t);
  layout.k_diagonals = k_diagonals;
  layout.ct_size = ct_size;
  layout.in_byte_offset = 0;
  layout.w_byte_offset = k_diagonals * ct_size * layout.bytes_per_poly;
  layout.out_byte_offset =
      (k_diagonals * ct_size + k_diagonals) * layout.bytes_per_poly;
  layout.total_bytes =
      (k_diagonals * ct_size + k_diagonals + ct_size) * layout.bytes_per_poly;
  return layout;
}

struct PermAccumTraceLayout {
  std::size_t in_byte_offset;
  std::size_t idx_byte_offset;
  std::size_t out_byte_offset;
  std::size_t bytes_per_poly;
  std::size_t n_giant;
  std::size_t ct_size;
  std::size_t total_bytes;
};

inline PermAccumTraceLayout layout_permaccum(const TraceParams &p,
                                             std::size_t n_giant,
                                             std::size_t ct_size) {
  PermAccumTraceLayout layout{};
  layout.bytes_per_poly = p.N * sizeof(std::uint64_t);
  layout.n_giant = n_giant;
  layout.ct_size = ct_size;
  layout.in_byte_offset = 0;
  layout.idx_byte_offset = n_giant * ct_size * layout.bytes_per_poly;
  layout.out_byte_offset =
      (n_giant * ct_size + n_giant) * layout.bytes_per_poly;
  layout.total_bytes =
      (n_giant * ct_size + n_giant + ct_size) * layout.bytes_per_poly;
  return layout;
}

struct ModDownPLayout {
  std::size_t prod_byte_offset, advice_byte_offset, divround_byte_offset;
  std::size_t ntt_byte_offset, ks_byte_offset, total_bytes;
  // The P-basis half of the mod-down's INPUT, [comp][Pv], NTT form. Appended at the
  // end so every earlier offset is unchanged. The P factor proves
  // advice = iNTT(prodP) against it, and prodP is its boundary operand -- without
  // it the P-side residue was advice tied to nothing.
  std::size_t prodp_byte_offset;
  std::size_t stages, L, nP, n_comp;
};

inline ModDownPLayout layout_moddown_p(std::size_t N, std::size_t L,
                                       std::size_t nP, std::size_t n_comp) {
  ModDownPLayout g{};
  const std::size_t bpl = N * sizeof(std::uint64_t);
  const std::size_t stages = ntt_stage_count(N);
  g.stages = stages;
  g.L = L;
  g.nP = nP;
  g.n_comp = n_comp;
  std::size_t off = 0;
  g.prod_byte_offset = off;
  off += n_comp * L * bpl;
  g.advice_byte_offset = off;
  off += n_comp * nP * bpl;
  g.divround_byte_offset = off;
  off += n_comp * L * bpl;
  g.ntt_byte_offset = off;
  off += n_comp * L * stages * bpl;
  g.ks_byte_offset = off;
  off += n_comp * L * bpl;
  g.prodp_byte_offset = off;
  off += n_comp * nP * bpl;
  g.total_bytes = off;
  return g;
}

}

#endif
