// crs_id_from_topology_key: the single derivation the CRS generator and the
// prover both resolve keys through.
//
// Two duties, and the first is the dangerous one:
//
//  1. REGRESSION. Every crs_id that existed before the bootstrap families were
//     added must be byte-identical, because a crs_id is a filename stem: change
//     one and the key on disk is silently orphaned while the prover asks for a
//     name nobody generated. That failure does not look like a bug, it looks
//     like a missing key. The expected strings below are literals on purpose —
//     re-deriving them from make_crs_id would just restate the implementation.
//
//  2. COVERAGE. Every bootstrap family must now resolve to a NON-empty crs_id.
//     An empty one means the board falls back to the runtime FNV cache, gets
//     written with an `unplanned_` id, and is rejected as uncheckable by
//     tools/vfhe_verify_tool.cpp — which is the state they were all in.
//
// Also pinned: the variants that MUST differ. Two boards that bake different
// constants and share a crs_id would have the second silently prove against the
// first's key, and ensure_crs's early return on a populated context means the
// mismatch would not even reach the fnv comparison.

#include "vfhe/CrsPlan.h"

#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void eq(const std::string &got, const std::string &want, const std::string &what) {
  const bool ok = got == want;
  std::cout << (ok ? "  ok   " : "  FAIL ") << what;
  if (!ok) std::cout << "\n         got  " << got << "\n         want " << want;
  std::cout << "\n";
  if (!ok) ++g_fail;
}

void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

std::string id(const std::string &tk, std::uint32_t mc = 5) {
  return vfhe::crs_id_from_topology_key(tk, mc, 1);
}

}  // namespace

int main() {
  std::cout << "== regression: pre-existing crs_ids unchanged ==\n";
  eq(id("ADD_LIMB_3_Q14_28"), "add__Q14_28__g1", "add");
  eq(id("MUL_LIMB_3_Q14_28"), "mul__Q14_28__g1", "mul");
  // The ciphertext COMPONENT count is the add/sub board's WIDTH, so it separates
  // keys. EvalMod adds on a degree-2 (pre-relin) ciphertext carry 3 components;
  // proving one with a 2-component board satisfies while leaving the third
  // polynomial out of the statement entirely. Emitted only when it is not 2, so
  // every ordinary add keeps exactly the id it had.
  eq(id("ADD_C3_LIMB_3_Q14_28"), "add__Q14_28__c3__g1", "add c3");
  check(id("ADD_C3_LIMB_3_Q14_28") != id("ADD_LIMB_3_Q14_28"),
        "add: the COMPONENT count separates keys");
  check(id("ADD_C1_LIMB_3_Q14_28") != id("ADD_C3_LIMB_3_Q14_28"),
        "add: and c1 is distinct from c3");
  check(vfhe::crs_field_slot_from_topology_key("ADD_C3_LIMB_3_Q14_28") == "Q14_28",
        "add: _C<n> does not disturb the field slot");
  check(vfhe::linop_ct_size_from_topology_key("ADD_C3_LIMB_3_Q14_28", 2) == 3 &&
            vfhe::linop_ct_size_from_topology_key("ADD_LIMB_3_Q14_28", 2) == 2,
        "add: the component count parses back out (default 2 when absent)");
  eq(id("RESCALE_LIMB_2_Q15_28"), "rescale__Q15_28__g1", "rescale");
  // RSDROP must not be swallowed by the RESCALE prefix.
  eq(id("RSDROP_LIMB_0_Q16_28"), "rescale_dropped__Q16_28__g1", "rescale_dropped");
  // The DROPPED prime's width is the rescale board's RnsDigitBinding size, so it
  // separates keys: a board that drops a 56-bit prime and one that drops a 60-bit
  // prime are different R1CS even at the same kept slot. The binding's wrap is a
  // free Boolean, so the width alone bounds the integer recomposed there -- share
  // one key across widths and you either cannot fit the honest value or you
  // loosen that bound on the narrower drop.
  eq(id("RESCALE_U56_LIMB_2_Q15_28"), "rescale__Q15_28__u56__g1", "rescale u56");
  check(id("RESCALE_U56_LIMB_2_Q15_28") != id("RESCALE_U60_LIMB_2_Q15_28"),
        "rescale: the dropped prime's WIDTH separates keys");
  // ...and the token sits before _LIMB_, so the field slot still parses.
  check(vfhe::crs_field_slot_from_topology_key("RESCALE_U56_LIMB_2_Q15_28") ==
            "Q15_28",
        "rescale: _U<bits> does not disturb the field slot");
  // A key with no _U is exactly the id it always had (legacy / uniform chains).
  eq(id("RESCALE_LIMB_2_Q15_28"), "rescale__Q15_28__g1", "rescale (no _U)");
  eq(id("RELIN_LIMB_1_Q14_28"), "relin__Q14_28__g1", "relin");
  eq(id("PMUL_LIMB_0_Q14_28"), "mulcp__Q14_28__g1", "mulcp");
  eq(id("PADD_LIMB_0_Q14_28"), "addcp__Q14_28__g1", "addcp");
  eq(id("NEG_LIMB_0_Q14_28"), "negate__Q14_28__g1", "negate");
  eq(id("MODSWITCH_LIMB_0_Q14_28"), "modswitch__Q14_28__g1", "modswitch");
  // rotate folds its offset in, sign encoded as a leading 'm'.
  eq(id("ROTATE_OFF3_LIMB_0_Q14_28"), "rotate__Q14_28__off3__g1", "rotate +3");
  eq(id("ROTATE_OFFm3_LIMB_0_Q14_28"), "rotate__Q14_28__offm3__g1", "rotate -3");
  // MODSWITCH must not be mistaken for MODUP.
  check(vfhe::crs_op_kind_from_topology_key("MODSWITCH_LIMB_0_Q14_28") == "modswitch",
        "MODSWITCH does not match the MODUP prefix");

  std::cout << "\n== coverage: bootstrap families now resolve ==\n";
  const std::vector<std::pair<std::string, std::string>> boot = {
      {"MODUP_C0_PROD_LIMB_0_Q0_60", "modup__Q0_60__prodc0__g1"},
      {"MODUP_C0_CONS_LIMB_3_Q1_60", "modup__Q1_60__consc0__g1"},
      {"MODUP_C1_CONS_LIMB_3_Q1_60", "modup__Q1_60__consc1__g1"},
      {"MODUP_C1_CONS_LIMB_0_P1_61", "modup__P1_61__consc1__g1"},
      {"LINTRANS_STEP66051_N3_LIMB_0_Q14_28", "lintrans__Q14_28__k3__g1"},
      {"PERMACC_STEP258_N5_LIMB_1_Q15_28", "permaccum__Q15_28__s258g5__g1"},
      {"MPKS_L8_P4_D2_G17_LIMB_3_Q14_28", "mpks__Q14_28__L8p4d2g17__g1"},
      {"MPKSD_L8_P4_D2_LIMB_3_Q14_28", "mpks_digit__Q14_28__L8p4d2__g1"},
      {"MPKSC_L8_P4_C2_LIMB_3_Q14_28", "mpks_combine__Q14_28__L8p4c2__g1"},
      {"MDP_L8_P4_C2_LIMB_3_Q14_28", "moddown__Q14_28__L8p4c2__g1"},
  };
  for (const auto &b : boot) eq(id(b.first), b.second, b.first);

  std::cout << "\n== the determinants that MUST separate keys ==\n";
  std::set<std::string> ids;
  std::vector<std::string> keys = {
      // component and side: the consuming board bakes the centering comparison,
      // and V[0]/V[1] compare against different constants.
      "MODUP_C0_PROD_LIMB_0_Q0_60", "MODUP_C1_PROD_LIMB_0_Q0_60",
      "MODUP_C0_CONS_LIMB_1_Q1_60", "MODUP_C1_CONS_LIMB_1_Q1_60",
      // BSGS diagonal count: it changes the board SIZE (K inputs, K products), so
      // it still separates. The matrix STEP no longer does -- see below.
      "LINTRANS_STEP0_N3_LIMB_0_Q14_28", "LINTRANS_STEP0_N4_LIMB_0_Q14_28",
      // permaccum: step and giant-step count.
      "PERMACC_STEP0_N5_LIMB_0_Q14_28", "PERMACC_STEP1_N5_LIMB_0_Q14_28",
      "PERMACC_STEP0_N6_LIMB_0_Q14_28",
      // key-switch: the Galois element whose output permutation the COMBINE board
      // bakes. MPKS (monolith) and MPKSC carry it; MPKSD must not -- see below.
      "MPKS_L8_P4_D2_G17_LIMB_3_Q14_28", "MPKS_L8_P4_D2_G25_LIMB_3_Q14_28",
      // RNS shape.
      "MPKS_L6_P4_D2_G17_LIMB_3_Q14_28", "MPKS_L8_P2_D2_G17_LIMB_3_Q14_28",
      "MPKS_L8_P4_D3_G17_LIMB_3_Q14_28",
      // field slot.
      "LINTRANS_STEP0_N3_LIMB_1_Q15_28",
  };
  for (const auto &k : keys) {
    const std::string i = id(k);
    if (i.empty()) {
      std::cout << "  FAIL " << k << " resolves to no crs_id\n";
      ++g_fail;
      continue;
    }
    if (!ids.insert(i).second) {
      std::cout << "  FAIL " << k << " collides on " << i << "\n";
      ++g_fail;
    }
  }
  check(ids.size() == keys.size(),
        "all " + std::to_string(keys.size()) + " determinant variations are distinct keys");

  std::cout << "\n== determinants that must NOT separate keys ==\n";
  // These are the two key-count reductions. Each is a claim about the BOARD: if the
  // R1CS really does not depend on the token, then keying on it mints identical
  // keys, and at N=2^16 that was ~37 TB (MPKSD) and ~15 TB (LINTRANS) of duplicates.
  //
  // The DFT diagonals are a public INPUT of gen_board_lineartransform, not a baked
  // coefficient, so one blueprint per baby-step count K serves every matrix step.
  check(id("LINTRANS_STEP0_N3_LIMB_0_Q14_28") ==
            id("LINTRANS_STEP1_N3_LIMB_0_Q14_28") &&
        id("LINTRANS_STEP0_N3_LIMB_0_Q14_28") ==
            id("LINTRANS_STEP65536_N3_LIMB_0_Q14_28"),
        "lintrans: the matrix step does NOT separate keys (diagonals are an input)");
  check(id("LINTRANS_STEP0_N3_LIMB_0_Q14_28") !=
            id("LINTRANS_STEP0_N4_LIMB_0_Q14_28"),
        "lintrans: the baby-step count DOES (it is the board's width)");

  // gen_board_relin_multip_digit takes no idx: the digit board has no output
  // permutation, so the Galois element is not one of its determinants.
  check(id("MPKSD_L8_P4_D2_G17_LIMB_3_Q14_28") ==
            id("MPKSD_L8_P4_D2_G25_LIMB_3_Q14_28"),
        "mpks_digit: the Galois element does NOT separate keys (no baked idx)");
  // The combine board USED to bake it, as res[s] = cin[idx[s]] + ks[idx[s]]. It now
  // proves the unpermuted form and the automorphism rides on the `out` port, so it
  // is Galois-free too -- the second half of the same reduction.
  check(id("MPKSC_L8_P4_D2_G17_LIMB_3_Q14_28") ==
            id("MPKSC_L8_P4_D2_G25_LIMB_3_Q14_28"),
        "mpks_combine: the Galois element does NOT separate keys either");
  // The MONOLITHIC key-switch still bakes its output permutation -- its combine
  // half is inline -- so the token must survive there. This is what stops the rule
  // from being a blanket "MPKS* never keys on G".
  check(id("MPKS_L8_P4_D2_G17_LIMB_3_Q14_28") !=
            id("MPKS_L8_P4_D2_G25_LIMB_3_Q14_28"),
        "mpks (monolith): it DOES -- that board still bakes the permutation");
  check(id("MPKSD_L8_P4_D2_G17_LIMB_3_Q14_28") !=
            id("MPKSD_L6_P4_D2_G17_LIMB_3_Q14_28"),
        "mpks_digit: the RNS shape still separates (it sets the digit bit-width)");
  // The DIGIT INDEX must separate: digit di decomposes over Q[di*nP .. ), whose
  // product's bit length IS the board's per-coefficient width. Different digits of
  // one shape are different R1CS, and sharing a key aborts on the FNV check.
  check(id("MPKSD_L8_P4_D2_I0_G17_LIMB_3_Q14_28") !=
            id("MPKSD_L8_P4_D2_I1_G17_LIMB_3_Q14_28"),
        "mpks_digit: the DIGIT INDEX separates keys (Bd differs per digit)");
  // ...and still nothing else does: same digit, different rotation, one key.
  check(id("MPKSD_L8_P4_D2_I1_G17_LIMB_3_Q14_28") ==
            id("MPKSD_L8_P4_D2_I1_G25_LIMB_3_Q14_28"),
        "mpks_digit: with the digit pinned, the Galois element still does not");
  // ModUp performs no gadget DECOMPOSITION -- every digit is the same centered
  // q0 lift times a scalar -- so its digits are NOT bounded by the digit groups.
  // Where the true bound exceeds a group's product (only the ragged last group
  // here), the board is sized from the bound instead, which is a different R1CS
  // and so a different key. Every group-bounded digit carries no _W and keeps
  // exactly the id it had.
  check(id("MPKSD_L17_P4_D5_I4_W576475045954584576_LIMB_3_Q14_28") !=
            id("MPKSD_L17_P4_D5_I4_LIMB_3_Q14_28"),
        "mpks_digit: ModUp's digit BOUND separates keys");
  eq(id("MPKSD_L17_P4_D5_I4_LIMB_3_Q14_28"),
     "mpks_digit__Q14_28__L17p4d5i4__g1", "mpks_digit (no _W) unchanged");
  // The range board that ranges that digit must land on the same distinction.
  check(id("MPRANGED_L17_P4_D5_I4_W576475045954584576_LIMB_0_Q14_28") !=
            id("MPRANGED_L17_P4_D5_I4_LIMB_0_Q14_28"),
        "range: ModUp's digit BOUND separates keys there too");
  // The combine board has no per-component shape, so it carries no _I at all.
  check(id("MPKSC_L8_P4_D2_LIMB_3_Q14_28") == id("MPKSC_L8_P4_D2_G17_LIMB_3_Q14_28"),
        "mpks_combine: unchanged -- no digit token, no Galois token");

  // BABYC -- the hoisted baby rotation's QP-basis combine. Its board is one
  // constraint per coefficient (sum the digit partials, plus P*c0 on component 0),
  // so the digit count and the component separate keys and nothing else does. In
  // particular the Galois element must not: it rides on the out PORT, exactly as
  // the split key-switch's does, so one key serves every rotation.
  check(id("BABYC_L12_P3_D4_C0_LIMB_0_Q14_28") !=
            id("BABYC_L12_P3_D4_C1_LIMB_0_Q14_28"),
        "baby_combine: the COMPONENT separates keys (only comp 0 carries P*c0)");
  check(id("BABYC_L12_P3_D4_C0_LIMB_0_Q14_28") !=
            id("BABYC_L12_P3_D2_C0_LIMB_0_Q14_28"),
        "baby_combine: the digit count separates keys (it is the board's width)");
  check(id("BABYC_L12_P3_D4_C0_LIMB_0_Q14_28") ==
            id("BABYC_L12_P3_D4_C0_LIMB_0_Q14_28"),
        "baby_combine: same shape, same key");
  check(::vfhe::crs_op_kind_from_topology_key("BABYC_L12_P3_D4_C0_LIMB_0_Q14_28") ==
            "baby_combine",
        "baby_combine: resolves to its own op kind, not the key-switch family");

  // The big-field range closers. A key-switch runs d+1 of them and they are d+1
  // DIFFERENT constraint systems: the X<P bound is bits(P) wide, digit i's is
  // bits(that digit's group product), and the groups differ (the last is short).
  // They shared one "MPRANGE" key, so under crs-plan addressing the first minted it
  // and every later one aborted on ensure_crs's fnv assertion -- the same collision
  // the MPKSD digit index exists to prevent, in the family beside it.
  check(id("MPRANGEX_L8_P4_D2_LIMB_0_Q0_60") !=
            id("MPRANGED_L8_P4_D2_I0_LIMB_0_Q0_60"),
        "range: the X<P closer and a digit closer are DIFFERENT keys");
  check(id("MPRANGED_L8_P4_D2_I0_LIMB_0_Q0_60") !=
            id("MPRANGED_L8_P4_D2_I1_LIMB_0_Q0_60"),
        "range: each DIGIT is its own key (Bd differs per digit)");
  check(::vfhe::crs_op_kind_from_topology_key("MPRANGEX_L8_P4_D2_LIMB_0_Q0_60") ==
            "mpks_range_x",
        "range: MPRANGEX resolves to its own op kind");
  check(::vfhe::crs_op_kind_from_topology_key("MPRANGED_L8_P4_D2_I1_LIMB_0_Q0_60") ==
            "mpks_range_d",
        "range: MPRANGED resolves to its own op kind, not MPKS");
  // gen_board_wide_range bakes (n, B) and M-1 and nothing else, so keying on the
  // automorphism would mint one identical big-field key per rotation. The emitter
  // drops the token; this is the second line of defence, so a stale key carrying
  // one cannot reintroduce the duplication.
  check(id("MPRANGEX_L8_P4_D2_G17_LIMB_0_Q0_60") ==
            id("MPRANGEX_L8_P4_D2_G25_LIMB_0_Q0_60"),
        "range: the Galois element does NOT separate keys");
  check(id("MDRANGE_L8_P4_C2_G17_LIMB_0_Q0_60") ==
            id("MDRANGE_L8_P4_C2_G25_LIMB_0_Q0_60"),
        "range: nor for the mod-down closer");
  // The mod-down's closer needs no split: every component is the same (nck, P)
  // board, so one key with several `part`s on disk.
  check(::vfhe::crs_op_kind_from_topology_key("MDRANGE_L8_P4_C2_LIMB_0_Q0_60") ==
            "moddown_range",
        "range: MDRANGE unchanged -- one shape for every component");

  std::cout << "\n== keys with no field slot stay unplanned ==\n";
  check(id("LINTRANS_STEP0_N3").empty(), "no _LIMB_ token => no crs_id");
  check(id("SOMETHING_ELSE_LIMB_0_Q14_28").empty(), "unknown family => no crs_id");

  // ---- build_crs_plan: the rescale PRODUCING-side keys --------------------
  //
  // The dropped prime is not one of the rescale's own field slots. A rescale whose
  // RESULT has mod_count limbs reads an operand with mod_count + 1 and divides out
  // limb `mod_count` -- the slot one ABOVE its top kept slot. Getting this wrong
  // does not look like a planning bug: the key is simply absent, and the prover
  // aborts mid-run with a FATAL missing-CRS on the FIRST rescale, which is the one
  // whose dropped slot sits highest.
  //
  // Four rescales over Q14..Q18, as ToyRegionOnly emits them.
  std::cout << "\n== build_crs_plan: rescale producing-side slots ==\n";
  {
    vfhe::SidecarPlan sp;
    for (std::uint32_t mc = 1; mc <= 4; ++mc)
      for (std::uint32_t l = 0; l < mc; ++l) {
        vfhe::TraceEntry te;
        te.op_index = mc;
        te.limb_index = l;
        te.op_kind = "rescale";
        te.mod_count = mc;
        te.topology_key = "RESCALE_LIMB_" + std::to_string(l) + "_Q" +
                          std::to_string(14 + l) + "_28";
        sp.entries.push_back(te);
      }
    std::set<std::string> got;
    for (const auto &e : vfhe::build_crs_plan(sp, 1).entries)
      if (e.op_kind == "rescale_dropped") got.insert(e.crs_id);
    const std::set<std::string> want{
        "rescale_dropped__Q15_28__g1", "rescale_dropped__Q16_28__g1",
        "rescale_dropped__Q17_28__g1", "rescale_dropped__Q18_28__g1"};
    check(got == want, "dropped slot is kept-slot + mod_count, not the kept set");
    if (got != want) {
      std::cout << "         got ";
      for (const auto &s : got) std::cout << s << " ";
      std::cout << "\n";
    }
    // The bottom prime is a kept slot of every rescale and is never dropped, so it
    // must not appear -- the old rule got this right only by excluding the minimum.
    check(!got.count("rescale_dropped__Q14_28__g1"),
          "the bottom prime is never rescaled away");
  }

  std::cout << "\n" << (g_fail ? "FAILED" : "PASSED") << " (" << g_fail
            << " failures)\n";
  return g_fail ? 1 : 0;
}
