// AssignMaintenanceKeys — walk back from ONE blueprint toward one key per level
// for the key-switch maintenance family (relin / rotate).
//
// A key-switch board decomposes the ciphertext into Lq RNS digits and mod-ups each
// into Lq limbs, so its R1CS is O(Lq^2). Blueprinting (Atapoor §3.2) builds it at a
// fixed length and zero-pads digits [mod_count..Lq_bp), which is what lets one key
// serve every level; with a single blueprint that length is the TOP of the chain,
// so a relin at mod_count 1 on a 6-limb chain proves a 36-unit board to do 1 unit
// of work. That padding is pure prover time.
//
// This pass spends CRS storage to buy it back. K blueprints per prime slot cut the
// occupied level range into K buckets, and each op proves against the smallest cap
// that covers it. Because cost is cap^2, the cuts are NOT evenly spaced — bucket
// widths shrink toward the top of the chain where the work is
// (vfhe::maintenance_key_caps_weighted picks the exact optimum by DP).
//
// K IS NOT CONFIGURED. It is derived here, per program, by vfhe::maint_choose_caps
// (include/vfhe/MaintenanceCostModel.h) from the calibrated board-size constants in
// the prime catalog. Rungs are added while each one still removes more padding than
// it adds residency —
//   eta = [Waste(K) - Waste(K+1)] / [W(K+1) - W(K)] > theta
// — and that is the WHOLE rule. The host residency budget no longer caps the
// ladder: W(K) and its admitted/over-budget verdict are still costed and written
// into the plan, but they decide nothing (see RESIDENCY IS REPORTED, NOT ENFORCED
// in MaintenanceCostModel.h). Keeping M out of the selector is what makes the
// ladder a function of the PROGRAM alone rather than of the box that compiled it.
// eta still depends on the level histogram, so neither the catalog nor the prover
// can reproduce the answer without being told.
//
// Which means the pass has one more job than materializing the assignment: it
// PUBLISHES the ladder (HECATE_VFHE_MAINT_CAPS + the plan JSON) so the rest of this
// process and the prover mint the same crs_ids. What it materializes is
// `vfhe.maint_cap` / `vfhe.maint_crs_id` on every key-switch mark (and its ckks op),
// so the schedule is visible in the IR and reaches the sidecar through EmitHEVM.
//
// Runs AFTER mark-vfhe-traces (it reads the marks' op_kind / mod_count) and beside
// build-vfhe-regions, which does the same job for the POINTWISE family.

#include "hecate/Dialect/CKKS/IR/PolyTypeInterface.h"
#include "hecate/Dialect/vFHE/IR/vFHEOps.h"
#include "hecate/Dialect/vFHE/Transforms/Passes.h"
#include "vfhe/CrsPlan.h"
#include "vfhe/MaintenanceCostModel.h"
#include "vfhe/MaintenanceKeys.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace hecate {
namespace vfhe {

#define GEN_PASS_DEF_ASSIGNMAINTENANCEKEYS
#include "hecate/Dialect/vFHE/Transforms/Passes.h.inc"

namespace {

struct AssignMaintenanceKeysPass
    : public impl::AssignMaintenanceKeysBase<AssignMaintenanceKeysPass> {
  using impl::AssignMaintenanceKeysBase<
      AssignMaintenanceKeysPass>::AssignMaintenanceKeysBase;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    mlir::OpBuilder builder(&getContext());

    // Chain length comes from the catalog (ActiveConfig) unless the pass options
    // override it. Everything else the ladder needs comes from the cost model:
    // catalog constants, then deployment env, then these options (most local wins).
    const std::uint32_t chainMax =
        maxBlueprint != 0u ? maxBlueprint : ::vfhe::maintenance_blueprint_max();
    ::vfhe::MaintCostParams cost = ::vfhe::MaintCostParams::from_catalog();
    if (residencyGB > 0.0) cost.residency_gb = residencyGB;
    if (residencySlack > 0.0) cost.slack = residencySlack;
    if (wasteTheta > 0.0) cost.waste_theta = wasteTheta;
    if (forceK != 0u) cost.force_k = forceK;

    // PROGRAM-AWARE cut placement. Walk the key-switch ops first and record how many
    // limb-proofs each LEVEL will actually run (a relin at mod_count m emits m base
    // limbs + 1 for the special prime P). Then place the cuts to minimize the board
    // work THIS program does, with candidate cuts restricted to levels it visits.
    //
    // The alternative -- spreading cuts uniformly over the declared chain [1..L] -- is
    // wrong whenever a program occupies only part of it, and silently wastes rungs:
    // on the depth-5 circuit at 8 limbs (relins at mod_count 8..4) the uniform K=3
    // ladder put a whole rung at cap 3, where nothing ever lands, so three buckets
    // behaved as two.
    //
    // The same walk collects the distinct KEY FAMILIES -- (op_kind, field_slot,
    // rotate offset) triples -- because eta's denominator, W(K+1) - W(K), is the
    // bytes a rung ADDS, and a rung is paid for once per key family it instantiates.
    // A program with many rotate offsets pays for a rung many times over, which is
    // what keeps eta honest on rotation-heavy programs now that nothing else bounds
    // the ladder.
    std::map<std::uint32_t, std::uint64_t> level_weight;
    std::map<std::string, ::vfhe::MaintKeyFamily> families;
    llvm::DenseSet<mlir::Operation *> counted;
    func.walk([&](MarkOp mark) {
      const std::string kind = mark.getOpKind().str();
      if (!::vfhe::op_is_blueprint_bucketed(kind)) return;

      // ---- key family (per mark: one mark is one limb of one slot) ----
      const std::string tk = mark.getTopologyKey().str();
      const std::string slot = ::vfhe::crs_field_slot_from_topology_key(tk);
      if (!slot.empty()) {
        const std::string variant =
            kind == "rotate" ? ::vfhe::crs_rotate_variant_from_topology_key(tk)
                             : std::string();
        ::vfhe::MaintKeyFamily f;
        f.p_factor = slot[0] == 'P';
        const std::size_t lp = tk.find("_LIMB_");
        if (!f.p_factor && lp != std::string::npos)
          f.limb = static_cast<std::uint32_t>(
              std::strtoul(tk.c_str() + lp + 6, nullptr, 10));
        families[kind + "|" + slot + "|" + variant] = f;
      }

      // ---- level histogram (per OP: limb-proofs are counted once) ----
      mlir::Operation *def = mark.getTracedValue().getDefiningOp();
      if (!def || !counted.insert(def).second) return;
      std::uint32_t m = static_cast<std::uint32_t>(mark.getModCount());
      if (def->getNumResults() == 1)
        if (auto pt = def->getResult(0)
                          .getType()
                          .dyn_cast<hecate::ckks::PolyTypeInterface>())
          if (pt.getLevel() + 1u > 0u && pt.getLevel() + 1u <= chainMax)
            m = pt.getLevel() + 1u;
      level_weight[m] += m + 1;                          // limb-proofs at this level
    });

    std::vector<::vfhe::MaintKeyFamily> famv;
    famv.reserve(families.size());
    for (const auto &kv : families) famv.push_back(kv.second);

    // THE CHOICE. How many rungs are worth having, and where they go.
    const ::vfhe::MaintChoice choice =
        ::vfhe::maint_choose_caps(level_weight, famv, cost);
    std::vector<std::uint32_t> caps = choice.caps;
    if (caps.empty())   // no key-switch ops: fall back to the chain-wide blueprint
      caps = ::vfhe::maintenance_key_caps(chainMax, 1);
    if (caps.empty()) return;
    const std::uint32_t K = static_cast<std::uint32_t>(caps.size());
    numLadderRungs += K;
    // Publish the chosen ladder. A program-aware ladder cannot be re-derived from the
    // catalog, so make_crs_id and build_crs_plan (later in THIS process, via EmitHEVM)
    // and the PROVER (a separate process, via this env var) all have to be told. The
    // caps are also written into the plan JSON so a harness can forward them.
    {
      std::string spec;
      for (std::size_t i = 0; i < caps.size(); ++i)
        spec += (i ? "," : "") + std::to_string(caps[i]);
      ::setenv("HECATE_VFHE_MAINT_CAPS", spec.c_str(), 1);
    }

    // Per-cap tallies for the plan: how many limb-proofs land in each bucket, and
    // what they would have cost under the single top-of-chain blueprint.
    std::map<std::uint32_t, std::uint64_t> proofs_at_cap;
    std::map<std::string, std::uint64_t> key_uses;  // crs_id -> limb-proofs
    std::uint64_t work_bucketed = 0, work_single = 0;
    const std::uint64_t top = caps.back();

    func.walk([&](MarkOp mark) {
      const std::string kind = mark.getOpKind().str();
      if (!::vfhe::op_is_blueprint_bucketed(kind)) return;

      // WHICH LIMB COUNT. mark.getModCount() is deliberately an UPPER BOUND:
      // MarkVFHETraces clamps it to the chain top and over-emits limbs, and the
      // runtime skips limb_index >= the ciphertext's real limb count. So the bucket
      // that actually fires is decided at prove time. What the compiler does know is
      // the ciphertext type on the op the mark traces, so use ITS level as the
      // predicted limb count and fall back to the mark's bound when there is none.
      // The prediction is a schedule hint; the CRS plan carries the whole reachable
      // ladder (build_crs_plan), so being wrong costs nothing but an unused key.
      const std::uint32_t bound = static_cast<std::uint32_t>(mark.getModCount());
      std::uint32_t predicted = bound;
      mlir::Operation *def = mark.getTracedValue().getDefiningOp();
      if (def && def->getNumResults() == 1)
        if (auto pt = def->getResult(0)
                          .getType()
                          .dyn_cast<hecate::ckks::PolyTypeInterface>())
          predicted = pt.getLevel() + 1u;
      if (predicted == 0u || predicted > chainMax) predicted = bound;
      // The op's own bucket, before any per-limb floor (see the op stamp below).
      const std::uint32_t opCap = ::vfhe::maintenance_cap_for(predicted, caps);

      const std::string tk = mark.getTopologyKey().str();
      const std::string slot = ::vfhe::crs_field_slot_from_topology_key(tk);
      if (slot.empty()) return;
      // REACHABILITY. MarkVFHETraces emits one mark per limb up to the BOUND, so an
      // op whose ciphertext really carries 3 limbs still has marks at limbs 3..5 —
      // marks the runtime will skip. A Q-factor mark at limb li only ever fires at
      // mod_count > li, so predicting a bucket below li+1 would name a key that
      // cannot be reached (and that build_crs_plan prunes from the ladder for
      // exactly this reason). Raise the prediction to the limb's own floor so the
      // stamp always names a key the plan contains. A P-factor mark carries a limb
      // token above mod_count by construction and is reachable at every rung.
      const bool p_factor = slot[0] == 'P';
      if (!p_factor) {
        const std::size_t lp = tk.find("_LIMB_");
        if (lp != std::string::npos) {
          const std::uint32_t li = static_cast<std::uint32_t>(
              std::strtoul(tk.c_str() + lp + 6, nullptr, 10));
          if (predicted < li + 1u) predicted = li + 1u;
        }
      }
      const std::uint32_t cap = ::vfhe::maintenance_cap_for(predicted, caps);
      const std::string variant =
          kind == "rotate" ? ::vfhe::crs_rotate_variant_from_topology_key(tk)
                           : std::string();
      const std::string crsId = ::vfhe::make_crs_id(
          kind, slot, predicted, ::vfhe::kCrsGadgetVersion, variant);

      // Per-LIMB assignment lives on the mark: one key-switch op spans one key per
      // limb (each limb is a different prime field), so a single crs_id on the op
      // would be meaningless — whichever limb was walked last.
      mark->setAttr("vfhe.maint_cap",
                    builder.getI64IntegerAttr(static_cast<std::int64_t>(cap)));
      mark->setAttr("vfhe.maint_crs_id", builder.getStringAttr(crsId));
      // The op itself gets the ONE number that is well-defined for it: the bucket
      // its OWN ciphertext level falls in — i.e. before the per-limb reachability
      // floor. Taking a max over its marks instead would always report the chain
      // top, since every op carries over-emitted marks up to the top limb.
      if (def)
        def->setAttr(
            "vfhe.maint_cap",
            builder.getI64IntegerAttr(static_cast<std::int64_t>(opCap)));

      proofs_at_cap[cap]++;
      key_uses[crsId]++;
      work_bucketed += static_cast<std::uint64_t>(cap) * cap;
      work_single += top * top;
      ++numOpsAssigned;
    });

    numDistinctKeys += key_uses.size();

    if (planPath.empty()) return;
    std::ofstream of(planPath);
    if (!of) return;
    // Not "num_maintenance_keys": there is no such setting any more. This is the
    // rung count the cost model arrived at for THIS program.
    of << "{\n  \"num_blueprint_rungs\": " << K
       << ",\n  \"chain_blueprint_max\": " << chainMax << ",\n  \"caps\": [";
    for (std::size_t i = 0; i < caps.size(); ++i) {
      of << caps[i];
      if (i + 1 < caps.size()) of << ", ";
    }
    // Board work is O(cap^2) per limb-proof; report both so the win is legible.
    of << "],\n  \"board_work_units\": " << work_bucketed
       << ",\n  \"board_work_units_single_blueprint\": " << work_single;

    // THE MODEL'S AUDIT TRAIL. K is derived, so the plan has to show its work:
    // which levels the program occupies, what the benefit rule allowed, and the
    // cost of every ladder that was considered. T(K) and the residency verdict
    // (`resident_gb` / `admitted`) are reported but are NOT the selector -- eta
    // alone picks K. See MaintenanceCostModel.h.
    of << ",\n  \"cost_model\": {"
       << "\n    \"alpha_gb\": " << cost.alpha_gb
       << ",\n    \"gamma_gb\": " << cost.gamma_gb
       << ",\n    \"knee_L0_sq\": " << choice.knee_sq
       << ",\n    \"residency_gb\": " << cost.residency_gb
       << ",\n    \"reserved_gb\": " << cost.reserved_gb
       << ",\n    \"residency_slack\": " << cost.slack
       << ",\n    \"waste_theta\": " << cost.waste_theta
       << ",\n    \"key_families\": " << famv.size()
       << ",\n    \"m_lo\": " << choice.m_lo
       << ",\n    \"m_hi\": " << choice.m_hi
       << ",\n    \"kstar\": " << choice.kstar
       << ",\n    \"reason\": \"" << ::vfhe::escape_json(choice.reason) << "\""
       << "\n  },\n  \"candidates\": [\n";
    for (std::size_t i = 0; i < choice.candidates.size(); ++i) {
      const auto &c = choice.candidates[i];
      of << "    {\"K\": " << c.K << ", \"caps\": [";
      for (std::size_t j = 0; j < c.caps.size(); ++j)
        of << (j ? ", " : "") << c.caps[j];
      of << "], \"keys\": " << c.num_keys
         << ", \"working_set_gb\": " << c.working_set_gb
         << ", \"resident_gb\": " << c.resident_gb
         << ", \"waste_gb\": " << c.waste_gb
         // K=1 is not a step, so its eta is +inf, which is not valid JSON. null
         // says "no rung was charged here" rather than faking a finite number.
         << ", \"eta\": "
         << (std::isfinite(c.eta) ? std::to_string(c.eta) : std::string("null"))
         << ", \"prove_s\": " << c.prove_s << ", \"load_s\": " << c.load_s
         << ", \"total_s\": " << c.total_s
         << ", \"pays\": " << (c.pays ? "true" : "false")
         << ", \"admitted\": " << (c.admitted ? "true" : "false")
         << ", \"chosen\": " << (c.K == K ? "true" : "false") << "}";
      if (i + 1 < choice.candidates.size()) of << ",";
      of << "\n";
    }
    of << "  ],\n  \"buckets\": [\n";
    bool first = true;
    for (const auto &kv : proofs_at_cap) {
      if (!first) of << ",\n";
      first = false;
      of << "    {\"cap\": " << kv.first << ", \"limb_proofs\": " << kv.second
         << "}";
    }
    of << "\n  ],\n  \"keys\": [\n";
    first = true;
    for (const auto &kv : key_uses) {
      if (!first) of << ",\n";
      first = false;
      of << "    {\"crs_id\": \"" << ::vfhe::escape_json(kv.first)
         << "\", \"limb_proofs\": " << kv.second << "}";
    }
    of << "\n  ]\n}\n";
  }
};

}  // namespace
}  // namespace vfhe
}  // namespace hecate
