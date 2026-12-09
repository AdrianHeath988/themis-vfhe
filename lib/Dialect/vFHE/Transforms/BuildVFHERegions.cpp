// BuildVFHERegions — vFHE region-builder pass.
//
// Runs after mark-vfhe-traces (needs ciphertext level info + the pointwise op
// structure). It (1) rebuilds the Atapoor §3.1 maximal-pointwise-region partition
// via vfhe::build_regions, (2) ranks distinct region SHAPES by reuse multiplicity,
// (3) admits shapes as dedicated region CRS keys, and (4) folds any remaining
// proved op into one universal superset key.
//
// Admission is currently UNBOUNDED -- the per-GPU `vram` budget that used to gate
// it has been removed (see step 6) -- so in practice (3) admits every distinct
// region shape and (4) never fires. The admission greedy is retained as the seat
// for the residency-based rule that replaces it.
//
// See include/vfhe/RegionPlan.h for the emitted plan and the limiting behavior.

#include "hecate/Dialect/CKKS/IR/PolyTypeInterface.h"
#include "hecate/Dialect/vFHE/IR/vFHEOps.h"
#include "hecate/Dialect/vFHE/Transforms/Passes.h"
#include "vfhe/CrsSizeModel.h"
#include "vfhe/LayerPartition.h"
#include "vfhe/RegionGroupCostModel.h"
#include "vfhe/RegionPlan.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hecate {
namespace vfhe {

#define GEN_PASS_DEF_BUILDVFHEREGIONS
#include "hecate/Dialect/vFHE/Transforms/Passes.h.inc"

namespace {

// Map a CKKS op name to the proved pointwise op_kind string, or "" if the op is
// not a proved region member (copy/upscale are structural members but carry no
// proof board; maintenance/bootstrap ops are never members).
//
// negatec HAS a board (prove_negate / NEG_ topology). That matters beyond just
// proving it: an unproved member sitting between two proved ones is absent from
// the region board, so the wire running through it cannot be aliased and the
// region's intra-region chain silently breaks at that point.
inline std::string proved_kind(llvm::StringRef name) {
  if (name == "ckks.addcc") return "add";
  if (name == "ckks.mulcc") return "mul";
  if (name == "ckks.mulcp") return "mulcp";
  if (name == "ckks.addcp") return "addcp";
  if (name == "ckks.negatec") return "negate";
  return "";
}

inline bool op_kind_to_point(const std::string &k, ::vfhe::PointOp &out) {
  return ::vfhe::point_op_from_kind(k, out);
}

// 64-bit FNV-1a over a string, low 32 bits as 8 hex chars (region shape id).
inline std::string shape_hash(const std::string &s) {
  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  // FULL 64 bits, not the low 32. A region shape id is part of the crs_id, so a
  // collision names two structurally different boards with one key: the prover
  // then builds an R1CS the key was not generated for. That is caught downstream
  // (the realized-R1CS fnv check, and verification failing outright), so it is a
  // liveness hazard rather than a soundness hole -- but at 32 bits it is a
  // birthday collision at ~65k distinct shapes, which a large program can reach,
  // and widening it costs nothing but eight characters of filename.
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx",
                static_cast<unsigned long long>(h));
  return std::string(buf);
}

struct BuildVFHERegionsPass
    : public impl::BuildVFHERegionsBase<BuildVFHERegionsPass> {
  using impl::BuildVFHERegionsBase<BuildVFHERegionsPass>::BuildVFHERegionsBase;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    mlir::OpBuilder builder(&getContext());

    // ---- 1. Index CKKS ops in walk order; build the value->index map. ----
    std::vector<mlir::Operation *> ops;               // op_index -> Operation*
    llvm::DenseMap<mlir::Value, std::uint32_t> val2idx;
    // Collect return-value set for is_returned.
    llvm::DenseSet<mlir::Value> returned;
    func.walk([&](mlir::func::ReturnOp ret) {
      for (mlir::Value v : ret.getOperands()) returned.insert(v);
    });

    func.walk([&](mlir::Operation *op) {
      if (!op->getName().getStringRef().starts_with("ckks.")) return;
      if (op->getNumResults() != 1) return;
      if (!op->getResult(0).getType().dyn_cast<hecate::ckks::PolyTypeInterface>())
        return;
      const std::uint32_t idx = static_cast<std::uint32_t>(ops.size());
      val2idx[op->getResult(0)] = idx;
      ops.push_back(op);
    });
    if (ops.empty()) return;

    // ---- 2. Build OpNodes (mirrors EmitHEVM: skip operand 0 = DPS dst; a data
    //         operand counts only if it is a ciphertext, numPoly > 1). ----
    std::vector<::vfhe::OpNode> nodes;
    nodes.reserve(ops.size());
    for (std::uint32_t i = 0; i < ops.size(); ++i) {
      mlir::Operation *op = ops[i];
      ::vfhe::OpNode node;
      node.op_index = i;
      node.role = ::vfhe::classify_op(op->getName().getStringRef().str());
      if (auto rt =
              op->getResult(0).getType().dyn_cast<hecate::ckks::PolyTypeInterface>())
        if (rt.getNumPoly() > 1)
          node.mod_count = static_cast<std::uint32_t>(rt.getLevel()) + 1u;
      for (unsigned k = 1; k < op->getNumOperands(); ++k) {
        mlir::Value opnd = op->getOperand(k);
        auto pt = opnd.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
        if (!pt || pt.getNumPoly() <= 1) continue;  // ct data operands only
        node.num_ct_operands++;
        auto it = val2idx.find(opnd);
        if (it != val2idx.end()) node.ct_producer_ops.push_back(it->second);
      }
      node.is_returned = returned.contains(op->getResult(0));
      nodes.push_back(std::move(node));
    }

    // ---- 3. Partition into maximal pointwise regions. ----
    std::vector<::vfhe::Region> regions = ::vfhe::build_regions(nodes);

    // ---- 4. Per region: gather proved members + constraints; compute footprint
    //         and a shape signature (for reuse grouping). ----
    using M = ::vfhe::CrsSizeModel;
    const bool q0_big = q0BitWidth >= 30u;

    struct RegionInfo {
      std::uint32_t region_id;
      std::uint32_t mod_count;
      std::vector<std::string> kinds;   // proved member op_kinds, op-order
      std::vector<std::uint32_t> proved_ops;  // op_index of each proved member
      // Intra-region wire map: msrc[j][s] = board position of the member producing
      // proved-member j's ciphertext operand slot s, or -1 when that operand enters
      // the region from outside. Drives gen_board_region's variable aliasing.
      std::vector<std::vector<std::int32_t>> msrc;
      std::uint64_t constraints = 0;    // per-slot
      std::uint64_t footprint = 0;      // summed over mod_count slots
      std::string sig;
    };

    // Per-SLOT ciphertext-operand producers of an op, in operand order (operand 0 is
    // the DPS dst, skipped, exactly as the OpNode build above). Unlike OpNode's
    // ct_producer_ops this keeps external operands as -1 rather than compacting them
    // away, so slot s here is slot s on the board.
    auto ct_srcs_of = [&](std::uint32_t opx) {
      std::vector<std::int64_t> out;
      mlir::Operation *op = ops[opx];
      for (unsigned k = 1; k < op->getNumOperands(); ++k) {
        mlir::Value opnd = op->getOperand(k);
        auto pt = opnd.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
        if (!pt || pt.getNumPoly() <= 1) continue;
        auto it = val2idx.find(opnd);
        out.push_back(it == val2idx.end() ? -1
                                          : static_cast<std::int64_t>(it->second));
      }
      return out;
    };

    // Footprint of a region's board summed across its mod_count slots: slot 0 is
    // the (possibly big) q0, slots 1.. are native 28-bit. The board concatenates
    // per-member sub-boards, so a slot's bytes = Σ member single-op predictions.
    auto region_footprint = [&](std::uint32_t n_add, std::uint32_t n_mul,
                                std::uint32_t n_mulcp, std::uint32_t n_addcp,
                                std::uint32_t n_negate,
                                std::uint32_t mod_count) -> std::uint64_t {
      if (mod_count == 0) mod_count = 1;
      std::uint64_t total = M::region_slot_bytes(q0_big, n_add, n_mul, n_mulcp,
                                                 n_addcp, n_negate);  // slot 0
      const std::uint64_t nat =
          M::region_slot_bytes(false, n_add, n_mul, n_mulcp, n_addcp, n_negate);
      total += static_cast<std::uint64_t>(mod_count - 1) * nat;
      return total;
    };
    auto count_kind = [](const std::vector<std::string> &kinds, const char *k) {
      std::uint32_t n = 0;
      for (const auto &s : kinds) if (s == k) ++n;
      return n;
    };

    std::vector<RegionInfo> infos;
    for (const auto &reg : regions) {
      RegionInfo ri;
      ri.region_id = reg.region_id;
      ri.mod_count = reg.mod_count ? reg.mod_count : 1u;
      for (std::uint32_t m : reg.members) {
        std::string k = proved_kind(ops[m]->getName().getStringRef());
        if (k.empty()) continue;  // unproved structural member (negate/copy/...)
        ::vfhe::PointOp po;
        if (!op_kind_to_point(k, po)) continue;
        ri.kinds.push_back(k);
        ri.proved_ops.push_back(m);
        ri.constraints += M::op_constraints(po);
      }
      if (ri.proved_ops.empty()) continue;  // no proved op -> nothing to key
      // Intra-region wires: an operand is internal iff its producer is another
      // PROVED member of this same region. A "mul" (ckks.mulcc tensor product) is
      // excluded as a producer -- its result is degree 2 and cannot feed a degree-1
      // operand, which is why LayerPartition treats it as non-propagating.
      {
        std::unordered_map<std::uint32_t, std::int32_t> op2member;
        for (std::size_t j = 0; j < ri.proved_ops.size(); ++j)
          if (ri.kinds[j] != "mul")
            op2member[ri.proved_ops[j]] = static_cast<std::int32_t>(j);
        for (std::size_t j = 0; j < ri.proved_ops.size(); ++j) {
          std::vector<std::int32_t> row;
          for (std::int64_t s : ct_srcs_of(ri.proved_ops[j])) {
            auto it = s < 0 ? op2member.end()
                            : op2member.find(static_cast<std::uint32_t>(s));
            // Only a STRICTLY earlier member can be aliased (board fill order).
            row.push_back(it != op2member.end() &&
                                  it->second < static_cast<std::int32_t>(j)
                              ? it->second
                              : -1);
          }
          ri.msrc.push_back(std::move(row));
        }
      }
      ri.footprint = region_footprint(
          count_kind(ri.kinds, "add"), count_kind(ri.kinds, "mul"),
          count_kind(ri.kinds, "mulcp"), count_kind(ri.kinds, "addcp"),
          count_kind(ri.kinds, "negate"), ri.mod_count);
      // Shape signature: ordered member kinds + arity of region I/O.
      std::string sig;
      for (const auto &k : ri.kinds) sig += k + ",";
      sig += "|m" + std::to_string(ri.proved_ops.size());
      sig += "|i" + std::to_string(reg.input_src_ops.size());
      sig += "|o" + std::to_string(reg.output_ops.size());
      sig += "|L" + std::to_string(ri.mod_count);
      ri.sig = sig;
      infos.push_back(std::move(ri));
    }

    // ---- 5. Enumerate SUB-REGION candidate shapes (every suffix of every region).
    //
    // A region proves as a contiguous head-to-tail chain of members. Any SUFFIX of
    // that chain is itself a valid, smaller region: its one extra input is the wire
    // cut from the dropped prefix, and that prefix op is proved by the universal key
    // (which commits exactly the wire the suffix then consumes -- the same op->op
    // hand-off universal already does). The region board depends ONLY on the ordered
    // member kinds (gen_board_region), so suffixes with an identical kind sequence in
    // DIFFERENT regions share ONE CRS key. That lets a common tail be keyed once even
    // when the leading op differs per region: the shared tail becomes a sub-region
    // key (multiplicity = #regions), the differing heads fall to universal. start==0
    // is the full region -- the prior all-or-nothing behavior as a special case.
    //
    // The shape signature is deliberately LEVEL-INDEPENDENT: it does NOT encode the
    // region's mod_count. A region's board is built per prime-slot and each slot's
    // board depends only on the member kinds -- it is a blueprint, identical whether
    // the ciphertext is at level 3 or level 5. The physical CRS key is addressed by
    // (crs_id, slot) with no mod_count (see gen_crs_region: g_current_crs_id =
    // crs_id + "__" + slot), and a lower-level region's prime set is a subset of a
    // higher-level one's, so the SAME per-slot keys serve both. Including mod_count in
    // the key identity therefore only split otherwise-identical keys apart -- the very
    // cross-level reuse regions exist to capture (e.g. the repeated [.,mul] tail down a
    // multiplicative chain, each region one level lower). We size the shared key for
    // the LARGEST mod_count among its instances (superset of slots); smaller instances
    // reuse the subset they need.
    //
    // The signature ALSO encodes the intra-region wire map, because that map is part
    // of the R1CS: aliasing an operand onto its producer's result removes variables,
    // so two shapes with identical kinds but different dataflow are different boards
    // and must not share a key. The encoding is the same one the runtime parses out
    // of the topology key (pbgen::parse_region_spec): "<kind>[:<src>(.<src>)*]" with
    // src = "x" for external. A member with no internal operand emits the bare kind,
    // so an edge-free shape keeps its historical signature -- and therefore its
    // already-baked CRS key.
    auto member_token = [](const std::string &kind,
                           const std::vector<std::int32_t> &row) -> std::string {
      bool any = false;
      for (std::int32_t s : row) any |= (s >= 0);
      if (!any) return kind;
      std::string t = kind + ":";
      for (std::size_t i = 0; i < row.size(); ++i) {
        if (i) t += '.';
        t += row[i] < 0 ? std::string("x") : std::to_string(row[i]);
      }
      return t;
    };
    // A suffix starting at `start` renumbers members to 0-based; any source in the
    // dropped prefix becomes external (that wire is now a region input, proved by
    // the universal head key exactly as before).
    auto rebase_srcs = [](const std::vector<std::vector<std::int32_t>> &msrc,
                          std::uint32_t start) {
      std::vector<std::vector<std::int32_t>> out;
      for (std::size_t j = start; j < msrc.size(); ++j) {
        std::vector<std::int32_t> row;
        for (std::int32_t s : msrc[j])
          row.push_back(s >= static_cast<std::int32_t>(start)
                            ? s - static_cast<std::int32_t>(start)
                            : -1);
        out.push_back(std::move(row));
      }
      return out;
    };
    auto shape_sig = [&](const std::vector<std::string> &kinds,
                         const std::vector<std::vector<std::int32_t>> &srcs)
        -> std::string {
      std::string s;
      for (std::size_t i = 0; i < kinds.size(); ++i) {
        s += member_token(kinds[i], i < srcs.size() ? srcs[i]
                                                    : std::vector<std::int32_t>());
        s += ',';
      }
      s += "|m" + std::to_string(kinds.size());
      return s;
    };
    // PER-LIMB footprint of a shape: the bytes of ONE prime-slot's board, NOT the sum
    // over the chain. A region proof runs one limb per job and a device holds only the
    // per-limb slice of a key, never all its slots at once, so this is the figure any
    // per-device admission rule has to weigh. (Summing over mod_count overcounted peak
    // device memory by ~the limb count.) We take the largest slot,
    // region_slot_bytes(q0_big, ...) (slot 0 is the big-q0 slot when the chain has one,
    // else native), so the key fits everywhere including q0's. This is
    // mod_count-independent -- consistent with the level-independent key identity.
    //
    // NOTE that a HOST-RESIDENCY rule wants the other figure: the host pages through
    // every slot of a key, so its cost is this summed over the chain (region_footprint,
    // above). The two are not interchangeable, which is why the residency model owes
    // its own accounting rather than reusing this number.
    auto shape_cost = [&](const std::vector<std::string> &kinds,
                          std::uint64_t &constraints) -> std::uint64_t {
      std::uint32_t na = 0, nm = 0, nmcp = 0, nacp = 0, nneg = 0;
      constraints = 0;
      for (const auto &k : kinds) {
        ::vfhe::PointOp po;
        if (op_kind_to_point(k, po)) constraints += M::op_constraints(po);
        if (k == "add") ++na;
        else if (k == "mul") ++nm;
        else if (k == "mulcp") ++nmcp;
        else if (k == "addcp") ++nacp;
        else if (k == "negate") ++nneg;
      }
      // one slot (per limb)
      return M::region_slot_bytes(q0_big, na, nm, nmcp, nacp, nneg);
    };

    struct SubShape {
      std::string sig, crs_id;
      std::vector<std::string> kinds;
      // Sub-region-rebased wire map; emitted with the kinds so the keygen tool
      // rebuilds the SAME _K_ token the prover will send.
      std::vector<std::vector<std::int32_t>> srcs;
      std::uint32_t num_members = 0, mod_count = 0;
      std::uint64_t footprint = 0, constraints = 0;
      std::uint32_t min_op = UINT32_MAX;
      bool has_full = false;  // some occurrence is a whole region (start==0)
      // (region index in `infos`, suffix start in proved-member space).
      std::vector<std::pair<std::uint32_t, std::uint32_t>> occ;
    };
    std::unordered_map<std::string, std::uint32_t> sig2sub;
    std::vector<SubShape> subs;
    for (std::uint32_t r = 0; r < infos.size(); ++r) {
      const RegionInfo &ri = infos[r];
      const std::uint32_t K = static_cast<std::uint32_t>(ri.kinds.size());
      for (std::uint32_t start = 0; start < K; ++start) {
        std::vector<std::string> kinds(ri.kinds.begin() + start, ri.kinds.end());
        const std::vector<std::vector<std::int32_t>> ssrc =
            rebase_srcs(ri.msrc, start);
        const std::string sig = shape_sig(kinds, ssrc);
        auto it = sig2sub.find(sig);
        if (it == sig2sub.end()) {
          SubShape s;
          s.sig = sig;
          s.crs_id = "region_" + shape_hash(sig);
          s.kinds = kinds;
          s.srcs = ssrc;
          s.num_members = K - start;
          s.mod_count = ri.mod_count;
          s.footprint = shape_cost(kinds, s.constraints);  // per limb (mod_count-free)
          sig2sub[sig] = static_cast<std::uint32_t>(subs.size());
          subs.push_back(std::move(s));
          it = sig2sub.find(sig);
        }
        SubShape &s = subs[it->second];
        // Level-independent key shared across instances at different levels. The
        // per-limb footprint is the same at every level, so only the reported span
        // (mod_count = #limbs) tracks the largest instance; the size does not change.
        s.mod_count = std::max(s.mod_count, ri.mod_count);
        s.occ.emplace_back(r, start);
        s.has_full |= (start == 0);
        s.min_op = std::min(s.min_op, ri.proved_ops[start]);
      }
    }
    // Prune candidates that can never help: a proper suffix (start>0) used by only
    // ONE region would just fragment that region (universal head + tail key) for no
    // reuse -- strictly worse than admitting its whole region. Keep a shape iff it is
    // a whole region for someone (the baseline) OR it is shared by >=2 regions (real
    // factoring). This is what keeps a lone region from being needlessly split.
    std::vector<char> keep(subs.size(), 0);
    for (std::uint32_t si = 0; si < subs.size(); ++si)
      keep[si] = subs[si].has_full || subs[si].occ.size() >= 2;

    // ADMISSION IS UNBOUNDED. There was a per-GPU `vram` budget here that admitted
    // shapes until their predicted footprint filled it. It is gone, and its removal
    // is a no-op rather than a policy change: the sweep that tuned it
    // (region_benchmark.py, since deleted) concluded that maximal alpha always won,
    // and the budget it settled on -- 1 TB against ~0.5 GB keys -- would not have
    // bound until ~1700 distinct shapes. It was never the constraint.
    //
    // The resource that DOES bind is host residency and the CRS load time it buys,
    // which is a different quantity from per-GPU VRAM (a GPU holds one limb's slice;
    // the host holds every key it must page through) and wants a different admission
    // rule -- the marginal-waste model, which merges shapes into shared boards rather
    // than dropping them onto `universal`. The greedy below is left intact as the
    // seat for that rule. Under an unbounded budget it always reaches full coverage,
    // so it now reduces to one key per distinct region shape, `universal` is never
    // emitted, and the sub-region suffix candidates are admitted only to be
    // superseded by the whole regions that contain them.
    const bool unbounded = true;
    const std::uint64_t budget = UINT64_MAX;

    // ---- 6. Coverage-maximizing greedy admission (the exploratory VRAM-budget model,
    // generalized to sub-regions). Each region carries a `cut`: proved-member index
    // where [0,cut) fall to universal and [cut,K) are covered by one admitted key that
    // starts at index cut. Repeatedly admit the candidate that upgrades the most ops
    // still on universal per ADDED byte, budget permitting; reusing an already-admitted
    // key for another region's tail is free and taken first.
    //
    // This single ranking naturally does the right thing at both ends of the budget: a
    // shared tail (high multiplicity => many ops upgraded for one key) is the densest
    // candidate, so under memory pressure the common end-of-region is keyed ONCE and the
    // differing heads fall to universal -- the tail-sharing win, since the terminal
    // multiply that dominates a region's footprint is then paid for once across all the
    // regions that share it. When the budget is ample, a region's WHOLE shape is also
    // admitted (its low-density head coverage still fits) and SUPERSEDES the tail (a
    // smaller cut wins), so an unpressured circuit collapses back to clean whole regions
    // with nothing on universal. Keys left unused after supersession are not emitted.
    // The universal fallback key is mandatory the instant ANY op is left uncovered,
    // and it occupies its own per-limb slot on the GPU -- so it must be charged against
    // the SAME per-GPU budget as the region keys. We reserve its slot only WHEN it is
    // actually needed: admit region keys against the full budget first; if that still
    // leaves an op on universal, re-admit within (budget - one universal slot) so the
    // region keys and the universal key fit together. A run that achieves full coverage
    // needs no universal and no reservation. (universal_slot is the per-limb superset
    // board {add,mul,mulcp,addcp}.)
    const std::uint64_t universal_slot = M::universal_key_bytes(q0_big);

    std::vector<std::uint32_t> cut(infos.size());
    std::vector<int> assigned(infos.size(), -1);  // index into subs, or -1
    std::uint64_t cumulative = 0;
    std::vector<char> admitted(subs.size(), 0);

    // `wholes_only` restricts admission to full-region shapes (each region covered by
    // its own start==0 shape). The density greedy alone is myopic: it may grab a dense
    // shared TAIL first and then be unable to afford the whole-region keys that would
    // have given full coverage within the same budget. So we run BOTH strategies and
    // keep the better -- see the best-of-two selection below.
    auto run_greedy = [&](std::uint64_t bud, bool wholes_only) {
      for (std::uint32_t r = 0; r < infos.size(); ++r)
        cut[r] = static_cast<std::uint32_t>(infos[r].kinds.size());
      std::fill(assigned.begin(), assigned.end(), -1);
      std::fill(admitted.begin(), admitted.end(), static_cast<char>(0));
      cumulative = 0;
      while (true) {
        int best = -1;
        bool b_free = false;
        std::uint64_t b_cov = 0, b_foot = 1;
        std::uint32_t b_min = UINT32_MAX;
        const std::string *b_sig = nullptr;
        for (std::uint32_t si = 0; si < subs.size(); ++si) {
          if (wholes_only ? !subs[si].has_full : !keep[si]) continue;
          const SubShape &s = subs[si];
          std::uint64_t covered = 0;  // extra proved ops this shape would upgrade
          for (const auto &pr : s.occ) {
            if (wholes_only && pr.second != 0) continue;  // cover only via the whole
            if (pr.second < cut[pr.first]) covered += (cut[pr.first] - pr.second);
          }
          if (covered == 0) continue;
          const bool free = admitted[si] != 0;  // already keyed => reuse is free
          if (!free && !unbounded && cumulative + s.footprint > bud) continue;
          const std::uint64_t f = free ? 1 : (s.footprint ? s.footprint : 1);
          bool better;
          if (best < 0) better = true;
          else if (free != b_free) better = free;  // free upgrades first
          else {
            // density covered/f vs b_cov/b_foot; then more coverage, cheaper, earlier,
            // sig -- a total, deterministic order (no float; cross-multiply in 128-bit).
            const unsigned __int128 lhs = (unsigned __int128)covered * b_foot;
            const unsigned __int128 rhs = (unsigned __int128)b_cov * f;
            if (lhs != rhs) better = lhs > rhs;
            else if (covered != b_cov) better = covered > b_cov;
            else if (f != b_foot) better = f < b_foot;
            else if (s.min_op != b_min) better = s.min_op < b_min;
            else better = s.sig < *b_sig;
          }
          if (better) {
            best = si; b_free = free; b_cov = covered; b_foot = f;
            b_min = s.min_op; b_sig = &s.sig;
          }
        }
        if (best < 0) break;
        if (!admitted[best]) {
          admitted[best] = 1;
          cumulative += subs[best].footprint;
        }
        for (const auto &pr : subs[best].occ) {
          if (wholes_only && pr.second != 0) continue;
          if (pr.second < cut[pr.first]) {
            cut[pr.first] = pr.second;
            assigned[pr.first] = best;
          }
        }
      }
    };
    auto has_fallback = [&]() {
      for (std::uint32_t r = 0; r < infos.size(); ++r)
        if (cut[r] > 0) return true;  // ops [0,cut) fall to universal
      return false;
    };
    // Admit with a strategy, then charge the mandatory universal slot if anything fell
    // back and re-admit region keys in what's left, so region keys + universal fit the
    // per-GPU budget together.
    auto admit = [&](bool wholes_only) {
      run_greedy(budget, wholes_only);
      if (!unbounded && has_fallback())
        run_greedy(budget > universal_slot ? budget - universal_slot : 0, wholes_only);
    };
    auto region_ops = [&]() {
      std::uint64_t n = 0;
      for (std::uint32_t r = 0; r < infos.size(); ++r)
        n += static_cast<std::uint32_t>(infos[r].kinds.size()) - cut[r];
      return n;
    };

    // Best of two: the sub-region density plan vs the whole-region plan. Keep whichever
    // covers more ops with region keys (fewer on universal); tie-break the cheaper one.
    admit(/*wholes_only=*/false);
    const std::uint64_t cov_density = region_ops();
    const std::uint64_t cum_density = cumulative;
    std::vector<std::uint32_t> cut_density = cut;
    std::vector<int> assigned_density = assigned;
    std::vector<char> admitted_density = admitted;

    admit(/*wholes_only=*/true);
    const std::uint64_t cov_wholes = region_ops();
    const bool keep_density =
        cov_density > cov_wholes ||
        (cov_density == cov_wholes && cum_density <= cumulative);
    if (keep_density) {
      cut = std::move(cut_density);
      assigned = std::move(assigned_density);
      admitted = std::move(admitted_density);
      cumulative = cum_density;
    }

    // ---- 7. Assign ops + build the plan. ----
    ::vfhe::RegionPlan plan;
    plan.num_regions = static_cast<std::uint32_t>(infos.size());
    {  // distinct FULL-region shapes (reporting continuity with the old plan).
      std::unordered_set<std::string> full;
      for (const auto &ri : infos) full.insert(shape_sig(ri.kinds, ri.msrc));
      plan.num_distinct_shapes = static_cast<std::uint32_t>(full.size());
    }

    bool universal_used = false;
    std::uint32_t ops_region = 0, ops_universal = 0, admitted_shapes = 0;
    std::uint32_t universal_mod_count = ::vfhe::ActiveConfig::kQChainLength + 1u;

    // Emit one key per shape that is ACTUALLY used by some region after the greedy
    // (a shape admitted then superseded for all its regions by a deeper cut is not
    // emitted; its footprint was reserved conservatively during admission). Report
    // multiplicity as the number of regions genuinely bound to the key.
    std::unordered_map<std::string, std::uint32_t> used_mult;
    for (std::uint32_t r = 0; r < infos.size(); ++r)
      if (assigned[r] >= 0) used_mult[subs[assigned[r]].sig]++;
    std::vector<std::uint32_t> emit;
    for (std::uint32_t si = 0; si < subs.size(); ++si)
      if (admitted[si] && used_mult.count(subs[si].sig)) emit.push_back(si);
    std::sort(emit.begin(), emit.end(), [&](std::uint32_t a, std::uint32_t b) {
      return subs[a].min_op < subs[b].min_op;
    });

    // ---- 6b. GROUP shapes that are cheaper sharing one board than owning two.
    //
    // A region key's board is a concatenation of per-member sub-boards, so the
    // boards of SEVERAL shapes concatenate just as well: an instance of shape s
    // fills its own segment and ZERO-FILLS the others (0=0+0 / 0=0*0 satisfy their
    // own constraints). One key then serves every shape in the group, paying the
    // per-key FIXED overhead once instead of once each.
    //
    // This is NOT the universal key. Universal proves ONE OP per board, so every
    // intra-region hand-off becomes a boundary port and a chain edge. Here each
    // instance keeps its whole region on one board with its internal wires still
    // ALIASED inside its own segment -- same regions, same aliasing, same chaining,
    // just fewer keys. The dead segments contribute ports that bind nothing.
    //
    // What it costs is prover work: every instance carries the other shapes'
    // constraint bytes as zero padding. That is exactly the trade the key-switch
    // blueprint ladder makes in the level dimension, so it is priced with the same
    // marginal-waste rule (vfhe::region_group_choose, RegionGroupCostModel.h) and
    // the same theta. Merging only wins when a shape's padding is paid FEW times,
    // so in practice this fires on the long tail of rare shapes and leaves hot ones
    // alone -- and on a program of only hot shapes it groups nothing at all, which
    // is the correct answer rather than a failure.
    ::vfhe::RegionGroupParams gparams = ::vfhe::RegionGroupParams::from_catalog();
    gparams.q0_big = q0_big;
    if (regionTheta > 0.0) gparams.waste_theta = regionTheta;
    if (forceG != 0u) gparams.force_g = forceG;

    std::vector<::vfhe::RegionShapeCost> gshapes;
    gshapes.reserve(emit.size());
    for (std::uint32_t si : emit)
      gshapes.push_back({subs[si].constraints, used_mult[subs[si].sig],
                         subs[si].mod_count ? subs[si].mod_count : 1u});
    const ::vfhe::RegionGroupChoice gchoice =
        ::vfhe::region_group_choose(gshapes, gparams);

    // Shift a member's intra-shape source map onto the GROUP board: a shape placed
    // at segment offset `off` has its member j at board position off+j, so every
    // internal source shifts by off. External operands (-1) stay external. This is
    // what parse_region_spec reads back, and it reads ABSOLUTE board positions.
    auto offset_srcs = [](const std::vector<std::int32_t> &row, std::uint32_t off) {
      std::vector<std::int32_t> out;
      out.reserve(row.size());
      for (std::int32_t s : row)
        out.push_back(s < 0 ? s : s + static_cast<std::int32_t>(off));
      return out;
    };

    // Per group: the member tokens of the whole concatenated board, and per shape
    // its segment offset into it.
    struct GroupKey {
      std::vector<std::string> tokens;   // the full board, in order
      std::vector<std::uint32_t> shapes; // emit-indices, in board order
      std::string crs_id;
      std::uint32_t mod_count = 0;       // superset of member spans
      std::uint64_t constraints = 0;
      std::uint32_t instances = 0;
    };
    std::vector<GroupKey> groups(gchoice.G);
    std::vector<std::uint32_t> shape_offset(emit.size(), 0);
    std::vector<std::uint32_t> shape_group(emit.size(), 0);
    for (std::uint32_t k = 0; k < emit.size(); ++k) {
      const std::uint32_t gi =
          k < gchoice.assignment.size() ? gchoice.assignment[k] : k;
      GroupKey &g = groups[gi];
      const SubShape &s = subs[emit[k]];
      shape_group[k] = gi;
      shape_offset[k] = static_cast<std::uint32_t>(g.tokens.size());
      for (std::size_t mi = 0; mi < s.kinds.size(); ++mi)
        g.tokens.push_back(member_token(
            s.kinds[mi], offset_srcs(mi < s.srcs.size()
                                         ? s.srcs[mi]
                                         : std::vector<std::int32_t>(),
                                     shape_offset[k])));
      g.shapes.push_back(k);
      g.mod_count = std::max(g.mod_count, s.mod_count);
      g.constraints += s.constraints;
      g.instances += used_mult[s.sig];
    }
    // CRS-CACHE CONTINUITY. A group of ONE shape is the pre-grouping board, so it
    // must keep the pre-grouping crs_id -- which hashes the shape SIGNATURE, not the
    // token list. Deriving every id from the joined tokens instead would silently
    // remint every single-shape key and invalidate the whole baked CRS store on a
    // run that merged nothing at all. Only a genuinely merged board is a new board
    // and earns a new id, and that one hashes the dash-joined token list: exactly
    // the _K_ token the prover assembles, so the two agree by construction.
    for (auto &g : groups) {
      if (g.shapes.size() == 1) {
        g.crs_id = subs[emit[g.shapes[0]]].crs_id;
        continue;
      }
      std::string joined;
      for (std::size_t i = 0; i < g.tokens.size(); ++i)
        joined += (i ? "-" : "") + g.tokens[i];
      g.crs_id = "region_" + shape_hash(joined);
    }

    std::uint64_t admitted_footprint = 0;
    for (std::uint32_t gi = 0; gi < groups.size(); ++gi) {
      const GroupKey &g = groups[gi];
      if (g.tokens.empty()) continue;
      admitted_shapes++;
      // Per-limb footprint of the CONCATENATED board (the group's constraints).
      const std::uint64_t gfoot = M::key_bytes(q0_big, g.constraints);
      admitted_footprint += gfoot;
      ::vfhe::RegionKey key;
      key.crs_id = g.crs_id;
      key.kind = "region";
      // Member TOKENS ("<kind>" or "<kind>:<src>"), not bare kinds: the keygen tool
      // dash-joins these into the _K_ token, which must match what the runtime
      // assembles from the per-member rgn_src records or the pre-baked key would be
      // for a differently-aliased board.
      key.member_op_kinds = g.tokens;
      key.multiplicity = g.instances;
      key.num_shapes = static_cast<std::uint32_t>(g.shapes.size());
      key.num_members = static_cast<std::uint32_t>(g.tokens.size());
      key.mod_count = g.mod_count;
      key.q0_big = q0_big;
      key.total_constraints = g.constraints;
      key.predicted_bytes = gfoot;
      plan.keys.push_back(std::move(key));
    }
    // What the grouping decided, so the trade is auditable from the plan rather
    // than inferred from the key count.
    plan.group_count = gchoice.G;
    plan.group_waste_bytes = static_cast<std::uint64_t>(gchoice.waste_bytes);
    plan.group_resident_bytes = static_cast<std::uint64_t>(gchoice.resident_bytes);
    plan.group_resident_bytes_ungrouped =
        static_cast<std::uint64_t>(gchoice.resident_bytes_ungrouped);
    plan.group_theta = gparams.waste_theta;
    plan.group_reason = gchoice.reason;
    numRegionKeys += gchoice.G;
    numShapesGrouped +=
        static_cast<unsigned>(emit.size()) - std::min<unsigned>(
            static_cast<unsigned>(emit.size()), gchoice.G);

    // shape sig -> (group crs_id, segment offset on the group board), so the
    // per-op stamping below can place each region's members at their ABSOLUTE
    // board positions.
    std::unordered_map<std::string, std::pair<std::string, std::uint32_t>> sig2group;
    for (std::uint32_t k = 0; k < emit.size(); ++k)
      sig2group[subs[emit[k]].sig] = {groups[shape_group[k]].crs_id,
                                      shape_offset[k]};

    // Assign proved ops: [0,cut) -> universal, [cut,K) -> the region's assigned key
    // (member_index re-based to 0 within the sub-region). Record per-op region info
    // so it can be stamped onto the trace MARKS (which survive downstream passes and
    // are what EmitHEVM reads).
    struct RegionAttr {
      std::string crs_id;
      std::int64_t region_id;
      // ABSOLUTE position on the GROUP board (segment offset + position within the
      // region). ChainVerifier indexes its board-position -> op_index map by this,
      // and add_connect names ports "m<board position>.", so the two must agree.
      std::int32_t member_index;
      // REAL proved members of THIS region instance -- not the board size. The
      // runtime accumulator fires a proof once this many member traces have
      // arrived; counting the padding here would mean waiting for traces that no
      // op will ever produce.
      std::int32_t member_count;
      // This member's ct-operand source list in the wire format parse_region_spec
      // reads ("0.x", "x", ...), with sources given as ABSOLUTE board positions.
      // Empty = every operand external.
      std::string member_src;
      // The whole group board, dash-joined -- exactly the _K_ token the prover must
      // assemble. Carried per member because the runtime builds the topology key
      // from the traces it accumulated, and those cover only ONE segment; without
      // this it could not name the shared key or size the zero-fill.
      std::string group_spec;
      // Board members in total, and where this instance's segment starts. Positions
      // outside [seg_offset, seg_offset + member_count) are the zero-filled
      // segments of the other shapes sharing this key.
      std::int32_t board_members;
      std::int32_t seg_offset;
    };
    llvm::DenseMap<mlir::Operation *, RegionAttr> op_region;
    auto stamp = [&](std::uint32_t opx, const RegionAttr &ra) {
      mlir::Operation *op = ops[opx];
      op_region[op] = ra;
      op->setAttr("vfhe.region_crs_id", builder.getStringAttr(ra.crs_id));
      op->setAttr("vfhe.region_id", builder.getI64IntegerAttr(ra.region_id));
      op->setAttr("vfhe.region_member_index",
                  builder.getI64IntegerAttr(ra.member_index));
      op->setAttr("vfhe.region_member_count",
                  builder.getI64IntegerAttr(ra.member_count));
      op->setAttr("vfhe.region_member_src",
                  builder.getStringAttr(ra.member_src));
      op->setAttr("vfhe.region_group_spec",
                  builder.getStringAttr(ra.group_spec));
      op->setAttr("vfhe.region_board_members",
                  builder.getI64IntegerAttr(ra.board_members));
      op->setAttr("vfhe.region_seg_offset",
                  builder.getI64IntegerAttr(ra.seg_offset));
      plan.assignments.push_back({opx, ra.crs_id});
    };
    for (std::uint32_t r = 0; r < infos.size(); ++r) {
      const RegionInfo &ri = infos[r];
      const std::uint32_t K = static_cast<std::uint32_t>(ri.kinds.size());
      const std::uint32_t c = cut[r];
      // Universal head [0, c).
      for (std::uint32_t j = 0; j < c; ++j) {
        universal_used = true;
        ops_universal++;
        stamp(ri.proved_ops[j],
              RegionAttr{"universal", static_cast<std::int64_t>(ri.region_id),
                         static_cast<std::int32_t>(j),
                         static_cast<std::int32_t>(c), std::string(),
                         std::string(), static_cast<std::int32_t>(c),
                         0});
      }
      // Region/sub-region tail [c, K) under the assigned key, placed at its
      // segment offset on the group board.
      if (assigned[r] >= 0) {
        const auto git = sig2group.find(subs[assigned[r]].sig);
        // A region whose shape was admitted is always in some group; fall back to
        // the shape's own key rather than dropping the assignment if it is not.
        const std::string crs_id =
            git != sig2group.end() ? git->second.first : subs[assigned[r]].crs_id;
        const std::uint32_t off = git != sig2group.end() ? git->second.second : 0u;
        const GroupKey *gk = nullptr;
        for (const auto &g : groups)
          if (g.crs_id == crs_id) { gk = &g; break; }
        std::string gspec;
        if (gk)
          for (std::size_t i = 0; i < gk->tokens.size(); ++i)
            gspec += (i ? "-" : "") + gk->tokens[i];
        const std::int32_t board_members =
            gk ? static_cast<std::int32_t>(gk->tokens.size()) : 0;

        const std::int32_t sublen = static_cast<std::int32_t>(K - c);
        // Same rebasing the signature used, then shifted onto the group board, so
        // the topology key the runtime reassembles matches the key that was hashed.
        const std::vector<std::vector<std::int32_t>> ssrc = rebase_srcs(ri.msrc, c);
        for (std::int32_t mi = 0; mi < sublen; ++mi) {
          ops_region++;
          const std::string tok = member_token(
              ri.kinds[c + mi],
              offset_srcs(static_cast<std::size_t>(mi) < ssrc.size()
                              ? ssrc[mi]
                              : std::vector<std::int32_t>(),
                          off));
          const std::size_t cp = tok.find(':');
          stamp(ri.proved_ops[c + mi],
                RegionAttr{crs_id, static_cast<std::int64_t>(ri.region_id),
                           static_cast<std::int32_t>(off) + mi, sublen,
                           cp == std::string::npos ? std::string()
                                                   : tok.substr(cp + 1),
                           gspec, board_members, static_cast<std::int32_t>(off)});
        }
      }
    }
    // Stamp the SAME region info onto every trace mark of each region-member op, so
    // it reaches the sidecar (EmitHEVM reads marks, not the possibly-rebuilt ckks op).
    func.walk([&](MarkOp mark) {
      mlir::Operation *def = mark.getTracedValue().getDefiningOp();
      if (!def) return;
      auto it = op_region.find(def);
      if (it == op_region.end()) return;
      const RegionAttr &ra = it->second;
      mark->setAttr("vfhe.region_crs_id", builder.getStringAttr(ra.crs_id));
      mark->setAttr("vfhe.region_id", builder.getI64IntegerAttr(ra.region_id));
      mark->setAttr("vfhe.region_member_index",
                    builder.getI64IntegerAttr(ra.member_index));
      mark->setAttr("vfhe.region_member_count",
                    builder.getI64IntegerAttr(ra.member_count));
      mark->setAttr("vfhe.region_member_src",
                    builder.getStringAttr(ra.member_src));
      mark->setAttr("vfhe.region_group_spec",
                    builder.getStringAttr(ra.group_spec));
      mark->setAttr("vfhe.region_board_members",
                    builder.getI64IntegerAttr(ra.board_members));
      mark->setAttr("vfhe.region_seg_offset",
                    builder.getI64IntegerAttr(ra.seg_offset));
    });

    // Universal key (only if some op fell back to it).
    if (universal_used) {
      ::vfhe::RegionKey uk;
      uk.crs_id = "universal";
      uk.kind = "universal";
      uk.member_op_kinds = {"add", "mul", "mulcp", "addcp", "negate"};
      uk.multiplicity = ops_universal;
      uk.num_members = 4;
      uk.mod_count = universal_mod_count;
      uk.q0_big = q0_big;
      uk.total_constraints = 11ull * M::kN;  // (2+5+2+2)N
      // PER-LIMB (per-GPU) footprint: one prime-slot's board, not the chain sum --
      // same per-GPU accounting as the region keys above.
      std::uint64_t ufoot = M::universal_key_bytes(q0_big);
      uk.predicted_bytes = ufoot;
      admitted_footprint += ufoot;
      plan.keys.push_back(std::move(uk));
    }

    plan.num_admitted_shapes = admitted_shapes;
    plan.num_ops_region = ops_region;
    plan.num_ops_universal = ops_universal;
    plan.admitted_footprint_bytes = admitted_footprint;

    if (!planPath.empty()) ::vfhe::write_region_plan(planPath, plan);
  }
};

}  // namespace
}  // namespace vfhe
}  // namespace hecate
