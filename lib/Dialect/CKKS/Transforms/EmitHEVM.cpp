
#include "hecate/Dialect/CKKS/IR/CKKSOps.h"
#include "hecate/Dialect/CKKS/IR/PolyTypeInterface.h"
#include "hecate/Dialect/CKKS/Transforms/Passes.h"
#include "hecate/Dialect/vFHE/IR/vFHEOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <filesystem>
#include <fstream>

#include "hecate/Support/HEVMHeader.h"
#include "vfhe/SidecarPlan.h"
#include "vfhe/CrsPlan.h"
#include "vfhe/LayerPartition.h"

namespace hecate {
namespace ckks {
#define GEN_PASS_DEF_EMITHEVM
#define HELoopOpcode 11
#include "hecate/Dialect/CKKS/Transforms/Passes.h.inc"
#include <map>
#include <vector>
} // namespace ckks
} // namespace hecate

using namespace mlir;

namespace {
/// Pass to bufferize Arith ops.
struct EmitHEVMPass : public hecate::ckks::impl::EmitHEVMBase<EmitHEVMPass> {
  EmitHEVMPass() {}
  EmitHEVMPass(hecate::ckks::EmitHEVMOptions ops) { this->prefix = ops.prefix; }
  std::vector<HEVMLoopOp> loops;
  std::map<int, std::vector<HEVMOperation>> loop_insts;
  vfhe::SidecarPlan sidecar;
  llvm::DenseMap<mlir::Value, std::uint32_t> value_to_op_index;
  // Raw op-to-op dataflow edges collected from the def-use graph during the walk
  // (producer op_index -> consumer op_index, consumer data-operand slot). Filtered
  // to proved endpoints and given a limb_count at write time (see below).
  std::vector<vfhe::ChainEdge> raw_chain_edges;
  // op_index -> the op whose result it passes through unchanged. Only ops
  // MarkVFHETraces proved are identities (a rescale with no prime to drop, a
  // zero-drop modswitch) appear here; see the edge filter for why bridging them is
  // required for an honest run to verify.
  std::unordered_map<std::uint32_t, std::uint32_t> identity_src;
  // Per indexed CKKS op: its role in the C_k/M_k partition + ciphertext-operand
  // producers, gathered during the same walk that builds raw_chain_edges. Feeds
  // vfhe::build_regions to emit the sidecar `regions` array (additive; see
  // LayerPartition.h). One node per HEVMOpInterface op, in stream order.
  std::vector<vfhe::OpNode> op_nodes;

  void runOnOperation() override {
    markAllAnalysesPreserved();
    auto &&func = getOperation();
    HEVMHeader header;
    ConfigBody config_body;
    header.hevm_header_size = sizeof(HEVMHeader);
    header.config_header.arg_length = func.getNumArguments();
    header.config_header.res_length = func.getNumResults();

    config_body.config_body_length = sizeof(ConfigBody);
    SmallVector<uint64_t, 4> config_body_ints;
    std::vector<HEVMOperation> insts;

    int64_t cipher_registers = 0;
    int64_t plain_registers = 0;
    int64_t integer_registers = 0;
    /* int64_t msg_registers = 0; */
    llvm::DenseMap<mlir::Value, int64_t> cipher_register_file;
    llvm::DenseMap<mlir::Value, int64_t> plain_register_file;
    llvm::DenseMap<mlir::Value, int64_t> integer_register_file;
    /* llvm::DenseMap<mlir::Value, int64_t> msg_register_file; */
    for (auto &&arg : func.getArguments()) {
      if (auto tt = arg.getType().dyn_cast<hecate::ckks::PolyTypeInterface>()) {
        if (tt.getNumPoly() == 1) {
          plain_register_file.insert({arg, plain_registers++});
        } else {
          cipher_register_file.insert({arg, cipher_registers++});
        }
      } else if (auto tt = arg.getType().dyn_cast<mlir::IndexType>()) {
        integer_register_file.insert({arg, integer_registers++});
      }
    }

    auto &&bb = func.getBody().getBlocks().front();
    for (auto iter = bb.begin(); iter != bb.end(); ++iter) {
      generateOpsVector(&*iter, insts, cipher_registers, plain_registers,
                        integer_registers, cipher_register_file,
                        plain_register_file, integer_register_file);
    }

    SmallVector<int64_t> ret_dst;
    auto retOp =
        dyn_cast<func::ReturnOp>(func.getBlocks().front().getTerminator());
    for (auto arg : retOp.getOperands()) {
      ret_dst.push_back(cipher_register_file[arg]);
    }

    auto arg_scale_array =
        func->getAttrOfType<DenseI64ArrayAttr>("arg_scale").asArrayRef();
    auto arg_level_array =
        func->getAttrOfType<DenseI64ArrayAttr>("arg_level").asArrayRef();
    auto res_scale_array =
        func->getAttrOfType<DenseI64ArrayAttr>("res_scale").asArrayRef();
    auto res_level_array =
        func->getAttrOfType<DenseI64ArrayAttr>("res_level").asArrayRef();

    config_body.num_operations = insts.size();
    config_body.num_loops = loops.size();
    config_body.num_ctxt_buffer = cipher_registers;
    config_body.num_ptxt_buffer = plain_registers;
    config_body.num_int_buffer = integer_registers;
    config_body.init_level =
        func->getAttrOfType<IntegerAttr>("init_level").getInt();

    config_body_ints.append(arg_scale_array.begin(), arg_scale_array.end());
    config_body_ints.append(arg_level_array.begin(), arg_level_array.end());
    config_body_ints.append(res_scale_array.begin(), res_scale_array.end());
    config_body_ints.append(res_level_array.begin(), res_level_array.end());
    config_body_ints.append(ret_dst.begin(), ret_dst.end());

    config_body.config_body_length +=
        config_body_ints.size() * sizeof(uint64_t);

    std::filesystem::path printpath(prefix.getValue());

    printpath = std::string(printpath) + "." + func.getName().str() + ".hevm";

    std::ofstream of(printpath, std::ios::binary);
    of.write((char *)&header, sizeof(HEVMHeader));
    of.write((char *)&config_body, sizeof(ConfigBody));
    of.write((char *)config_body_ints.data(),
             config_body_ints.size() * sizeof(uint64_t));
    of.write((char *)insts.data(), insts.size() * sizeof(HEVMOperation));
    of.write((char *)loops.data(), loops.size() * sizeof(HEVMLoopOp));
    for (size_t i = 0; i < loops.size(); i++) {
      /* of.write((char *)&loops[i], sizeof(HEVMLoopOp)); */
      of.write((char *)loop_insts[i].data(),
               loop_insts[i].size() * sizeof(HEVMOperation));
    }

    of.close();

    if (!sidecar.entries.empty()) {
      // Keep only edges whose BOTH endpoints are proved (appear in the sidecar);
      // the limbs bound by an edge = the producer's result-limb count (mod_count,
      // identical across all its per-limb TraceEntries). Edges to/from ops that
      // are not marked for proving carry no soundness meaning and are dropped.
      std::unordered_map<std::uint32_t, std::uint32_t> proved_modcount;
      for (const auto &e : sidecar.entries) {
        // A multi-P key-switch row's mod_count is its FACTOR count (L + nP, what
        // its boards are dispatched with), not the ciphertext's limb count; the
        // latter is the shape's _L token. Taking the factor count made the op's
        // outgoing edge bind limbs the result does not have.
        if (e.op_kind.rfind("mpks_", 0) == 0) {
          const auto L = ::vfhe::mp_tokens_from_topology_key(e.topology_key).L;
          if (L != 0 && !proved_modcount.count(e.op_index))
            proved_modcount[e.op_index] = L;
          continue;
        }
        proved_modcount[e.op_index] = e.mod_count;
      }
      // BRIDGE, don't sever, at a statically-known no-op.
      //
      // Dropping an edge because an endpoint is unproved is right for the edge but
      // wrong for the CHAIN when the unproved op is an identity: the producer's
      // result then becomes a `v` net nothing consumes and the consumer's operand an
      // `x` net nothing produces, so both are reported as endpoints the client must
      // pin -- and it cannot, because they are interior values it never sees. An
      // honest run rejects with UNPINNED. Observed on ToyAllOps, where op9 is a
      // rescale with no prime left to drop: the runtime skips it, op8's output and
      // op12's operand are byte-identical, and yet neither could be bound.
      //
      // So walk the producer BACK through identity ops to the last proved one. The
      // consumer is not walked forward: an edge whose consumer is unproved is a
      // hand-off into something with no proof, and it stays dropped.
      //
      // This cannot cause a false ACCEPT. An edge only makes the verifier compare
      // two more values -- they bind (more checking) or conflict (reject). The risk
      // it carries is false REJECTS, which is why `vfhe.identity` is set only where
      // the limb model proves the op is value-preserving.
      auto resolve_producer = [&](std::uint32_t p, bool &ok) {
        // Bounded: identity_src is acyclic (each entry points at an earlier op), but
        // a malformed map must not spin.
        for (unsigned hop = 0; hop <= 64; ++hop) {
          if (proved_modcount.count(p)) { ok = true; return p; }
          auto it = identity_src.find(p);
          if (it == identity_src.end()) break;
          p = it->second;
        }
        ok = false;
        return p;
      };
      sidecar.chain_edges.clear();
      std::size_t bridged = 0;
      for (auto ce : raw_chain_edges) {
        auto cc = proved_modcount.find(ce.consumer_op_index);
        if (cc == proved_modcount.end()) continue;
        bool ok = false;
        const std::uint32_t src = resolve_producer(ce.producer_op_index, ok);
        if (!ok) continue;
        if (src != ce.producer_op_index) ++bridged;
        ce.producer_op_index = src;
        ce.limb_count = proved_modcount[src];
        sidecar.chain_edges.push_back(ce);
      }
      if (bridged)
        llvm::errs() << "[vfhe] bridged " << bridged
                     << " chain edge(s) through statically-known no-op(s)\n";

      // Layer partition (C_k/M_k, §3.1): mark the ops whose result is a function
      // return, run the union-find, then keep only regions with >=1 PROVED member
      // (mirrors the "both endpoints proved" chain-edge filter). A region's
      // authoritative mod_count is taken from a proved member's entry so it matches
      // the CRS-relevant limb count exactly.
      {
        std::unordered_map<std::uint32_t, std::size_t> node_pos;
        for (std::size_t i = 0; i < op_nodes.size(); ++i)
          node_pos[op_nodes[i].op_index] = i;
        for (auto retArg : retOp.getOperands()) {
          auto it = value_to_op_index.find(retArg);
          if (it == value_to_op_index.end()) continue;
          auto np = node_pos.find(it->second);
          if (np != node_pos.end()) op_nodes[np->second].is_returned = true;
        }
        std::vector<vfhe::Region> regions = vfhe::build_regions(op_nodes);
        for (auto &r : regions) {
          // Keep FULL membership (a region is a structural fact independent of
          // per-op mark toggles); drop only regions with no proved member at all,
          // and take mod_count from a proved member so it matches the CRS limb
          // count exactly.
          bool any_proved = false;
          for (std::uint32_t m : r.members) {
            auto pp = proved_modcount.find(m);
            if (pp == proved_modcount.end()) continue;
            any_proved = true;
            r.mod_count = pp->second;  // authoritative CRS limb count
          }
          if (!any_proved) continue;
          sidecar.regions.push_back(std::move(r));
        }
        // Renumber region_id densely after filtering.
        for (std::size_t i = 0; i < sidecar.regions.size(); ++i)
          sidecar.regions[i].region_id = static_cast<std::uint32_t>(i);
      }

      // Dual view, single producer: the deduplicated CRS plan (one entry per
      // distinct constraint system, keyed by compile-time crs_id) is derived
      // from the same sidecar so the two cannot drift. phase-1 (vfhe_crs_gen)
      // reads it as a work-list; phase-2 resolves topology_key -> crs_id -> key.
      vfhe::CrsPlan crs_plan = vfhe::build_crs_plan(sidecar);
      // Post-pass now that each entry's crs_id is known: annotate every sidecar
      // entry with `next_reuse`, the forward reuse distance (in proved ops) of the
      // CRS key it binds to. Must run before write_sidecar so the field lands.
      vfhe::annotate_next_reuse(sidecar, crs_plan);
      vfhe::write_sidecar(std::string(printpath) + ".sidecar.json", sidecar);
      vfhe::write_crs_plan(std::string(printpath) + ".crs_plan.json", crs_plan);
    }
  }

  void
  generateOpsVector(mlir::Operation *op, std::vector<HEVMOperation> &insts,
                    int64_t &cipher_registers, int64_t &plain_registers,
                    int64_t &integer_registers,
                    llvm::DenseMap<mlir::Value, int64_t> &cipher_register_file,
                    llvm::DenseMap<mlir::Value, int64_t> &plain_register_file,
                    llvm::DenseMap<mlir::Value, int64_t> &integer_register_file

  ) {
    if (auto alloc = dyn_cast<mlir::tensor::EmptyOp>(op)) {
      auto tt = alloc.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
      HEVMOperation heops;
      heops.opcode = -1;
      insts.push_back(heops);
      if (tt.getNumPoly() == 1) {
        plain_register_file.insert({alloc, plain_registers++});
      } else {
        cipher_register_file.insert({alloc, cipher_registers++});
      }
    } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      HEVMLoopOp heop;
      std::vector<HEVMOperation> loop_ops;
      heop.config_body.lb = integer_register_file[op->getOperand(0)];
      heop.config_body.ub = integer_register_file[op->getOperand(1)];
      heop.config_body.step = integer_register_file[op->getOperand(2)];
      heop.opcode = HELoopOpcode;
      heop.dst = loops.size();
      insts.push_back(heop);
      loops.push_back(heop);

      SmallVector<Value, 2> initArgs;
      for (auto &&initArg : forOp.getInitArgs()) {
        initArgs.push_back(initArg);
      }

      integer_register_file.insert(
          {forOp.getInductionVar(), integer_registers++});
      for (size_t i = 0; i < forOp.getNumRegionIterArgs(); i++) {
        auto arg = forOp.getRegionIterArg(i);
        auto initArg = initArgs[i];
        auto tt = arg.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
        if (tt.getNumPoly() == 1) {
          plain_register_file.insert({arg, plain_register_file[initArg]});
        } else {
          cipher_register_file.insert({arg, cipher_register_file[initArg]});
        }
      }

      auto &&bb = forOp.getBody();
      for (auto iter = bb->begin(); iter != bb->end(); ++iter) {
        generateOpsVector(&*iter, loop_ops, cipher_registers, plain_registers,
                          integer_registers, cipher_register_file,
                          plain_register_file, integer_register_file);
      }

      auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      for (size_t i = 0; i < yieldOp.getNumOperands(); i++) {
        auto arg = forOp.getRegionIterArg(i);
        auto yielded = yieldOp.getOperand(i);
        auto ret = forOp.getResult(i);
        auto tt = ret.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
        if (tt.getNumPoly() == 1) {
          plain_register_file.insert({ret, plain_register_file[arg]});
          plain_register_file[yielded] = plain_register_file[arg];

        } else {
          cipher_register_file.insert({ret, cipher_register_file[arg]});
          cipher_register_file[yielded] = cipher_register_file[arg];
        }
      }
      loops[heop.dst].config_body.num_operations = loop_ops.size();
      loop_insts[heop.dst] = loop_ops;

    } else if (auto ops = dyn_cast<hecate::ckks::HEVMOpInterface>(op)) {
      HEVMOperation heops = ops.getHEVMOperation(
          plain_register_file, cipher_register_file, integer_register_file);
      if (heops.opcode == 0) {
        plain_register_file.insert({op->getResult(0), heops.dst});
      } else if (heops.opcode < 100) {
        cipher_register_file.insert({op->getResult(0), heops.dst});
      } else if (heops.opcode == 200) {
        cipher_register_file.insert({op->getResult(0), heops.dst});
      } else {
        integer_register_file.insert({op->getResult(0), integer_registers++});
        heops = ops.getHEVMOperation(plain_register_file, cipher_register_file,
                                     integer_register_file);
      }
      const std::uint32_t consumer_idx =
          static_cast<std::uint32_t>(insts.size());
      value_to_op_index[op->getResult(0)] = consumer_idx;
      insts.push_back(heops);
      // Record op-to-op dataflow edges from the SSA def-use graph. Operand 0 is
      // the destination buffer (destination-passing style), not a data dependency
      // -- skip it. A data operand whose producer is another indexed CKKS op
      // yields a chain edge; operands that are function args / plaintexts / fresh
      // allocs are absent from value_to_op_index and are correctly treated as
      // external inputs (no edge). Endpoints are filtered to PROVED ops at write
      // time, so an edge to an unmarked op is dropped there.
      for (unsigned k = 1; k < op->getNumOperands(); ++k) {
        auto pit = value_to_op_index.find(op->getOperand(k));
        if (pit == value_to_op_index.end()) continue;
        raw_chain_edges.push_back(
            vfhe::ChainEdge{pit->second, consumer_idx, k, 0});
        // A statically-known no-op (MarkVFHETraces' `vfhe.identity`): remember what
        // it passes through, so the edge filter can see past it instead of severing
        // the chain there. One ciphertext data operand by construction, so the first
        // producer found is it.
        if (op->hasAttr("vfhe.identity") && !identity_src.count(consumer_idx))
          identity_src[consumer_idx] = pit->second;
      }
      // Layer-partition node: role + ciphertext-operand producers. Operand 0 is
      // the DPS dst (skip); a data operand counts only if it is a ciphertext
      // (numPoly > 1), so plaintext operands (mulcp/addcp diagonals) never enter
      // the region wiring. mod_count = result level+1 for a ciphertext result.
      vfhe::OpNode node;
      node.op_index = consumer_idx;
      node.role = vfhe::classify_op(op->getName().getStringRef().str());
      if (auto rt = op->getResult(0)
                        .getType()
                        .dyn_cast<hecate::ckks::PolyTypeInterface>()) {
        if (rt.getNumPoly() > 1)
          node.mod_count = static_cast<std::uint32_t>(rt.getLevel()) + 1u;
      }
      for (unsigned k = 1; k < op->getNumOperands(); ++k) {
        auto opnd = op->getOperand(k);
        auto pt = opnd.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
        if (!pt || pt.getNumPoly() <= 1) continue;  // ciphertext data operands only
        node.num_ct_operands++;
        auto pit = value_to_op_index.find(opnd);
        if (pit != value_to_op_index.end())
          node.ct_producer_ops.push_back(pit->second);
      }
      op_nodes.push_back(std::move(node));
    } else if (auto mark = dyn_cast<hecate::vfhe::MarkOp>(op)) {
      auto it = value_to_op_index.find(mark.getTracedValue());
      if (it != value_to_op_index.end()) {
        vfhe::TraceEntry e;
        e.op_index = it->second;
        e.limb_index = static_cast<std::uint32_t>(mark.getLimbIndex());
        e.op_kind = mark.getOpKind().str();
        e.topology_key = mark.getTopologyKey().str();
        e.trace_buffer_bytes =
            static_cast<std::uint64_t>(mark.getTraceBufferBytes());
        e.mod_count = static_cast<std::uint32_t>(mark.getModCount());
        // Region-builder assignment (stamped on the mark by BuildVFHERegions).
        if (auto a = mark->getAttrOfType<mlir::StringAttr>("vfhe.region_crs_id"))
          e.region_crs_id = a.getValue().str();
        if (auto a = mark->getAttrOfType<mlir::IntegerAttr>("vfhe.region_id"))
          e.region_id = a.getInt();
        if (auto a =
                mark->getAttrOfType<mlir::IntegerAttr>("vfhe.region_member_index"))
          e.region_member_index = static_cast<std::int32_t>(a.getInt());
        if (auto a =
                mark->getAttrOfType<mlir::IntegerAttr>("vfhe.region_member_count"))
          e.region_member_count = static_cast<std::int32_t>(a.getInt());
        if (auto a =
                mark->getAttrOfType<mlir::StringAttr>("vfhe.region_member_src"))
          e.region_member_src = a.getValue().str();
        // Shape grouping: which concatenated board this region sits on, and where.
        // The runtime cannot reconstruct the board from the traces it accumulates
        // (they cover one segment), so the whole _K_ token travels with each member.
        if (auto a =
                mark->getAttrOfType<mlir::StringAttr>("vfhe.region_group_spec"))
          e.region_group_spec = a.getValue().str();
        if (auto a = mark->getAttrOfType<mlir::IntegerAttr>(
                "vfhe.region_board_members"))
          e.region_board_members = static_cast<std::int32_t>(a.getInt());
        if (auto a =
                mark->getAttrOfType<mlir::IntegerAttr>("vfhe.region_seg_offset"))
          e.region_seg_offset = static_cast<std::int32_t>(a.getInt());
        // Key-switch blueprint bucket (stamped by AssignMaintenanceKeys).
        if (auto a = mark->getAttrOfType<mlir::IntegerAttr>("vfhe.maint_cap"))
          e.maint_cap = static_cast<std::uint32_t>(a.getInt());
        if (auto a = mark->getAttrOfType<mlir::StringAttr>("vfhe.maint_crs_id"))
          e.maint_crs_id = a.getValue().str();
        sidecar.entries.push_back(std::move(e));
      }
    }
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<hecate::ckks::CKKSDialect>();
    registry.insert<hecate::vfhe::vFHEDialect>();
    hecate::ckks::registerArithOpInterfaceExternalModels(registry);
    /* hecate::ckks::registerSCFOpInterfaceExternalModels(registry); */
  }
};
} // namespace
