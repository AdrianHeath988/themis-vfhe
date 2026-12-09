// vFHE passes declared in TableGen so MLIR can auto-generate the
// boilerplate (constructor, registration, command-line flag). Run via
// `hopt --mark-vfhe-traces ...` after CKKS lowering, before EmitHEVM.

#ifndef HECATE_DIALECT_VFHE_TRANSFORMS_PASSES
#define HECATE_DIALECT_VFHE_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def CanonicalizePointwiseOrder
    : Pass<"canonicalize-pointwise-order", "::mlir::func::FuncOp"> {
  let summary = "Put reorderable pointwise op chains into one canonical order.";
  let description = [{
    Runs FIRST among the vFHE passes (before mark-vfhe-traces), on the CKKS IR.

    A region CRS key is identified by the ORDERED sequence of its member
    op_kinds, so `(add, addcp, add)` and `(addcp, add, add)` — the same sum of
    the same wires, written differently — hash to two distinct keys and share no
    CRS. This pass removes that accidental split: within a maximal chain of
    ciphertext additions it applies the plaintext addends (ckks.addcp) first, in
    their original relative order, then the ciphertext addends (ckks.addcc), also
    in their original relative order. Both spellings above canonicalize to
    (addcp, add, add).

    A chain only extends through intermediates with a single user (nothing else
    may observe the wire being rewritten) and through values of identical type,
    so the rewrite is a pure re-association of one addition chain.

    Only the ADDITIVE family is reordered. Addition preserves level and scale, so
    every wire in the chain is interchangeable and a plaintext addend still meets
    its ciphertext at the scale it was encoded for. mulcp/mulcc are deliberately
    left alone: mulcp multiplies scales, so hoisting it would change every
    intermediate scale and invalidate the rescale placement scale management
    already chose. They terminate an additive chain like any other op.
  }];
  let statistics = [
    Statistic<"numChainsCanonicalized", "num-chains-canonicalized",
              "Additive chains rewritten into canonical order">,
    Statistic<"numOpsReordered", "num-ops-reordered",
              "Addition ops re-seated by the canonicalization">,
  ];
}

def MarkVFHETraces : Pass<"mark-vfhe-traces", "::mlir::func::FuncOp"> {
  let summary = "Insert vfhe.mark ops after CKKS ops that should be traced/proven.";
  let description = [{
    Walks the function and, for each ckks op whose kind appears in the
    selected set (initially: add, mul), inserts a `vfhe.mark` operation
    immediately after it, attaching op_kind / topology_key / trace_buffer_bytes
    metadata. Downstream (EmitHEVM) uses those marks to produce the sidecar
    JSON dispatch plan.

    Default behavior is conservative: only add/mul are marked. SS5 extends
    this to rescale; SS6 to relinearize.
  }];

  // The pass CREATES vfhe.mark ops, so it must load the dialect itself. Without
  // this it only worked inside a pipeline that happened to contain another pass
  // declaring the dependency (EmitHEVM), and crashed when run on its own.
  let dependentDialects = ["::hecate::vfhe::vFHEDialect"];

  let options = [
    Option<"markAdd", "mark-add", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.addcc ops.">,
    Option<"markMul", "mark-mul", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.mulcc ops.">,
    Option<"markRescale", "mark-rescale", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.rescalec ops.">,
    Option<"markRelin", "mark-relin", "bool", /*default=*/"true",
           "Insert vfhe.mark for the relinearize fused into ckks.mulcc (captured "
           "via multiply_relin_traced into the combined mul+relin buffer).">,
    Option<"markRotate", "mark-rotate", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.rotatec ops (automorphism + key-switch, "
           "captured via rotate_vector_traced; proved with the relin circuit).">,
    Option<"markMulcp", "mark-mulcp", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.mulcp ops (pointwise multiply by a public "
           "plaintext; proved with prove_plainop, PMUL_ topology).">,
    Option<"markAddcp", "mark-addcp", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.addcp ops (add a public plaintext to "
           "component 0; proved with prove_plainop, PADD_ topology).">,
    Option<"markNegate", "mark-negate", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.negatec ops (pointwise per-limb negation; "
           "proved with prove_negate, NEG_ topology). Negation respects the CRT "
           "decomposition like addcc, so it is a pointwise REGION MEMBER -- without "
           "a board it has no trace, is excluded from the region, and the region's "
           "intra-region wire chain breaks across it.">,
    Option<"markModswitch", "mark-modswitch", "bool", /*default=*/"true",
           "Insert vfhe.mark after ckks.modswitchc ops (limb truncation; proved "
           "with prove_modswitch, MODSWITCH_ topology). The dacapo pipeline's "
           "early-modswitch pass emits these in quantity, and without a mark they "
           "are executed ciphertext ops that produce no statement at all.">,
    Option<"markBootstrap", "mark-bootstrap", "bool", /*default=*/"true",
           "Insert a vfhe.mark after ckks.bootstrapc ops. Unlike every other mark "
           "this one does NOT name a board: a bootstrap expands into a whole "
           "family of them (ModUp lifts, the two DFTs' BSGS inner sums and "
           "giant-step accumulates, the key-switches, EvalMod's op stream), and "
           "that expansion falls out of the bootstrapping parameter derivation "
           "rather than the MLIR op -- so the runtime enumerates it and "
           "vfhe_crs_plan_gen folds the keys in. The mark exists so the bootstrap "
           "has an op_index in the sidecar (the anchor its sub-proofs chain to) "
           "and so a bootstrap that was never expanded is visible as an op with no "
           "keys, rather than as silence.">,
    Option<"polyDegreeLog2", "poly-degree-log2", "unsigned", /*default=*/"0",
           "log2 of polynomial degree N. 0 = fall through to vfhe::ActiveConfig::kPolyDegreeLog2.">,
    Option<"maxLevel", "max-level", "unsigned", /*default=*/"0",
           "Upper bound on ciphertext level. 0 = fall through to vfhe::ActiveConfig::kLevelUpperBound.">,
    Option<"qBitWidth", "q-bit-width", "unsigned", /*default=*/"28",
           "Bit width of Q slots referenced in topology keys.">,
    Option<"qSlotBase", "q-slot-base", "unsigned", /*default=*/"14",
           "Catalog slot-index base for the first Q limb (level 0).">,
    Option<"q0BitWidth", "q0-bit-width", "unsigned", /*default=*/"0",
           "Bit width of the BOTTOM prime q0. 0 = uniform chain (limb i -> "
           "Q<qSlotBase+i>_<qBitWidth>). Non-zero (e.g. 60) selects the BOOTSTRAP "
           "mixed chain, mirroring the runtime's provableChain(): a q0 of this "
           "width is PREPENDED, so limb 0 -> Q<q0SlotIndex>_<q0BitWidth> and limb "
           "i>=1 -> Q<qSlotBase+i-1>_<qBitWidth>. q0 is the EvalMod base (proved "
           "on the big-int path); the computation limbs above it stay native.">,
    Option<"q0SlotIndex", "q0-slot-index", "unsigned", /*default=*/"0",
           "Catalog slot index of the bottom prime q0 when q0BitWidth != 0 "
           "(the first q0BitWidth-wide Q-role slot, e.g. Q0_60).">,
    Option<"pBitWidth", "p-bit-width", "unsigned", /*default=*/"0",
           "Bit width of the key-switch special prime P referenced in RELIN_/ROTATE_ "
           "topology keys. 0 = same as qBitWidth (P0_28, the uniform-chain default). "
           "Must mirror the runtime's provableChain(), which picks the NARROWEST "
           "role-P slot at least as wide as max(qBitWidth, q0BitWidth): hybrid "
           "key-switching needs P >= the largest RNS decomposition digit, so a "
           "60-bit q0 forces a 61-bit P (--p-bit-width=61 --p-slot-index=1).">,
    Option<"pSlotIndex", "p-slot-index", "unsigned", /*default=*/"0",
           "Catalog slot index of the key-switch special prime P (e.g. 0 for P0_28, "
           "1 for P1_61).">,
    Option<"pCount", "p-count", "unsigned", /*default=*/"1",
           "Number of key-switch special primes (the runtime's HECATE_LATTIGO_PCOUNT). "
           "1 = the single-P RELIN_ board. >= 2 plans a program relinearization as "
           "the SPLIT multi-P key-switch the bootstrap already proves (MPKSD digit / "
           "MPKSC combine / MPRANGEX + MPRANGED closers) over the Q factors and the "
           "nP special primes, which mirror provableChain(): P[0] is the p-slot, "
           "P[v>=1] the q-bit-width Q-pool slots after the chain's own.">,
  ];
}

def AssignMaintenanceKeys
    : Pass<"assign-maintenance-keys", "::mlir::func::FuncOp"> {
  let summary = "Split the key-switch blueprint into per-level-bucket CRS keys.";
  let description = [{
    Runs AFTER mark-vfhe-traces (needs the marks' op_kind + mod_count). The
    POINTWISE counterpart is build-vfhe-regions; this pass covers the KEY-SWITCH
    maintenance family (relin / rotate).

    A key-switch board is O(Lq^2) in the decomposition length it is built at, and
    blueprinting (Atapoor §3.2) builds it at a fixed length with digits
    [mod_count..Lq_bp) zero-padded so one key serves every level. Pinning that
    length to the top of the chain makes a level-1 relin pay the level-L board —
    minimal CRS, maximal prover time. K blueprint buckets buy it back: the occupied
    level range is cut into K, and an op proves against the smallest cap covering
    it. Cost being quadratic, the cuts are NOT evenly spaced — widths shrink toward
    the top of the chain where the work is; vfhe::maintenance_key_caps_weighted
    picks the exact optimum by DP over the program's level histogram.

    K itself is DERIVED, not configured. vfhe::maint_choose_caps
    (include/vfhe/MaintenanceCostModel.h) runs the cost model calibrated in the
    prime catalog: a board costs `alpha + gamma*cap^2` GB, so two rungs are only
    worth separating when their squared caps differ by at least L0^2 = alpha/gamma,
    bounding the ladder at K* = 1 + (m_hi^2 - m_lo^2)/L0^2. That marginal rule is
    the whole selector: the host residency budget is costed and written into the
    plan, but it no longer caps the ladder, so a compiled ladder does not depend on
    the machine that compiled it. Keeping the resulting working set on a host is the
    runtime's job (ProofScheduler, guided by this pass's next-use distances).

    Because eta depends on the PROGRAM's level histogram, the prover cannot
    re-derive the ladder. This pass publishes it (HECATE_VFHE_MAINT_CAPS + maintenance_plan.json)
    and materializes the assignment: `vfhe.maint_cap` / `vfhe.maint_crs_id` on every
    key-switch mark and its ckks op, reaching the sidecar via EmitHEVM.

    A one-rung ladder reproduces the single-blueprint behavior exactly, including
    byte-identical crs_ids, so an existing CRS cache stays valid.
  }];
  let options = [
    Option<"planPath", "plan-path", "std::string", /*default=*/"\"\"",
           "Path to write the maintenance_plan.json (empty = do not write a file).">,
    Option<"maxBlueprint", "max-blueprint", "unsigned", /*default=*/"0",
           "Longest decomposition length in the chain (= level_upper_bound + 1). "
           "0 = fall through to vfhe::ActiveConfig::kLevelUpperBound + 1.">,
    Option<"residencyGB", "residency-gb", "double", /*default=*/"0.0",
           "REPORTING ONLY: host residency budget M in GB the plan compares the "
           "chosen working set against. It does not constrain the ladder. 0 = the "
           "catalog's maint_host_residency_gb (or HECATE_SCHED_HOST_GB / "
           "HECATE_VFHE_MAINT_HOST_GB).">,
    Option<"residencySlack", "residency-slack", "double", /*default=*/"0.0",
           "REPORTING ONLY: a ladder is flagged over budget when working set + "
           "reserved > slack*M. Changing it moves a note in the plan, not K. "
           "0 = the catalog's maint_residency_slack.">,
    Option<"wasteTheta", "waste-theta", "double", /*default=*/"0.0",
           "Add a rung only while it removes more than theta GB of zero padding "
           "per GB of key it makes resident. This is what decides K. 0 = the "
           "catalog's maint_waste_threshold.">,
    Option<"forceK", "force-k", "unsigned", /*default=*/"0",
           "MEASUREMENT ONLY: pin the rung count and skip the waste gate, so a "
           "sweep can walk K against one baked key store. Cuts are still placed "
           "by the program-aware DP. 0 = let the model decide.">,
  ];
  let statistics = [
    Statistic<"numOpsAssigned", "num-ops-assigned",
              "Key-switch limb-proofs bound to a blueprint bucket">,
    Statistic<"numDistinctKeys", "num-distinct-keys",
              "Distinct maintenance CRS keys the program needs">,
    Statistic<"numLadderRungs", "num-ladder-rungs",
              "Blueprint buckets the cost model chose (K)">,
  ];
}

def BuildVFHERegions : Pass<"build-vfhe-regions", "::mlir::func::FuncOp"> {
  let summary = "Partition pointwise ops into region CRS keys.";
  let description = [{
    Runs AFTER mark-vfhe-traces (needs the marks + ciphertext level info). Builds
    the Atapoor §3.1 maximal-pointwise-region partition (reusing
    vfhe::build_regions), ranks distinct region SHAPES by reuse multiplicity, and
    admits them as dedicated "region keys". Proved ops in non-admitted regions are
    assigned to a single "universal" superset key.

    Admission is UNBOUNDED. It used to stop once the admitted keys' predicted
    footprint (vfhe::CrsSizeModel) filled a per-GPU `vram` budget; that budget has
    been removed, having never bound in practice (its tuned value was ~1 TB against
    ~0.5 GB keys). So every distinct region shape is admitted, nothing falls back,
    and the "universal" key is not emitted. The resource that does bind is host
    residency, which wants a different rule and a different accounting -- per-GPU
    footprint is one prime slot, host footprint is the whole chain.

    Effects: (1) annotates each proved pointwise op with `vfhe.region_id` (i64) and
    `vfhe.region_crs_id` (str = "region_<hash>" | "universal"); (2) writes a
    <plan-path> region_plan.json describing the admitted keys, predicted sizes and
    per-op assignment (consumed by the region keygen path).
  }];
  let options = [
    Option<"planPath", "plan-path", "std::string", /*default=*/"\"\"",
           "Path to write the region_plan.json (empty = do not write a file).">,
    Option<"q0BitWidth", "q0-bit-width", "unsigned", /*default=*/"0",
           "Bit width of the bottom prime q0 (mirrors mark-vfhe-traces). Non-zero "
           ">=30 makes slot 0 use the big-int prover field in the size model.">,
    Option<"regionTheta", "region-theta", "double", /*default=*/"0.0",
           "Marginal-waste gate for SHAPE GROUPING: split a shared board into two "
           "keys only while doing so removes more than theta bytes of zero padding "
           "per byte of key it makes resident. 0 = the catalog's "
           "maint_waste_threshold (the gate is a machine property, so the "
           "key-switch ladder and the region grouping share it).">,
    Option<"forceG", "force-g", "unsigned", /*default=*/"0",
           "MEASUREMENT ONLY: pin the number of region keys and skip the waste "
           "gate, so a sweep can walk G against one baked key store. The partition "
           "is still chosen by the model. 0 = let the model decide.">,
  ];
  let statistics = [
    Statistic<"numRegionKeys", "num-region-keys",
              "Distinct region CRS keys emitted (groups)">,
    Statistic<"numShapesGrouped", "num-shapes-grouped",
              "Region shapes folded onto a board they share with another shape">,
  ];
}

#endif // HECATE_DIALECT_VFHE_TRANSFORMS_PASSES
