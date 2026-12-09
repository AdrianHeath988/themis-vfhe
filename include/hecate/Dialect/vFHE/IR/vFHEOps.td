
// The dialect deliberately defines no custom types -- it operates on
// existing CKKS PolyType / PolyTensor values produced by the CKKS dialect.

#ifndef HECATE_VFHE_OPS
#define HECATE_VFHE_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def vFHE_Dialect : Dialect {
  let name = "vfhe";
  let cppNamespace = "::hecate::vfhe";
  let summary = "Verifiable-FHE annotation dialect";
  let description = [{
    Annotates CKKS dialect ops with trace + proof metadata. Lowers to a
    sidecar JSON dispatch plan beside the HEVM bytecode; no HEVMOperation
    changes.
  }];
}

class vFHE_Op<string mnemonic, list<Trait> traits = []> :
    Op<vFHE_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// vfhe.mark
//===----------------------------------------------------------------------===//
//
// IR shape:
//   %c = ckks.add %a, %b : !ckks.poly<2*13> ...
//   vfhe.mark %c { op_kind = "add",
//                  topology_key = "ADD_LIMB_13_Q3_60",
//                  trace_buffer_bytes = 49152 : i64 } : !ckks.poly<2*13>
//
// Semantics:
//   * No SSA result. Pure side-effect (in MLIR terms: not pure, has effects).
//     This prevents canonicalizer / CSE / DCE from deleting the marker.
//   * Operand %c is the value being traced; in the runtime it identifies
//     which buffer (operand0/operand1/result) the value goes into.
//   * Attributes:
//       op_kind            -- "add" | "mul" | "rescale" | "relin"
//       topology_key       -- stable CRS-cache key derived from prime slots
//                             (e.g. "ADD_LIMB_3_Q3_60"); used to look up the
//                             right CRS.
//       trace_buffer_bytes -- vfhe::layout_*().total_bytes computed at
//                             compile time from TraceParams + sizes.

def MarkOp : vFHE_Op<"mark", []> {
  let summary = "Marks a CKKS op's result as needing trace dispatch + proof.";
  let description = [{
    Side-effect-only marker (no SSA result). Carries trace/prove metadata
    that EmitHEVM consumes when writing the sidecar dispatch plan. Does
    not affect the underlying CKKS op's def-use chain.
  }];

  let arguments = (ins
      AnyType:$traced_value,
      StrAttr:$op_kind,
      StrAttr:$topology_key,
      I64Attr:$trace_buffer_bytes,
      I64Attr:$limb_index,
      // Result-limb count (level+1); part of the CRS identity for variable-shape
      // key-switch ops. Default 0 so legacy serialized marks still parse — fresh
      // marks from MarkVFHETraces always set it.
      DefaultValuedAttr<I64Attr, "0">:$mod_count
  );
  let results = (outs);

  let assemblyFormat = [{
      $traced_value attr-dict `:` type($traced_value)
  }];
}

#endif // HECATE_VFHE_OPS
