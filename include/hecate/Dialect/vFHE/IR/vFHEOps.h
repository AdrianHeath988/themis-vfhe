// C++ entry point for the vFHE dialect. Pulls in the TableGen-generated
// dialect, type, and op declarations. Any code that needs to reference
// hecate::vfhe::MarkOp (e.g. EmitHEVM's sidecar walker, or the
// MarkVFHETraces pass) should include this header.

#ifndef HECATE_DIALECT_VFHE_IR_VFHEOPS_H
#define HECATE_DIALECT_VFHE_IR_VFHEOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "hecate/Dialect/vFHE/IR/vFHEOpsDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "hecate/Dialect/vFHE/IR/vFHEOpsTypes.h.inc"
#define GET_OP_CLASSES
#include "hecate/Dialect/vFHE/IR/vFHEOps.h.inc"

#endif // HECATE_DIALECT_VFHE_IR_VFHEOPS_H
