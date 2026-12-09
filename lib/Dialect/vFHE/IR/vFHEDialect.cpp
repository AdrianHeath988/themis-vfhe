// vFHE dialect registration. The only non-generated work here is the
// dialect's initialize() hook, which tells MLIR which ops belong to
// this dialect. Everything else (op classes, dialect class) comes from
// TableGen via the .inc files.

#include "hecate/Dialect/vFHE/IR/vFHEOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;

#define GET_TYPEDEF_CLASSES
#include "hecate/Dialect/vFHE/IR/vFHEOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "hecate/Dialect/vFHE/IR/vFHEOps.cpp.inc"

#include "hecate/Dialect/vFHE/IR/vFHEOpsDialect.cpp.inc"

void hecate::vfhe::vFHEDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "hecate/Dialect/vFHE/IR/vFHEOps.cpp.inc"
      >();
}
