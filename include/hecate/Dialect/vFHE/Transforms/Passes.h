// C++ entry point for vFHE passes. Anyone wanting to register / instantiate
// them (e.g. tools/optimizer.cpp's pass pipeline) includes this.

#ifndef HECATE_DIALECT_VFHE_TRANSFORMS_PASSES_H_
#define HECATE_DIALECT_VFHE_TRANSFORMS_PASSES_H_

#include "mlir/Pass/Pass.h"

namespace hecate {
namespace vfhe {

#define GEN_PASS_DECL
#include "hecate/Dialect/vFHE/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "hecate/Dialect/vFHE/Transforms/Passes.h.inc"

} // namespace vfhe
} // namespace hecate

#endif // HECATE_DIALECT_VFHE_TRANSFORMS_PASSES_H_
