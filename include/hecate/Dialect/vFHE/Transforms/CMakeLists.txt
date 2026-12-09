# Generates Passes.h.inc from Passes.td (pass declarations + registration).

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name vFHE)
add_public_tablegen_target(HecateVFHETransformsIncGen)
