# Compiles the vFHE dialect into a static MLIR dialect library.
# Depends on HecatevFHEOpsIncGen so TableGen runs first.

add_mlir_dialect_library(VFHEDialect
  vFHEDialect.cpp

  DEPENDS
  HecatevFHEOpsIncGen

  LINK_LIBS
  PUBLIC
  MLIRIR
)
