add_mlir_dialect_library(VFHETransforms
  CanonicalizePointwiseOrder.cpp
  MarkVFHETraces.cpp
  AssignMaintenanceKeys.cpp
  BuildVFHERegions.cpp

  DEPENDS
  HecatevFHEOpsIncGen
  HecateVFHETransformsIncGen
  HecateCKKSOpsIncGen
  HecatePolyTypeInterfaceIncGen

  LINK_LIBS
  PUBLIC
  VFHEDialect
  CKKSDialect
  MLIRIR
  MLIRPass
)
