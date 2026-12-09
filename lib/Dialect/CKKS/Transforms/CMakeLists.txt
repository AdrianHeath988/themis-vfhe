
add_mlir_dialect_library(CKKSTransforms
 RemoveLevel.cpp
 ReuseBuffer.cpp
 EmitHEVM.cpp
 AllocLoopBuffer.cpp
 DEPENDS
 HecateCKKSTransformsIncGen
 HecatevFHEOpsIncGen
 LINK_LIBS
 PUBLIC
 CKKSDialect
 VFHEDialect
 MLIRIR
 )
