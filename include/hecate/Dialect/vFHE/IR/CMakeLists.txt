# Generates from vFHEOps.td:
#   vFHEOps.h.inc / .cpp.inc                  (op declarations + definitions)
#   vFHEOpsTypes.h.inc / .cpp.inc             (type declarations + definitions)
#   vFHEOpsDialect.h.inc / .cpp.inc           (dialect registration boilerplate)
# All wired up by the add_hecate_dialect macro in cmake/modules/AddHecate.cmake.

add_hecate_dialect(vFHEOps vfhe)
