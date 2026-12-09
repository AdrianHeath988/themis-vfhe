// Which FHE evaluator a proof was traced from. resolve_backend prefers an explicit
// kind, then HECATE_VFHE_BACKEND, then SEAL.

#ifndef VFHE_BACKEND_KIND_H
#define VFHE_BACKEND_KIND_H

#include <cstdlib>
#include <string_view>

namespace vfhe {

enum class BackendKind { Unknown, SEAL, Lattigo };

inline BackendKind backend_from_string(std::string_view s) {
  if (s == "seal" || s == "SEAL") return BackendKind::SEAL;
  if (s == "lattigo" || s == "LATTIGO" || s == "Lattigo")
    return BackendKind::Lattigo;
  return BackendKind::Unknown;
}

inline const char *backend_name(BackendKind b) {
  switch (b) {
    case BackendKind::SEAL: return "SEAL";
    case BackendKind::Lattigo: return "Lattigo";
    default: return "Unknown";
  }
}

inline BackendKind resolve_backend(BackendKind explicit_kind) {
  if (explicit_kind != BackendKind::Unknown) return explicit_kind;
  if (const char *e = std::getenv("HECATE_VFHE_BACKEND")) {
    BackendKind b = backend_from_string(e);
    if (b != BackendKind::Unknown) return b;
  }
  return BackendKind::SEAL;
}

}

#endif
