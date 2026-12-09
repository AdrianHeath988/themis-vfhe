// Gen-only mode

#ifndef VFHE_CRS_GENONLY_H
#define VFHE_CRS_GENONLY_H

#include <cstdlib>
#include <string>

namespace vfhe {

struct crs_genonly_done {};

inline bool crs_genonly_enabled() {
  const char *e = std::getenv("HECATE_CRS_GENONLY");
  return e && std::string(e) == "1";
}

inline thread_local bool g_crs_only = false;

// PRESENCE PROBE (the prover server's LOAD). ensure_crs only reports whether the key
// is on disk: crs_genonly_done if present, crs_missing_at_load if not. It never
// generates a key, never writes a .vk, and never touches a .meta -- the prover must
// not mint verification keys, and the .meta port map is verifier-trusted data.
// A PROVE that needs a missing key still aborts in ensure_crs as before.
struct crs_missing_at_load {};
inline thread_local bool g_crs_presence_probe = false;

}

#endif
