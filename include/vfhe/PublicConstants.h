// Sidecar manifest of the DATA-INDEPENDENT values a board bakes into its R1C
#ifndef VFHE_PUBLIC_CONSTANTS_H
#define VFHE_PUBLIC_CONSTANTS_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace vfhe {

enum class PubConstKind : std::uint32_t {
  LinTransDiagonals = 0,
  PermAccumIdx = 1,
  MpHeader = 2,
  MpRotIdx = 3,
  EvalModPlaintext = 4,
  EvkDigest = 5,
};

struct PubConstEntry {
  PubConstKind kind = PubConstKind::LinTransDiagonals;
  std::uint32_t count = 0;
  std::uint32_t N = 0;
  std::vector<std::uint64_t> data;
};

namespace detail {
constexpr std::uint32_t kPubConstMagic = 0x50554243;
constexpr std::uint32_t kPubConstVersion = 1;
#pragma pack(push, 1)
struct PubConstHeader {
  std::uint32_t magic;
  std::uint32_t version;
  std::uint32_t kind;
  std::uint32_t count;
  std::uint32_t N;
  std::uint32_t reserved;
};
#pragma pack(pop)

inline void pubconst_mkdir_p(const std::string &dir) {
  std::string acc;
  for (std::size_t i = 0; i < dir.size(); ++i) {
    acc += dir[i];
    if (dir[i] == '/' || i + 1 == dir.size())
      if (!acc.empty() && acc != "/") ::mkdir(acc.c_str(), 0755);
  }
}
}

inline const char *pubconst_read_dir() { return std::getenv("HECATE_CRS_PUBCONST"); }
inline const char *pubconst_write_dir() { return std::getenv("HECATE_PUBCONST_WRITE"); }

inline std::string pubconst_key(const std::string &op, const std::string &field_slot,
                                std::uint32_t step_key, std::uint32_t count) {
  return op + "__" + field_slot + "__step" + std::to_string(step_key) + "__n" +
         std::to_string(count);
}

inline std::string pubconst_shape_key(const std::string &op, std::uint32_t L,
                                      std::uint32_t nP, std::uint32_t k,
                                      const std::string &variant = "") {
  return op + "__L" + std::to_string(L) + "__P" + std::to_string(nP) + "__k" +
         std::to_string(k) + (variant.empty() ? "" : "__" + variant);
}

inline std::string pubconst_path(const std::string &dir, const std::string &backend,
                                 const std::string &key) {
  return dir + "/" + backend + "/" + key + ".pubconst";
}

inline bool pubconst_write(const std::string &dir, const std::string &backend,
                           const std::string &key, PubConstKind kind,
                           std::uint32_t count, std::uint32_t N,
                           const std::uint64_t *data) {
  detail::pubconst_mkdir_p(dir + "/" + backend);
  const std::string path = pubconst_path(dir, backend, key);
  const std::string tmp = path + ".tmp." + std::to_string(::getpid());
  detail::PubConstHeader h{detail::kPubConstMagic, detail::kPubConstVersion,
                           static_cast<std::uint32_t>(kind), count, N, 0};
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char *>(&h), sizeof(h));
    out.write(reinterpret_cast<const char *>(data),
              static_cast<std::streamsize>(sizeof(std::uint64_t) *
                                           static_cast<std::size_t>(count) * N));
    if (!out) return false;
  }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

inline bool pubconst_read(const std::string &dir, const std::string &backend,
                          const std::string &key, PubConstEntry &out);

// WRITE-ONCE capture into the public-constants store.
//
// The trace-path loaders used to WRITE the trace's value and then compare the trace
// against the same store -- i.e. against what they had just written. With the write
// dir and the read dir the same (the setup probe sets HECATE_PUBCONST_WRITE to
// HECATE_CRS_PUBCONST), that comparison could never fail: whatever a capture put in
// the trace became the authority. So an existing entry is NEVER overwritten. It is
// compared, and a disagreement fails the caller; only an ABSENT entry is written.
// A file that exists but does not parse is a mismatch, not an absence -- rewriting it
// would be exactly the overwrite this exists to prevent.
enum class PubConstOnce { Written, Matched, Mismatch, WriteFailed };

inline PubConstOnce pubconst_write_once(const std::string &dir,
                                        const std::string &backend,
                                        const std::string &key, PubConstKind kind,
                                        std::uint32_t count, std::uint32_t N,
                                        const std::uint64_t *data) {
  const std::string path = pubconst_path(dir, backend, key);
  struct ::stat st;
  if (::stat(path.c_str(), &st) == 0) {
    PubConstEntry e;
    if (!pubconst_read(dir, backend, key, e) || e.kind != kind || e.count != count ||
        e.N != N ||
        e.data.size() != static_cast<std::size_t>(count) * N)
      return PubConstOnce::Mismatch;
    for (std::size_t i = 0; i < e.data.size(); ++i)
      if (e.data[i] != data[i]) return PubConstOnce::Mismatch;
    return PubConstOnce::Matched;
  }
  return pubconst_write(dir, backend, key, kind, count, N, data)
             ? PubConstOnce::Written
             : PubConstOnce::WriteFailed;
}

inline bool pubconst_read(const std::string &dir, const std::string &backend,
                          const std::string &key, PubConstEntry &out) {
  const std::string path = pubconst_path(dir, backend, key);
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  detail::PubConstHeader h{};
  in.read(reinterpret_cast<char *>(&h), sizeof(h));
  if (!in || h.magic != detail::kPubConstMagic ||
      h.version != detail::kPubConstVersion)
    return false;
  const std::size_t n = static_cast<std::size_t>(h.count) * h.N;
  std::vector<std::uint64_t> data(n);
  in.read(reinterpret_cast<char *>(data.data()),
          static_cast<std::streamsize>(sizeof(std::uint64_t) * n));
  if (!in) return false;
  out.kind = static_cast<PubConstKind>(h.kind);
  out.count = h.count;
  out.N = h.N;
  out.data = std::move(data);
  return true;
}

}

#endif
