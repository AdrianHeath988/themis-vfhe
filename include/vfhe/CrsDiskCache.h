// CrsDiskCache -- persist and reload the lattice-zkSNARK (CRS, vk).
// Must be included AFTER the lattice-zksnark headers (uses their CRS/vk types).

#ifndef VFHE_CRS_DISK_CACHE_H
#define VFHE_CRS_DISK_CACHE_H

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>   // malloc_trim: return freed arena to the OS after genonly keygen
#endif

#include "vfhe/ConnectSpec.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <libsnark/relations/constraint_satisfaction_problems/r1cs/r1cs.hpp>

#include "vfhe/CrsGenOnly.h"

namespace vfhe {

inline thread_local std::string g_current_crs_id;
inline thread_local std::string g_crs_backend_name;

inline std::function<void(const std::string &, std::function<void()>)>
    g_crs_residency_hook;

inline std::uint64_t g_crs_load_ns = 0;

inline std::uint64_t g_crs_last_resident_bytes = 0;

inline const char *crs_plan_dir() { return std::getenv("HECATE_CRS_PLAN_DIR"); }
inline std::string crs_plan_backend() {
  if (!g_crs_backend_name.empty()) return g_crs_backend_name;
  const char *b = std::getenv("HECATE_CRS_BACKEND");
  return b ? std::string(b) : std::string("seal");
}
inline void crs_mkdir_p(const std::string &dir) {
  std::string acc;
  for (std::size_t i = 0; i < dir.size(); ++i) {
    acc += dir[i];
    if (dir[i] == '/' || i + 1 == dir.size())
      if (!acc.empty() && acc != "/") ::mkdir(acc.c_str(), 0755);
  }
}
inline std::string crs_plan_path(const std::string &crs_id) {
  return std::string(crs_plan_dir()) + "/" + crs_plan_backend() + "/" + crs_id +
         ".crs";
}

inline std::string crs_vk_path(const std::string &crs_path) {
  static const std::string ext = ".crs";
  if (crs_path.size() >= ext.size() &&
      crs_path.compare(crs_path.size() - ext.size(), ext.size(), ext) == 0)
    return crs_path.substr(0, crs_path.size() - ext.size()) + ".vk";
  return crs_path + ".vk";
}


// Copy `n` bytes out of the mapping. Large reads (the enc_qs block of a
// key-switch key is 30 GB at N=2^14) are split across OpenMP threads: the copy
// is bound by page faults on both sides -- the file pages of the mapping and
// the first touch of the destination -- and a single thread takes them one at
// a time. Measured on the LR-training keys: one thread moved 30 GB in ~33 s
// (0.9 GB/s), i.e. the per-key crs_load that idled the GPU for half of every
// rotate proof. Chunks are large (>= 64 MB) so per-thread readahead still
// streams sequentially within each chunk.
struct MmapReader {
  const char *cur = nullptr;
  const char *end = nullptr;
  bool ok = true;
  MmapReader &read(char *dst, std::streamsize n) {
    const std::size_t nn = static_cast<std::size_t>(n);
    if (!ok || cur + nn > end) {
      ok = false;
      return *this;
    }
#ifdef _OPENMP
    constexpr std::size_t kChunk = std::size_t(64) << 20;
    if (nn >= 4 * kChunk) {
      const std::size_t nchunks = (nn + kChunk - 1) / kChunk;
      const char *src = cur;
      // static: each thread owns one CONTIGUOUS byte range, so the kernel's
      // sequential readahead on the mapping still sees a handful of streams
      // rather than chunks bouncing between threads.
      #pragma omp parallel for schedule(static)
      for (std::size_t c = 0; c < nchunks; ++c) {
        const std::size_t off = c * kChunk;
        std::memcpy(dst + off, src + off, std::min(kChunk, nn - off));
      }
      cur += nn;
      return *this;
    }
#endif
    std::memcpy(dst, cur, nn);
    cur += nn;
    return *this;
  }
  MmapReader &skip(std::streamsize n) {
    const std::size_t nn = static_cast<std::size_t>(n);
    if (!ok || cur + nn > end) {
      ok = false;
      return *this;
    }
    cur += nn;
    return *this;
  }
  bool at_end() const { return cur == end; }
  explicit operator bool() const { return ok; }
};

template <class T>
inline void crs_wpod(std::ostream &os, const T &v) {
  os.write(reinterpret_cast<const char *>(&v), sizeof(T));
}
template <class R, class T>
inline bool crs_rpod(R &is, T &v) {
  is.read(reinterpret_cast<char *>(&v), sizeof(T));
  return static_cast<bool>(is);
}

template <class M>
inline void crs_wmat(std::ostream &os, const M &m) {
  std::uint64_t rows = m.mat.size();
  crs_wpod(os, rows);
  for (const auto &row : m.mat) crs_wpod(os, row);
}
template <class R, class M>
inline bool crs_rmat(R &is, M &m) {
  std::uint64_t rows = 0;
  if (!crs_rpod(is, rows)) return false;
  m.mat.resize(rows);
  for (auto &row : m.mat)
    if (!crs_rpod(is, row)) return false;
  return true;
}

template <class T>
inline void crs_wvec(std::ostream &os, const std::vector<T> &v) {
  std::uint64_t n = v.size();
  crs_wpod(os, n);
  if (n)
    os.write(reinterpret_cast<const char *>(v.data()),
             static_cast<std::streamsize>(n * sizeof(T)));
}
// First-touch a freshly reserved buffer from many threads. resize()'s zero-fill
// is serial and, at 4 KB a fault, spent ~10 s faulting in a 30 GB enc_qs before
// a single byte of the key was copied. Touching one byte per page in parallel
// takes the faults across the OpenMP team; the zero-fill then runs at memory
// bandwidth over resident pages. (MADV_HUGEPAGE was tried first: with THP
// defrag=madvise every huge-page fault direct-compacts, and on this host that
// stalled worse than the faults it saved -- compact_stall climbed by ~1M and
// the median load went UP by 6 s with a 126 s tail.)
inline void crs_prefault(void *p, std::size_t bytes) {
#ifdef _OPENMP
  volatile char *base = static_cast<volatile char *>(p);
  const std::size_t pages = bytes / 4096;
  #pragma omp parallel for schedule(static)
  for (std::size_t i = 0; i < pages; ++i) base[i * 4096] = 0;
#else
  (void)p; (void)bytes;
#endif
}

template <class R, class T>
inline bool crs_rvec(R &is, std::vector<T> &v) {
  std::uint64_t n = 0;
  if (!crs_rpod(is, n)) return false;
  const bool big = n * sizeof(T) >= (std::size_t(256) << 20);
  static const bool pt = std::getenv("HECATE_PROOF_TIMING") != nullptr;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto t0 = now();
  // reserve() allocates without touching, so the parallel pre-fault lands
  // before resize()'s serial zero-fill would take the page faults itself.
  v.reserve(n);
  if (big) crs_prefault(v.data(), n * sizeof(T));
  auto t1 = now();
  v.resize(n);
  auto t2 = now();
  if (n)
    is.read(reinterpret_cast<char *>(v.data()),
            static_cast<std::streamsize>(n * sizeof(T)));
  auto t3 = now();
  if (big && pt) {
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::fprintf(stderr, "[crs-load] vec %.1f GB: prefault=%.0fms zero-fill=%.0fms read=%.0fms\n",
                 n * sizeof(T) / 1e9, ms(t0, t1), ms(t1, t2), ms(t2, t3));
  }
  return static_cast<bool>(is);
}

template <class FV>
inline void crs_wvfv(std::ostream &os, const std::vector<FV> &v) {
  std::uint64_t n = v.size();
  crs_wpod(os, n);
  for (const auto &fv : v) crs_wvec(os, fv);
}
template <class R, class FV>
inline bool crs_rvfv(R &is, std::vector<FV> &v) {
  std::uint64_t n = 0;
  if (!crs_rpod(is, n)) return false;
  v.resize(n);
  for (auto &fv : v)
    if (!crs_rvec(is, fv)) return false;
  return true;
}

template <class FV>
inline void crs_wprefix(std::ostream &os, const std::vector<FV> &v,
                        std::size_t inner) {
  std::uint64_t n = v.size();
  crs_wpod(os, n);
  for (const auto &fv : v)
    for (std::size_t k = 0; k < inner; ++k) crs_wpod(os, fv[k]);
}
template <class R, class FV>
inline bool crs_rprefix(R &is, std::vector<FV> &v,
                        std::size_t inner) {
  std::uint64_t n = 0;
  if (!crs_rpod(is, n)) return false;
  v.resize(n);
  for (auto &fv : v) {
    fv.resize(inner);
    // One read per row, not one per element: the elements are contiguous and
    // trivially copyable, and with a pread-backed reader a per-element read is
    // a syscall each -- measured at ~40 s per 2^14 key-switch VK.
    if (inner)
      is.read(reinterpret_cast<char *>(fv.data()),
              static_cast<std::streamsize>(inner * sizeof(fv[0])));
    if (!is) return false;
  }
  return true;
}

template <class CRS>
inline void crs_save(std::ostream &os, const CRS &crs) {
  crs_wvec(os, crs.enc_qs);
  crs_wmat(os, crs.public_parameter.A);
  crs_wmat(os, crs.public_parameter.D);
  crs_wpod(os, crs.crs_aes_key);
}
// CS is a forwarding reference: an lvalue is copied as before, an rvalue (the
// temporary ensure_crs materialises from its lazy getter) is MOVED into the CRS,
// which saves the 3 s copy of a 15.6M-constraint system on every cold key.
template <class R, class CRS, class CS>
inline bool crs_load(R &is, CRS &crs, CS &&cs) {
  static const bool pt = std::getenv("HECATE_PROOF_TIMING") != nullptr;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto t0 = now();
  if (!crs_rvec(is, crs.enc_qs)) return false;
  auto t1 = now();
  if (!crs_rmat(is, crs.public_parameter.A)) return false;
  if (!crs_rmat(is, crs.public_parameter.D)) return false;
  if (!crs_rpod(is, crs.crs_aes_key)) return false;
  auto t2 = now();
  crs.constraint_system = std::forward<CS>(cs);
  auto t3 = now();
  if (pt) {
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::fprintf(stderr, "[crs-load] enc_qs=%.0fms matrices+key=%.0fms cs-copy=%.0fms\n",
                 ms(t0, t1), ms(t1, t2), ms(t2, t3));
  }
  return true;
}
template <class VK>
inline void vk_save(std::ostream &os, const VK &vk, std::size_t inner) {
  crs_wmat(os, vk.sk.S_T);
  crs_wmat(os, vk.sk.T_mat);
  crs_wprefix(os, vk.A_prefix, inner);
  crs_wprefix(os, vk.B_prefix, inner);
  crs_wprefix(os, vk.C_prefix, inner);
  crs_wvec(os, vk.Z_s);
}
template <class R, class VK>
inline bool vk_load(R &is, VK &vk, std::size_t inner) {
  if (!crs_rmat(is, vk.sk.S_T)) return false;
  if (!crs_rmat(is, vk.sk.T_mat)) return false;
  if (!crs_rprefix(is, vk.A_prefix, inner)) return false;
  if (!crs_rprefix(is, vk.B_prefix, inner)) return false;
  if (!crs_rprefix(is, vk.C_prefix, inner)) return false;
  if (!crs_rvec(is, vk.Z_s)) return false;
  return true;
}

// pread-based reader: the same two-method interface as MmapReader, but the bytes
// enter the process through read(2) instead of page faults on a file mapping.
//
// Measured on the ZHE key store (2x Micron 7450 under LVM): a cold `dd` of a
// 31 GB key runs at 4.3 GB/s single-stream and the drives deliver 12.6 GB/s to
// four streams, while the mmap+memcpy loader managed 1.3 GB/s per key -- every
// 4 KB file page is a fault, readahead is per-mapping, and the parallel copy
// threads contend on the same mapping. So the disks sat at ~30% while crs_load
// was a third of the prover's wall. Large reads are split into contiguous
// per-thread ranges, each looping pread until its range is full; small reads
// (matrices, keys, VK) are one pread. Sequential fadvise up front; DONTNEED on
// what a chunk has consumed so a 30 GB key does not evict the rest of the page
// cache on its way through (that cache is what makes the NEXT key's load warm).
struct FdReader {
  int fd = -1;
  std::size_t off = 0;
  std::size_t end = 0;
  bool ok = true;
  std::string path;  // for per-thread fds (see read)
  static bool pread_all(int fd, char *dst, std::size_t n, std::size_t at) {
    while (n) {
      const ssize_t r = ::pread(fd, dst, n, static_cast<off_t>(at));
      if (r <= 0) return false;
      dst += r; n -= static_cast<std::size_t>(r); at += static_cast<std::size_t>(r);
    }
    return true;
  }
  FdReader &read(char *dst, std::streamsize n) {
    const std::size_t nn = static_cast<std::size_t>(n);
    if (!ok || off + nn > end) { ok = false; return *this; }
#ifdef _OPENMP
    // Large block: T contiguous streams, ONE FD PER STREAM. Readahead state is
    // per open file, so several threads pread-ing different offsets through a
    // shared fd defeat it -- measured: 11 threads on one fd loaded a 30 GB key
    // in 58 s (worse than the 24 s mmap path); each stream on its own fd keeps
    // its own sequential window. T defaults to 4 (the drives peak at ~4 streams,
    // HECATE_CRS_LOAD_THREADS overrides); each stream reads in 16 MB pieces and
    // drops what it has consumed from the page cache.
    if (nn >= (std::size_t(256) << 20)) {
      static const int T = [] {
        const char *e = std::getenv("HECATE_CRS_LOAD_THREADS");
        const int v = e ? std::atoi(e) : 4;
        return v > 0 ? v : 4;
      }();
      const std::size_t per = (nn + T - 1) / T;
      bool all = true;
      #pragma omp parallel for num_threads(T) schedule(static) reduction(&& : all)
      for (int t = 0; t < T; ++t) {
        const std::size_t o0 = std::min(nn, static_cast<std::size_t>(t) * per);
        const std::size_t o1 = std::min(nn, o0 + per);
        if (o0 >= o1) continue;
        const int tfd = ::open(path.c_str(), O_RDONLY);
        if (tfd < 0) { all = false; continue; }
        ::posix_fadvise(tfd, static_cast<off_t>(off + o0), static_cast<off_t>(o1 - o0),
                        POSIX_FADV_SEQUENTIAL);
        constexpr std::size_t kPiece = std::size_t(16) << 20;
        bool good = true;
        for (std::size_t o = o0; o < o1 && good; o += kPiece) {
          const std::size_t len = std::min(kPiece, o1 - o);
          good = pread_all(tfd, dst + o, len, off + o);
          if (good) ::posix_fadvise(tfd, static_cast<off_t>(off + o),
                                    static_cast<off_t>(len), POSIX_FADV_DONTNEED);
        }
        ::close(tfd);
        all = all && good;
      }
      ok = all;
      off += nn;
      return *this;
    }
#endif
    ok = pread_all(fd, dst, nn, off);
    off += nn;
    return *this;
  }
  FdReader &skip(std::streamsize n) {
    const std::size_t nn = static_cast<std::size_t>(n);
    if (!ok || off + nn > end) { ok = false; return *this; }
    off += nn;
    return *this;
  }
  bool at_end() const { return off == end; }
  explicit operator bool() const { return ok; }
};

// Combined: the file parsed as a proving key but has bytes after it -- a key
// written before the .crs/.vk split, with the vk (and sk) still at its tail.
enum class CrsLoad { Ok, Failed, Combined };

// Load the proving key from `path`, and nothing else.
template <class CRS, class CS>
inline CrsLoad load_crs_only(const std::string &path, CRS &crs, CS &&cs) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return CrsLoad::Failed;
  struct stat st;
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return CrsLoad::Failed;
  }
  const std::size_t n = static_cast<std::size_t>(st.st_size);
  // HECATE_CRS_LOAD_MMAP=1 keeps the old page-fault path (A/B, fallback).
  static const bool use_mmap = [] {
    const char *e = std::getenv("HECATE_CRS_LOAD_MMAP");
    return e && *e && std::strcmp(e, "0") != 0;
  }();
  bool ok = false, at_end = false;
  if (!use_mmap) {
    ::posix_fadvise(fd, 0, static_cast<off_t>(n), POSIX_FADV_SEQUENTIAL);
    FdReader r{fd, 0, n, true, path};
    ok = crs_load(r, crs, std::forward<CS>(cs));
    at_end = r.at_end();
    ::close(fd);
  } else {
    void *p = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return CrsLoad::Failed;
    ::madvise(p, n, MADV_SEQUENTIAL);
    ::madvise(p, n, MADV_WILLNEED);
    MmapReader r{static_cast<const char *>(p), static_cast<const char *>(p) + n,
                 true};
    ok = crs_load(r, crs, std::forward<CS>(cs));
    at_end = r.at_end();
    ::munmap(p, n);
  }
  if (!ok) return CrsLoad::Failed;
  return at_end ? CrsLoad::Ok : CrsLoad::Combined;
}

// Write `dst` through a .tmp sibling and rename(2), so a reader never sees a
// partial file. False (and no file) on any write or rename failure.
template <class Body>
inline bool crs_write_atomic(const std::string &dst, Body &&body) {
  const std::string tmp = dst + ".tmp." + std::to_string(::getpid());
  bool ok = false;
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (out) {
      body(out);
      out.flush();
      ok = static_cast<bool>(out);
    }
  }
  if (ok && std::rename(tmp.c_str(), dst.c_str()) == 0) return true;
  std::remove(tmp.c_str());
  return false;
}

// Setup's write of a freshly generated key: the vk to <id>.vk, the proving key to
// <id>.crs. The .vk goes first because the .crs is what makes a key count as
// present, so it must never appear without its verification key.
template <class CRS, class VK>
inline bool save_key_pair(const std::string &crs_path, const CRS &crs,
                          const VK &vk, std::size_t inner) {
  return crs_write_atomic(crs_vk_path(crs_path),
                          [&](std::ostream &o) { vk_save(o, vk, inner); }) &&
         crs_write_atomic(crs_path, [&](std::ostream &o) { crs_save(o, crs); });
}

template <class R, class CRS>
inline bool crs_skip(R &is) {
  using EncQs = typename std::decay<
      decltype(std::declval<const CRS &>().enc_qs)>::type;
  using EncEl = typename EncQs::value_type;
  using MatA = typename std::decay<
      decltype(std::declval<const CRS &>().public_parameter.A.mat)>::type;
  using RowA = typename MatA::value_type;
  using MatD = typename std::decay<
      decltype(std::declval<const CRS &>().public_parameter.D.mat)>::type;
  using RowD = typename MatD::value_type;
  using AesKey = typename std::decay<
      decltype(std::declval<const CRS &>().crs_aes_key)>::type;

  std::uint64_t n = 0;
  if (!crs_rpod(is, n)) return false;
  if (!is.skip(static_cast<std::streamsize>(n * sizeof(EncEl)))) return false;
  if (!crs_rpod(is, n)) return false;
  if (!is.skip(static_cast<std::streamsize>(n * sizeof(RowA)))) return false;
  if (!crs_rpod(is, n)) return false;
  if (!is.skip(static_cast<std::streamsize>(n * sizeof(RowD)))) return false;
  if (!is.skip(static_cast<std::streamsize>(sizeof(AesKey)))) return false;
  return true;
}

// Parse a vk from `path`, which must hold exactly one: an <id>.vk file when
// skip_crs is false, or (skip_crs) a combined pre-split key whose vk follows the
// proving key.
template <class CRS, class VK>
inline bool load_vk_mmap(const std::string &path, VK &vk, std::size_t inner,
                         bool skip_crs) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st;
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return false;
  }
  const std::size_t n = static_cast<std::size_t>(st.st_size);
  void *p = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) return false;
  MmapReader r{static_cast<const char *>(p), static_cast<const char *>(p) + n,
               true};
  bool ok = (!skip_crs || crs_skip<MmapReader, CRS>(r)) && vk_load(r, vk, inner);
  if (ok && !r.at_end()) {
    std::fprintf(stderr,
                 "[crs-plan] vk parse of %s ended %td byte(s) from EOF -- "
                 "file is out of step with the on-disk layout\n",
                 path.c_str(), static_cast<std::ptrdiff_t>(r.end - r.cur));
    ok = false;
  }
  ::munmap(p, n);
  return ok;
}

// Split a combined pre-split key in place: copy the vk at its tail to <id>.vk,
// then truncate the .crs to the proving key alone. Runs in setup (the genonly
// pass), the one place that knows the key's types and statement size. Nothing is
// moved unless the tail parses as exactly one vk.
// Returns 1 if it split the file, 0 if the file holds only a proving key, -1 on error.
template <class CRS, class VK>
inline int split_combined_key(const std::string &crs_path, std::size_t inner) {
  int fd = ::open(crs_path.c_str(), O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return -1;
  }
  const std::size_t n = static_cast<std::size_t>(st.st_size);
  FdReader r{fd, 0, n, true, crs_path};
  if (!crs_skip<FdReader, CRS>(r)) {
    ::close(fd);
    return -1;
  }
  const std::size_t off = r.off;
  if (off == n) {
    ::close(fd);
    return 0;
  }
  {
    VK probe;
    if (!vk_load(r, probe, inner) || !r.at_end()) {
      ::close(fd);
      return -1;
    }
  }
  const bool copied = crs_write_atomic(crs_vk_path(crs_path), [&](std::ostream &o) {
    std::vector<char> buf(std::size_t(16) << 20);
    for (std::size_t at = off; at < n && o;) {
      const std::size_t len = std::min(buf.size(), n - at);
      if (!FdReader::pread_all(fd, buf.data(), len, at)) {
        o.setstate(std::ios::badbit);
        break;
      }
      o.write(buf.data(), static_cast<std::streamsize>(len));
      at += len;
    }
  });
  ::close(fd);
  if (!copied) return -1;
  return ::truncate(crs_path.c_str(), static_cast<off_t>(off)) == 0 ? 1 : -1;
}

inline bool crs_cache_enabled() {
  const char *e = std::getenv("HECATE_CRS_CACHE");
  if (!e || !*e) return true;
  return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
           std::strcmp(e, "off") == 0 || std::strcmp(e, "no") == 0);
}
// RSS of this process in bytes, for the malloc_trim accounting below. Local copy so
// this header stays independent of the sink's own probe.
inline std::size_t crs_rss_bytes_probe() {
  std::ifstream f("/proc/self/statm");
  long total = 0, resident = 0;
  if (f >> total >> resident)
    return static_cast<std::size_t>(resident) *
           static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  return 0;
}

inline std::string crs_cache_dir() {
  const char *h = std::getenv("HOME");
  std::string d = std::string(h ? h : ".") + "/.hevm/vfhe-crs";
  ::mkdir((std::string(h ? h : ".") + "/.hevm").c_str(), 0755);
  ::mkdir(d.c_str(), 0755);
  return d;
}

template <typename FieldT>
inline std::uint64_t crs_hash_cs(
    const libsnark::r1cs_constraint_system<FieldT> &cs) {
  std::uint64_t h = 1469598103934665603ULL;
  auto mix = [&](const void *p, std::size_t n) {
    const unsigned char *b = reinterpret_cast<const unsigned char *>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ULL;
    }
  };
  std::uint64_t nc = cs.constraints.size();
  mix(&nc, 8);
  std::uint64_t pi = cs.primary_input_size;
  mix(&pi, 8);
  for (const auto &con : cs.constraints) {
    const libsnark::linear_combination<FieldT> *lcs[3] = {&con.a, &con.b,
                                                          &con.c};
    for (const auto *lc : lcs) {
      std::uint64_t nt = lc->terms.size();
      mix(&nt, 8);
      for (const auto &t : lc->terms) {
        std::uint64_t idx = t.index;
        mix(&idx, 8);
        mix(&t.coeff, sizeof(FieldT));
      }
    }
  }
  return h;
}

// Version-2 drift hash: the same per-constraint mixing as crs_hash_cs, but over
// a FIXED 64-way split of the constraint list so the chunks can hash in
// parallel, then chained in order. FNV-1a is inherently sequential, and the
// serial v1 over a 15.6M-constraint key-switch board is ~3 s on EVERY cold key
// load (rotate keys are used once each, so that is every rotate proof). The
// chunk count is a constant, not the thread count, so the value is the same on
// any machine. Written to .meta as `fnv2_cs`; keys generated before it exists
// are checked once with v1 and upgraded in place (see ensure_crs).
template <typename FieldT>
inline std::uint64_t crs_hash_cs_v2(
    const libsnark::r1cs_constraint_system<FieldT> &cs) {
  constexpr std::size_t kChunks = 64;
  const std::size_t nc = cs.constraints.size();
  const std::size_t per = (nc + kChunks - 1) / kChunks;
  std::uint64_t part[kChunks];
  #pragma omp parallel for schedule(static)
  for (std::size_t c = 0; c < kChunks; ++c) {
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void *p, std::size_t n) {
      const unsigned char *b = reinterpret_cast<const unsigned char *>(p);
      for (std::size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
      }
    };
    const std::size_t lo = std::min(nc, c * per), hi = std::min(nc, lo + per);
    for (std::size_t i = lo; i < hi; ++i) {
      const auto &con = cs.constraints[i];
      const libsnark::linear_combination<FieldT> *lcs[3] = {&con.a, &con.b, &con.c};
      for (const auto *lc : lcs) {
        std::uint64_t nt = lc->terms.size();
        mix(&nt, 8);
        for (const auto &t : lc->terms) {
          std::uint64_t idx = t.index;
          mix(&idx, 8);
          mix(&t.coeff, sizeof(FieldT));
        }
      }
    }
    part[c] = h;
  }
  std::uint64_t h = 1469598103934665603ULL;
  auto mix = [&](const void *p, std::size_t n) {
    const unsigned char *b = reinterpret_cast<const unsigned char *>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ULL;
    }
  };
  std::uint64_t n64 = nc;
  mix(&n64, 8);
  std::uint64_t pi = cs.primary_input_size;
  mix(&pi, 8);
  for (std::size_t c = 0; c < kChunks; ++c) mix(&part[c], 8);
  return h;
}

// Insert `fnv2_cs <v2>` after the `fnv_cs` line of a .meta, atomically.
inline void crs_meta_add_fnv2(const std::string &mpath, std::uint64_t fnv2) {
  std::ifstream in(mpath);
  if (!in) return;
  std::string out, line;
  bool done = false;
  while (std::getline(in, line)) {
    out += line;
    out += '\n';
    if (!done && line.rfind("fnv_cs ", 0) == 0) {
      out += "fnv2_cs " + std::to_string(fnv2) + "\n";
      done = true;
    }
  }
  in.close();
  if (!done) return;
  const std::string tmp = mpath + ".tmp." + std::to_string(::getpid());
  {
    std::ofstream o(tmp, std::ios::trunc);
    if (!o) return;
    o << out;
  }
  std::rename(tmp.c_str(), mpath.c_str());
}

// The load lock for one key slot (a ProverContext's crs member), see ensure_crs.
// Slots are long-lived statics, so the map only grows with the number of shapes.
inline std::mutex &crs_slot_mutex(const void *slot) {
  static std::mutex map_mtx;
  static std::unordered_map<const void *, std::unique_ptr<std::mutex>> by_slot;
  std::lock_guard<std::mutex> lk(map_mtx);
  auto &m = by_slot[slot];
  if (!m) m = std::make_unique<std::mutex>();
  return *m;
}

// The constraint system is taken LAZILY (a callable returning it), because
// libsnark's protoboard::get_constraint_system() returns BY VALUE: every call site
// used to copy the whole R1CS (15.6M constraints for a 2^14 rotate board, several
// GB, 4-5 s) as the argument expression, and on a resident key ensure_crs returned
// without looking at it. Now the copy is made only on the load/generate path.
template <typename ppT, typename cpT, typename Params, class CRS, class VK,
          class CsFn>
inline void ensure_crs(std::unique_ptr<CRS> &crs, std::unique_ptr<VK> &vk,
                       CsFn &&cs_fn, const ConnectSpec *ports = nullptr,
                       std::function<void()> *on_evict = nullptr) {
  // on_evict: extra per-context state to drop when this key is evicted (the
  // cached key-switch board, see ProverContext). Called BEFORE the CRS/VK reset.
  struct ResidencyGuard {
    std::unique_ptr<CRS> *crs;
    std::unique_ptr<VK> *vk;
    std::function<void()> *on_evict;
    ~ResidencyGuard() {
      if (!g_crs_residency_hook || !*crs || g_current_crs_id.empty()) return;
      try {
        auto c = crs;
        auto v = vk;
        auto e = on_evict;
        g_crs_residency_hook(g_current_crs_id, [c, v, e] {
          if (e && *e) (*e)();
          c->reset();
          v->reset();
        });
      } catch (...) {
      }
    }
  } _residency_guard{&crs, &vk, on_evict};

  // One loader at a time. `crs` is a magic-static ProverContext member shared by
  // every thread that proves against this shape, so the `if (crs) return;` below is
  // both the fast path and a read of state another thread may be mid-write on.
  // Taking the lock BEFORE the check makes the warm path an ordered read (a mutex
  // acquire against seconds of proving) and stops two workers loading the same key
  // twice on the cold path.
  //
  // Declared AFTER _residency_guard on purpose: destruction is reverse order, so the
  // lock is released before the residency hook runs. The hook calls back out to the
  // scheduler's eviction callback, and holding this across it would invite a
  // lock-order inversion.
  //
  // ONE LOCK PER KEY SLOT (&crs), not per call site. This used to be a function-local
  // static, which is one mutex per template INSTANTIATION -- and every call site
  // passes its own lambda type for cs_fn, so two different call sites loading the
  // same ctx.crs on two threads (HECATE_SERVER_THREADS >= 2) held different mutexes
  // and loaded into one unique_ptr at once: SIGSEGV in crs_prefault (seen 2026-10-20
  // with a read-ahead LOAD beside a PROVE). Keyed by slot, a load of one key never
  // waits behind an unrelated key's 15 s load.
  std::lock_guard<std::mutex> _ensure_lk(crs_slot_mutex(&crs));

  if (crs) return;
  auto cs = cs_fn();  // the one copy, only when we actually load or generate
  if (std::getenv("HECATE_FNV_PROBE")) {
    std::fprintf(stderr,
                 "[fnv-probe] p_int=%llu constraints=%zu inputs=%zu fnv=%llu\n",
                 (unsigned long long)Params::p_int,
                 (std::size_t)cs.constraints.size(),
                 (std::size_t)cs.primary_input_size,
                 (unsigned long long)crs_hash_cs(cs));
    throw crs_genonly_done{};
  }
  const std::size_t inner = cs.primary_input_size + 1;

  if (crs_plan_dir() && !g_current_crs_id.empty()) {
    crs_mkdir_p(std::string(crs_plan_dir()) + "/" + crs_plan_backend());
    const std::string ppath = crs_plan_path(g_current_crs_id);
    const std::string mpath = ppath + ".meta";
    if (g_crs_presence_probe) {
      struct ::stat _st;
      if (::stat(ppath.c_str(), &_st) == 0 && _st.st_size > 0) throw crs_genonly_done{};
      throw crs_missing_at_load{};
    }
    // v2 (parallel, ~0.3 s) is what the load path checks against; v1 (serial,
    // ~3 s on a key-switch board) is computed only where it is still needed:
    // keygen writes both, and a .meta that predates v2 is checked with v1 once
    // and then carries v2 from there on.
    const std::uint64_t fnv2 = crs_hash_cs_v2(cs);
    std::uint64_t fnv_v1_cache = 0;
    auto fnv_v1 = [&]() -> std::uint64_t {
      if (!fnv_v1_cache) fnv_v1_cache = crs_hash_cs(cs);
      return fnv_v1_cache;
    };
    if (crs_genonly_enabled()) {
      const std::uint64_t fnv = fnv_v1();
      auto write_meta = [&] {
        std::ofstream mo(mpath, std::ios::trunc);
        mo << "crs_id " << g_current_crs_id << "\nfnv_cs " << fnv
           << "\nfnv2_cs " << fnv2
           << "\nconstraints " << cs.constraints.size() << "\np_int "
           << (unsigned long long)Params::p_int << "\n";
        if (ports && ports->valid) mo << connect_serialize(*ports);
      };
      // A genonly pass only needs to know whether the key is ON DISK -- it is not going
      // to prove with it. Deserializing to answer that is enormously expensive: at
      // N=2^14 a relin/rotate key is 29.6 GB, and the relin job carries all 8 limbs in
      // ONE process, so confirming keys we already had meant a 216 GB single-threaded
      // read and 293 GB resident, silently, for ten minutes per job. That -- not the
      // region boards -- is what made region keygen look hung with idle GPUs.
      //
      // Nothing below needs the loaded key: write_meta() records the crs_id, the fnv of
      // the CONSTRAINT SYSTEM, the constraint count, p_int and the ports, all of which
      // are in hand already. So stat the file instead, exactly as the flat-cache branch
      // further down already does. Keys are published by rename(2) from a .tmp sibling,
      // so a non-empty file is a complete file; a stale/mismatched one is still caught
      // by the fnv check against the meta, which is what that check is for.
      {
        struct ::stat _st;
        if (::stat(ppath.c_str(), &_st) == 0 && _st.st_size > 0) {
          std::ifstream mi(mpath);
          std::string mk, mv;
          std::uint64_t recorded = 0;
          while (mi >> mk >> mv)
            if (mk == "fnv_cs") recorded = std::strtoull(mv.c_str(), nullptr, 10);
          if (recorded != 0 && recorded != fnv) {
            std::cerr << "[crs-plan] exists " << ppath
                      << " but its meta records fnv=" << recorded << " != " << fnv
                      << " -- leaving the meta alone (key/board mismatch)\n";
          } else {
            const int split = split_combined_key<CRS, VK>(ppath, inner);
            if (split < 0) {
              std::cerr << "[crs-plan] FATAL could not split the vk out of " << ppath
                        << " -- the file is neither a proving key nor a proving key"
                           " followed by one vk; re-bake it\n";
              std::abort();
            }
            if (split > 0)
              std::cerr << "[crs-plan] split vk out of " << ppath << " -> "
                        << crs_vk_path(ppath) << "\n";
            else if (::stat(crs_vk_path(ppath).c_str(), &_st) != 0)
              std::cerr << "[crs-plan] WARNING " << ppath << " has no "
                        << crs_vk_path(ppath)
                        << " beside it -- proofs under this key cannot be verified;"
                           " re-bake it\n";
            write_meta();
            std::cerr << "[crs-plan] exists " << ppath << " (meta refreshed"
                      << (ports && ports->valid ? ", ports" : ", no ports")
                      << ", not loaded)\n";
          }
          throw crs_genonly_done{};
        }
      }
      crs = std::make_unique<CRS>();
      vk = std::make_unique<VK>();
      libsnark::r1cs_lattice_snark_generator<ppT, cpT, Params>(cs, *crs, *vk);
      if (!save_key_pair(ppath, *crs, *vk, inner)) {
        std::cerr << "[crs-plan] FATAL could not write " << ppath << " / "
                  << crs_vk_path(ppath) << " (disk full or unwritable?)\n";
        std::abort();
      }
      write_meta();
      std::cerr << "[crs-plan] generated " << ppath << " (fnv=" << fnv << ")\n";
      // GENONLY: the key is on disk and this process will never prove with it, so
      // drop it now. Without this the caller's ProverContext keeps the IN-MEMORY
      // CRS alive, and that is far larger than the file: the file stores the AES
      // seed while memory holds the EXPANDED A matrix (~95 GB for a 262k-constraint
      // region board whose key is 1.4 GB). ResidencyGuard below then hands it to a
      // registry whose evictions are driven by the PROVING scheduler, which never
      // runs in a genonly pass -- so nothing ever frees it and every key is
      // retained. Measured across 18 region keys: RSS climbed 0.013 -> 205 GB, and
      // the same pattern at K=1024 reached 600 GB before the host died.
      // Resetting also makes ResidencyGuard's `!*crs` check short-circuit, so the
      // key is never registered as resident in the first place.
      crs.reset();
      vk.reset();
      // ...and hand the arena back to the OS. Resetting above FREES the CRS, but
      // glibc keeps large freed blocks in its arena rather than returning them, so
      // RSS stays high and is indistinguishable from a leak in /proc. Measured: RSS
      // at the start of each region key climbed 0.28 -> 201 -> 331 -> 362 GB even
      // with the reset in place. malloc_trim releases the free top-of-heap, which is
      // what makes a multi-key generation run flat rather than merely slower.
#if defined(__GLIBC__)
      {
        const std::size_t _before = crs_rss_bytes_probe();
        ::malloc_trim(0);
        const std::size_t _after = crs_rss_bytes_probe();
        std::cerr << "[crs-plan] malloc_trim rss " << (_before / 1073741824.0)
                  << "GB -> " << (_after / 1073741824.0) << "GB\n";
      }
#endif
      throw crs_genonly_done{};
    }
    // FNV BEFORE THE LOAD, NOT AFTER.
    //
    // This check used to run after the key load, which meant a key whose
    // constraint system had drifted was never diagnosed: the load itself was handed
    // a `cs` of one shape and a file of another, and it died first. The bootstrap's
    // 34 stale rescale keys (crs_id says __u56__, board baked at u_bits=28 by an
    // older libLATTIGO_HEVM.so) reached it as `std::bad_alloc` inside the loader --
    // the sizes come off the file, so a mismatched pair asks for a nonsense
    // allocation -- and the caller then reported the NEXT limb as "missing CRS"
    // even though that file was present and readable. Two misleading messages for
    // one recoverable condition, and the guard that names it exactly was two lines
    // below, unreachable. Reading the meta first costs one small file read per key
    // and turns the whole class into "re-bake this key".
    std::uint64_t recorded = 0, recorded2 = 0;
    {
      std::ifstream mi(mpath);
      std::string key, val;
      while (mi >> key >> val) {
        if (key == "fnv_cs") recorded = std::strtoull(val.c_str(), nullptr, 10);
        if (key == "fnv2_cs") recorded2 = std::strtoull(val.c_str(), nullptr, 10);
      }
    }
    // Prefer the v2 record. A meta without one is from before v2 existed: check
    // it the old way exactly once, then write v2 in so the next load is cheap.
    std::uint64_t fnv = fnv2;
    if (recorded2 != 0) {
      recorded = recorded2;
    } else if (recorded != 0) {
      fnv = fnv_v1();
      if (recorded == fnv) crs_meta_add_fnv2(mpath, fnv2);
    }
    if (recorded != 0 && recorded != fnv) {
      std::cerr << "[crs-plan] FATAL fnv mismatch for crs_id=" << g_current_crs_id
                << " expected=" << recorded << " got=" << fnv
                << " (constraint system drifted from the planned CRS -- this key is\n"
                   "  STALE: re-bake it, do not re-use it) at " << ppath << "\n";
      std::abort();
    }
    // The proving key only: vk stays null on the proving path.
    crs = std::make_unique<CRS>();
    const auto _plan_load_t0 = std::chrono::steady_clock::now();
    const CrsLoad loaded = load_crs_only(ppath, *crs, std::move(cs));
    if (loaded == CrsLoad::Combined) {
      std::cerr << "[crs-plan] FATAL " << ppath
                << " still carries its verification key (a key written before the"
                   " .crs/.vk split). The prover must not hold the vk: re-run the"
                   " keygen stage (HECATE_CRS_GENONLY=1) over this key store to split"
                   " it, then keep the .vk files with the verifier.\n";
      std::abort();
    }
    if (loaded != CrsLoad::Ok) {
      // The fnv above already cleared drift, so a failure here is the file itself.
      struct ::stat _st;
      const bool present = ::stat(ppath.c_str(), &_st) == 0;
      std::cerr << "[crs-plan] FATAL "
                << (present ? "unreadable CRS (file present, "
                            : "missing CRS (no file, ")
                << "crs_id=" << g_current_crs_id
                << " backend=" << crs_plan_backend() << ") at " << ppath
                << (present ? " -- truncated or written by an incompatible build\n"
                            : " -- pre-generate it first (vfhe_crs_plan_gen / vfhe_crs_gen)\n");
      std::abort();
    }
    g_crs_load_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - _plan_load_t0).count());
    {
      struct ::stat _bs;
      g_crs_last_resident_bytes =
          (::stat(ppath.c_str(), &_bs) == 0 && _bs.st_size > 0)
              ? static_cast<std::uint64_t>(_bs.st_size) : 0;
    }
    std::cerr << "[crs-plan] loaded " << ppath << " (fnv ok)\n";
    return;
  }

  std::string path;
  if (crs_cache_enabled()) {
    path = crs_cache_dir() + "/" + std::to_string((unsigned long long)Params::p_int) +
           "_" + std::to_string((unsigned long long)Params::q_log) + "_" +
           std::to_string(crs_hash_cs(cs)) + ".crs";
    if (g_crs_presence_probe) {
      struct ::stat _st;
      if (::stat(path.c_str(), &_st) == 0 && _st.st_size > 0) throw crs_genonly_done{};
      throw crs_missing_at_load{};
    }
    if (crs_genonly_enabled()) {
      struct ::stat _st;
      if (::stat(path.c_str(), &_st) == 0 && _st.st_size > 0) {
        const int split = split_combined_key<CRS, VK>(path, inner);
        if (split < 0) {
          std::cerr << "[crs-cache] FATAL could not split the vk out of " << path
                    << " -- re-bake it\n";
          std::abort();
        }
        if (split > 0)
          std::cerr << "[crs-cache] split vk out of " << path << "\n";
        throw crs_genonly_done{};
      }
    }
    crs = std::make_unique<CRS>();
    const auto _crs_t0 = std::chrono::steady_clock::now();
    const CrsLoad loaded = load_crs_only(path, *crs, cs);
    if (loaded == CrsLoad::Combined) {
      std::cerr << "[crs-cache] FATAL " << path
                << " still carries its verification key (a key written before the"
                   " .crs/.vk split). Re-run the keygen stage (HECATE_CRS_GENONLY=1)"
                   " to split it; the prover must not hold the vk.\n";
      std::abort();
    }
    if (loaded == CrsLoad::Ok) {
      const auto _crs_dt = std::chrono::steady_clock::now() - _crs_t0;
      g_crs_load_ns += static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(_crs_dt).count());
      const long _crs_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(_crs_dt).count();
      std::cerr << "[timing] crs_load(mmap) = " << _crs_ms << " ms  " << path << "\n";
      {
        struct ::stat _bs;
        g_crs_last_resident_bytes =
            (::stat(path.c_str(), &_bs) == 0 && _bs.st_size > 0)
                ? static_cast<std::uint64_t>(_bs.st_size) : 0;
      }
      // Same release as the generate branch: a genonly pass that merely CONFIRMED an
      // existing key has no use for it in memory either, and keeping it resident is
      // what turned "walk the plan" into a run that accumulated every key it touched.
      if (crs_genonly_enabled()) {
        crs.reset();
        throw crs_genonly_done{};
      }
      return;
    }
    crs = std::make_unique<CRS>();
    vk = std::make_unique<VK>();
  } else {
    if (g_crs_presence_probe) throw crs_missing_at_load{};  // no key store at all
    crs = std::make_unique<CRS>();
    vk = std::make_unique<VK>();
  }
  if (!crs_genonly_enabled()) {
    std::cerr << "[crs] FATAL missing CRS at prove time (p_int="
              << (unsigned long long)Params::p_int << " fnv=" << crs_hash_cs(cs)
              << (path.empty() ? std::string(" no-cache-dir")
                               : (std::string(" ") + path))
              << ") -- on-demand generation is disabled (untrusted-prover model); "
                 "pre-generate every CRS in the trusted setup phase "
                 "(HECATE_CRS_GENONLY=1) and point the prover at that store.\n";
    std::abort();
  }
  libsnark::r1cs_lattice_snark_generator<ppT, cpT, Params>(cs, *crs, *vk);
  if (!path.empty()) {
    if (save_key_pair(path, *crs, *vk, inner))
      std::cerr << "[crs-cache] saved " << path << " + " << crs_vk_path(path) << "\n";
    else
      std::cerr << "[crs-cache] save FAILED for " << path << " (kept no partial)\n";
  }
  if (crs_genonly_enabled()) throw crs_genonly_done{};
}

}

#endif
