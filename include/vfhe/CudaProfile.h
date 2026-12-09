// HECATE_CUDA_PROF=1 — how much of a proof is CUDA bookkeeping rather than compute.
//


#ifndef VFHE_CUDA_PROFILE_H
#define VFHE_CUDA_PROFILE_H

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace vfhe {
namespace cudaprof {

struct Totals {
  double malloc_ms = 0, free_ms = 0, memcpy_ms = 0, sync_ms = 0, ssync_ms = 0;
  long n_malloc = 0, n_free = 0, n_memcpy = 0, n_sync = 0, n_ssync = 0;
  unsigned long long malloc_bytes = 0, memcpy_bytes = 0;
  double total_ms() const {
    return malloc_ms + free_ms + memcpy_ms + sync_ms + ssync_ms;
  }
};

inline bool enabled() {
  static const bool v = std::getenv("HECATE_CUDA_PROF") != nullptr;
  return v;
}

// Accumulate into ONE global under a mutex, not into per-thread objects the dump
// reads later. The first version kept a registry of pointers to thread_local
// Totals; any thread that exited before the atexit dump left a dangling pointer,
// and dump() duly read freed memory -- reporting 1.06e14 memcpys and negative sync
// counts. A lock per CUDA call is ~10k locks over a whole run against calls that
// take microseconds each, which is not a cost worth a correctness risk.
inline std::mutex &acc_mutex() {
  static std::mutex m;
  return m;
}
inline Totals &acc() {
  static Totals t;
  return t;
}
inline std::size_t &acc_threads() {
  static std::size_t n = 0;
  return n;
}
// Counts a thread the first time it records anything.
inline void note_thread() {
  static thread_local bool counted = false;
  if (counted) return;
  counted = true;
  ++acc_threads();
}

inline void dump() {
  if (!enabled()) return;
  std::lock_guard<std::mutex> lk(acc_mutex());
  const Totals &t = acc();
  if (t.total_ms() == 0 && t.n_malloc == 0) return;
  std::fprintf(stderr,
               "[cuda-prof] threads=%zu  malloc %.2fs/%ld (%.1f GB)  free %.2fs/%ld  "
               "memcpy %.2fs/%ld (%.1f GB)  devsync %.2fs/%ld  STREAMSYNC %.2fs/%ld  "
               "BLOCKING TOTAL %.2fs\n",
               acc_threads(), t.malloc_ms / 1000.0, t.n_malloc,
               t.malloc_bytes / 1e9, t.free_ms / 1000.0, t.n_free,
               t.memcpy_ms / 1000.0, t.n_memcpy, t.memcpy_bytes / 1e9,
               t.sync_ms / 1000.0, t.n_sync, t.ssync_ms / 1000.0, t.n_ssync,
               t.total_ms() / 1000.0);
  std::fflush(stderr);
}

inline void arm_dump() {
  static const bool armed = [] {
    if (enabled()) std::atexit(+[] { dump(); });
    return true;
  }();
  (void)armed;
}

using clk = std::chrono::steady_clock;
inline double since(clk::time_point t0) {
  return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// The wrappers call the REAL entry points; the macros below are defined afterwards
// so these bodies are not themselves redirected.
inline cudaError_t prof_malloc(void **p, std::size_t n) {
  if (!enabled()) return cudaMalloc(p, n);
  arm_dump();
  const auto t0 = clk::now();
  const cudaError_t r = cudaMalloc(p, n);
  const double ms = since(t0);
  std::lock_guard<std::mutex> lk(acc_mutex());
  note_thread();
  acc().malloc_ms += ms;
  ++acc().n_malloc;
  acc().malloc_bytes += n;
  return r;
}

inline cudaError_t prof_free(void *p) {
  if (!enabled()) return cudaFree(p);
  arm_dump();
  const auto t0 = clk::now();
  const cudaError_t r = cudaFree(p);
  const double ms = since(t0);
  std::lock_guard<std::mutex> lk(acc_mutex());
  note_thread();
  acc().free_ms += ms;
  ++acc().n_free;
  return r;
}

inline cudaError_t prof_memcpy(void *dst, const void *src, std::size_t n,
                               cudaMemcpyKind k) {
  if (!enabled()) return cudaMemcpy(dst, src, n, k);
  arm_dump();
  const auto t0 = clk::now();
  const cudaError_t r = cudaMemcpy(dst, src, n, k);
  const double ms = since(t0);
  std::lock_guard<std::mutex> lk(acc_mutex());
  note_thread();
  acc().memcpy_ms += ms;
  ++acc().n_memcpy;
  acc().memcpy_bytes += n;
  return r;
}

inline cudaError_t prof_devsync() {
  if (!enabled()) return cudaDeviceSynchronize();
  arm_dump();
  const auto t0 = clk::now();
  const cudaError_t r = cudaDeviceSynchronize();
  const double ms = since(t0);
  std::lock_guard<std::mutex> lk(acc_mutex());
  note_thread();
  acc().sync_ms += ms;
  ++acc().n_sync;
  return r;
}

// cudaStreamSynchronize was absent from the first probe, and that omission produced
// two wrong conclusions: devsync measured 2.1s, so "the GPUs do almost no work" and
// "this workload is host-bound". A sampling profile then put 18.35% of the whole run
// inside cudaStreamSynchronize -> cuStreamSynchronize. The host waits on the GPU here,
// not in cudaDeviceSynchronize.
inline cudaError_t prof_streamsync(cudaStream_t st) {
  if (!enabled()) return cudaStreamSynchronize(st);
  arm_dump();
  const auto t0 = clk::now();
  const cudaError_t r = cudaStreamSynchronize(st);
  const double ms = since(t0);
  std::lock_guard<std::mutex> lk(acc_mutex());
  note_thread();
  acc().ssync_ms += ms;
  ++acc().n_ssync;
  return r;
}

}  // namespace cudaprof
}  // namespace vfhe

// Redirect the blocking entry points. Declared last so the wrapper bodies above
// still bind to the real CUDA functions.
#define cudaMalloc(p, n) ::vfhe::cudaprof::prof_malloc((void **)(p), (n))
#define cudaFree(p) ::vfhe::cudaprof::prof_free((void *)(p))
#define cudaMemcpy(d, s, n, k) ::vfhe::cudaprof::prof_memcpy((d), (s), (n), (k))
#define cudaDeviceSynchronize() ::vfhe::cudaprof::prof_devsync()
#define cudaStreamSynchronize(s) ::vfhe::cudaprof::prof_streamsync((s))

#endif  // VFHE_CUDA_PROFILE_H
