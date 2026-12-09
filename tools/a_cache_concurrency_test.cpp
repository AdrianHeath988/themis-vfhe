// Contrived concurrency stress test for the shared A-matrix cache.
//
// WHAT IT IS FOR. The prover keeps ONE ~9 GB device A buffer keyed on
// (keys, mask, rows, coeffs), reused across proofs. Serving several proofs at once
// from worker threads means several threads reach that single buffer, and its reuse
// rule -- "keep the existing buffer when the new A fits it" -- means a thread can
// legitimately re-fill a buffer another thread is still reading. That is precisely
// the pattern this tree has been bitten by before: region_ablation.py disables
// HECATE_A_CACHE because "a relin proof scheduled after a region proof hits that
// path and dies with an illegal memory access", and evict_crs records the same for
// eviction. So the lock added around acquire+launch+sync needs a test that provokes
// exactly that interleaving rather than hoping an end-to-end run trips it.
//
// WHAT IT DOES. N threads x R iterations, each picking a shape at random from a set
// that deliberately mixes SMALL (region-like) and LARGE (relin-like) dimensions, so
// the fits-in-existing-buffer branch and the realloc branch both fire under
// contention. After each acquire, still holding the lock, it asserts the cache
// actually describes the shape THIS thread asked for -- a cross-thread clobber shows
// up as a mismatch here rather than as a corrupt proof three layers up.
//
// It does NOT prove the whole prover is thread-safe; it covers the one resource this
// change made shared. Run it under compute-sanitizer for the memory-safety half.
//
//   ./build/bin/a_cache_concurrency_test [threads] [iters]

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "lwe/snark/r1cs_lattice_snark.hpp"

namespace {

struct Shape {
  const char *name;
  std::size_t rows;    // "index" in acquire's terms
  std::size_t coeffs;  // total_coeffs_a
};

// Mixed on purpose: the small ones fit inside a buffer the big ones allocated, which
// is the reuse branch; going back up forces a realloc while other threads are live.
const Shape kShapes[] = {
    {"region-small", 64, 512},
    {"rescale-mid", 128, 1024},
    {"relin-large", 512, 4096},
    {"region-tiny", 32, 256},
    {"relin-huge", 1024, 8192},
};

std::atomic<long> g_acquired{0}, g_null{0}, g_mismatch{0};

}  // namespace

int main(int argc, char **argv) {
  const int nthreads = argc > 1 ? std::atoi(argv[1]) : 8;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 200;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    std::fprintf(stderr, "[a-cache-test] SKIP: no CUDA device\n");
    return 0;
  }
  // Round keys are read by the A generator; contents are irrelevant to the cache
  // bookkeeping under test, only that the pointer is a valid device allocation.
  std::uint32_t *d_keys = nullptr;
  if (cudaMalloc(&d_keys, 256 * sizeof(std::uint32_t)) != cudaSuccess) {
    std::fprintf(stderr, "[a-cache-test] SKIP: cudaMalloc failed\n");
    return 0;
  }
  cudaMemset(d_keys, 0x5a, 256 * sizeof(std::uint32_t));

  std::fprintf(stderr, "[a-cache-test] %d threads x %d iters over %zu shapes\n",
               nthreads, iters, sizeof(kShapes) / sizeof(kShapes[0]));

  std::vector<std::thread> ts;
  for (int t = 0; t < nthreads; ++t) {
    ts.emplace_back([t, iters, d_keys] {
      std::mt19937 rng(1234u + static_cast<unsigned>(t));
      std::uniform_int_distribution<int> pick(
          0, static_cast<int>(sizeof(kShapes) / sizeof(kShapes[0])) - 1);
      const std::uint32_t host_keys[60] = {0};
      for (int i = 0; i < iters; ++i) {
        const Shape &s = kShapes[pick(rng)];
        const std::uint64_t mask[4] = {0xffffffffull, 0, 0, 0};
        // Same discipline the prover now follows: hold the lock across acquire and
        // everything that reads the returned pointer.
        //
        // NEGATIVE CONTROL: A_CACHE_TEST_NOLOCK=1 runs the identical loop without
        // the lock. A concurrency test that only ever passes is worthless -- this is
        // how we know the detector can see the failure it claims to rule out. The
        // unlocked arm is EXPECTED to report clobbers at >1 thread.
        static const bool nolock = std::getenv("A_CACHE_TEST_NOLOCK") != nullptr;
        std::unique_lock<std::mutex> lk(libsnark::a_cache_mutex(), std::defer_lock);
        if (!nolock) lk.lock();
        void *d_A = libsnark::a_matrix_acquire(host_keys, mask, s.rows, s.coeffs,
                                               /*big=*/false,
                                               /*reserve_bytes=*/0, d_keys);
        if (!d_A) {
          ++g_null;  // legitimate: acquire declines when A will not fit
        } else {
          ++g_acquired;
          // Under the lock the cache MUST still describe this thread's request.
          // elem_bytes mirrors a_matrix_acquire's own `big ? 32 : 16`; passing
          // anything else makes matches() fail unconditionally and the test cries
          // clobber on every acquire, contention or not.
          if (!libsnark::a_cache().matches(host_keys, mask, s.rows, s.coeffs,
                                           /*elem_bytes=*/16)) {
            ++g_mismatch;
            std::fprintf(stderr,
                         "[a-cache-test] CLOBBER: thread %d asked %s (%zux%zu) but "
                         "the cache holds another shape\n",
                         t, s.name, s.rows, s.coeffs);
          }
          cudaDeviceSynchronize();
        }
        if (lk.owns_lock()) lk.unlock();
      }
    });
  }
  for (auto &th : ts) th.join();

  const cudaError_t err = cudaGetLastError();
  std::fprintf(stderr,
               "[a-cache-test] acquired=%ld declined=%ld clobbers=%ld cuda=%s\n",
               g_acquired.load(), g_null.load(), g_mismatch.load(),
               cudaGetErrorString(err));
  const bool ok = g_mismatch.load() == 0 && err == cudaSuccess;
  std::fprintf(stderr, "[a-cache-test] %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
