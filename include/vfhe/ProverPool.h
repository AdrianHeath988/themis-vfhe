// Fork/exec pool over vfhe_prove_tool: workers per GPU, pinned by
// CUDA_VISIBLE_DEVICES, child argv = <tool> <backend> <trace> <bytes> <mod_count>
// <aux> <limb> <topo> ..., with HECATE_CRS_GENONLY / _PLAN_DIR / _BACKEND inherited.
//
#ifndef VFHE_PROVER_POOL_H
#define VFHE_PROVER_POOL_H

#include "vfhe/PrimeCatalogGenerated.h"

#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vfhe {

struct ProveJob {
  std::string file;
  std::string name;
  std::vector<std::string> args;
  bool remove_after = false;
};

struct ProverPoolOpts {
  int nGPU = 0;
  int perGPU = 0;
  int queueDepth = 0;
  int maxRetry = 0;
  int stagger = 0;
  std::string logDir;
  bool logToFile = false;
};

struct ProverTally {
  long passed = 0;
  long failed = 0;
  long retried = 0;
  long submitted = 0;
};

int prover_pool_gpu_count();

inline int prover_per_gpu_servers() {
  int n = ActiveConfig::kPerGpuServers > 0
              ? static_cast<int>(ActiveConfig::kPerGpuServers)
              : 1;
  if (const char *e = std::getenv("HECATE_PER_GPU_SERVERS")) {
    const int v = std::atoi(e);
    if (v > 0) n = v;
  }
  if (const char *g = std::getenv("HECATE_CRS_GENONLY"))
    if (*g && std::strcmp(g, "0") != 0) return 1;
  return n;
}

class ProverPool {
 public:
  ProverPool(std::string toolPath, ProverPoolOpts opts);
  ~ProverPool();

  ProverPool(const ProverPool &) = delete;
  ProverPool &operator=(const ProverPool &) = delete;

  void submit(ProveJob job);

  ProverTally wait();

 private:
  void worker(int gpu, int slot);
  bool runOne(int gpu, const ProveJob &job);

  std::string tool_;
  ProverPoolOpts opts_;
  std::vector<std::thread> workers_;
  std::deque<ProveJob> queue_;
  std::mutex mtx_;
  std::condition_variable cv_notEmpty_;
  std::condition_variable cv_notFull_;
  bool closed_ = false;
  bool waited_ = false;
  ProverTally tally_;
};

}

#endif
