// Backend-independent streaming GPU prover pool — implementation. See ProverPool.h.
//
// Ported from the Lattigo Go pools (op_prove_pool.go + prover_pool.go) and the
// pure-C++ batch driver (lattigo/proveall/vfhe_prove_tool.cpp), merged into one
// class with config knobs. Spawns each job as a child process via posix_spawn (NOT
// fork() — posix_spawn execs immediately and is safe alongside a co-resident Go
// runtime; the pool is linked into the Lattigo cgo lib), pinned to one GPU via
// CUDA_VISIBLE_DEVICES, work-stealing across one worker thread per GPU.

#include "vfhe/ProverPool.h"
#include "vfhe/ProverPoolC.h"

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern char **environ;

namespace vfhe {

int prover_pool_gpu_count() {
  if (const char *e = std::getenv("HECATE_PROVE_GPUS")) {
    int n = std::atoi(e);
    if (n > 0) return n;
  }
  int n = 0;
  if (FILE *p = ::popen("nvidia-smi -L 2>/dev/null", "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, p))
      if (line[0] == 'G')  // "GPU 0: ..."
        ++n;
    ::pclose(p);
  }
  return n > 0 ? n : 1;
}

ProverPool::ProverPool(std::string toolPath, ProverPoolOpts opts)
    : tool_(std::move(toolPath)), opts_(std::move(opts)) {
  if (opts_.nGPU <= 0) opts_.nGPU = prover_pool_gpu_count();
  if (opts_.nGPU <= 0) opts_.nGPU = 1;
  if (opts_.logToFile && !opts_.logDir.empty()) {
    // mkdir -p (best-effort); child log redirects fail loudly if this didn't take.
    std::string acc;
    for (std::size_t i = 0; i < opts_.logDir.size(); ++i) {
      acc += opts_.logDir[i];
      if (opts_.logDir[i] == '/' || i + 1 == opts_.logDir.size())
        if (!acc.empty() && acc != "/") ::mkdir(acc.c_str(), 0755);
    }
  }
  if (opts_.perGPU <= 0) opts_.perGPU = prover_per_gpu_servers();
  if (opts_.perGPU <= 0) opts_.perGPU = 1;
  // nGPU * perGPU workers, worker i pinned to GPU (i % nGPU). One worker holds one
  // child at a time (it blocks in waitpid), so perGPU is exactly the number of
  // concurrent proofs per device. Round-robin by modulo rather than blocking so
  // that the first nGPU workers -- which start first and get the stagger delay --
  // land on distinct devices.
  const int nWorkers = opts_.nGPU * opts_.perGPU;
  workers_.reserve(static_cast<std::size_t>(nWorkers));
  for (int i = 0; i < nWorkers; ++i)
    workers_.emplace_back([this, i] { worker(i % opts_.nGPU, i / opts_.nGPU); });
  std::fprintf(stderr,
               "[prove-pool] streaming on %d GPU(s) x %d proc = %d concurrent%s\n",
               opts_.nGPU, opts_.perGPU, nWorkers,
               opts_.logToFile ? (" (logs in " + opts_.logDir + ")").c_str() : "");
}

ProverPool::~ProverPool() { wait(); }

void ProverPool::submit(ProveJob job) {
  std::unique_lock<std::mutex> lk(mtx_);
  if (closed_) return;  // dropped after wait(); call sites need no branching
  if (opts_.queueDepth > 0)
    cv_notFull_.wait(lk, [this] {
      return closed_ ||
             static_cast<int>(queue_.size()) < opts_.queueDepth;
    });
  if (closed_) return;
  ++tally_.submitted;
  queue_.push_back(std::move(job));
  cv_notEmpty_.notify_one();
}

ProverTally ProverPool::wait() {
  {
    std::unique_lock<std::mutex> lk(mtx_);
    if (waited_) return tally_;
    waited_ = true;
    closed_ = true;
  }
  cv_notEmpty_.notify_all();
  cv_notFull_.notify_all();
  for (auto &t : workers_)
    if (t.joinable()) t.join();
  return tally_;
}

void ProverPool::worker(int gpu, int slot) {
  // Stagger by GPU so the first big keygens don't all spike at once, and again by
  // slot so the co-resident processes on one device don't start in lockstep either
  // (they would then hit their peak VRAM allocations simultaneously).
  if (opts_.stagger > 0)
    std::this_thread::sleep_for(
        std::chrono::seconds(opts_.stagger * (gpu + slot * opts_.nGPU)));
  for (;;) {
    ProveJob job;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_notEmpty_.wait(lk, [this] { return closed_ || !queue_.empty(); });
      if (queue_.empty()) return;  // closed and drained
      job = std::move(queue_.front());
      queue_.pop_front();
      if (opts_.queueDepth > 0) cv_notFull_.notify_one();
    }
    const bool ok = runOne(gpu, job);
    if (job.remove_after) ::remove(job.file.c_str());
    {
      std::unique_lock<std::mutex> lk(mtx_);
      (ok ? tally_.passed : tally_.failed) += 1;
      const long done = tally_.passed + tally_.failed;
      std::fprintf(stderr, "[prove-pool] gpu%d [%ld/%ld] %s %s\n", gpu, done,
                   tally_.submitted, ok ? "PASS" : "FAIL", job.name.c_str());
    }
  }
}

// runOne spawns `tool_ + job.args` on `gpu`, retrying transient failures.
// Success = child exit 0 (vfhe_prove_tool returns 0 iff every proof verified, or
// in gen-only mode iff every CRS was baked).
bool ProverPool::runOne(int gpu, const ProveJob &job) {
  // argv = [tool, args..., NULL]
  std::vector<char *> argv;
  argv.reserve(job.args.size() + 2);
  argv.push_back(const_cast<char *>(tool_.c_str()));
  for (const auto &a : job.args) argv.push_back(const_cast<char *>(a.c_str()));
  argv.push_back(nullptr);

  // envp = current environ, with CUDA_VISIBLE_DEVICES pinned and HECATE_CRS_CACHE
  // defaulted to 1 (only if the parent didn't set it). All other vars — incl.
  // HECATE_CRS_GENONLY / HECATE_CRS_PLAN_DIR / HECATE_CRS_BACKEND — pass through, so
  // the two-phase gen/prove split is driven entirely by the parent's env.
  const std::string gpuVar = "CUDA_VISIBLE_DEVICES=" + std::to_string(gpu);
  const char *crsEnv = std::getenv("HECATE_CRS_CACHE");
  const std::string crsVar =
      std::string("HECATE_CRS_CACHE=") + (crsEnv ? crsEnv : "1");
  std::vector<std::string> envStore;
  for (char **e = environ; *e; ++e) {
    if (std::strncmp(*e, "CUDA_VISIBLE_DEVICES=", 21) == 0) continue;
    if (!crsEnv && std::strncmp(*e, "HECATE_CRS_CACHE=", 17) == 0) continue;
    envStore.emplace_back(*e);
  }
  envStore.push_back(gpuVar);
  envStore.push_back(crsVar);
  std::vector<char *> envp;
  envp.reserve(envStore.size() + 1);
  for (auto &s : envStore) envp.push_back(const_cast<char *>(s.c_str()));
  envp.push_back(nullptr);

  const std::string logfile =
      opts_.logToFile
          ? (opts_.logDir + "/" + job.name + ".gpu" + std::to_string(gpu) + ".log")
          : std::string();

  for (int attempt = 0; attempt <= opts_.maxRetry; ++attempt) {
    if (attempt > 0) {
      {
        std::unique_lock<std::mutex> lk(mtx_);
        ++tally_.retried;
      }
      std::this_thread::sleep_for(std::chrono::seconds(20 * attempt));
    }

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (opts_.logToFile) {
      // Redirect child stdout+stderr to the per-job log. O_TRUNC each attempt.
      posix_spawn_file_actions_addopen(&fa, 1, logfile.c_str(),
                                       O_WRONLY | O_CREAT | O_TRUNC, 0644);
      posix_spawn_file_actions_adddup2(&fa, 1, 2);
    }
    pid_t pid = 0;
    const int rc = ::posix_spawn(&pid, tool_.c_str(), &fa, nullptr, argv.data(),
                                 envp.data());
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) {
      std::fprintf(stderr, "[prove-pool] gpu%d posix_spawn(%s) failed: %s\n", gpu,
                   tool_.c_str(), std::strerror(rc));
      continue;
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return true;
  }
  return false;
}

}  // namespace vfhe

// ---- C ABI ------------------------------------------------------------------

struct vfhe_pool {
  vfhe::ProverPool impl;
  bool removeAfter;  // pool-level default applied to every submitted job
};

extern "C" {

vfhe_pool *vfhe_pool_new(const char *tool, const char *logdir, int nGPU,
                         int queueDepth, int maxRetry, int stagger,
                         int removeAfter, int logToFile) {
  vfhe::ProverPoolOpts opts;
  opts.nGPU = nGPU;
  opts.queueDepth = queueDepth;
  opts.maxRetry = maxRetry;
  opts.stagger = stagger;
  opts.logDir = logdir ? logdir : "";
  opts.logToFile = logToFile != 0;
  return new vfhe_pool{vfhe::ProverPool(tool ? tool : "", std::move(opts)),
                       removeAfter != 0};
}

void vfhe_pool_submit(vfhe_pool *p, const char *file, const char *name,
                      const char *const *args, int nargs) {
  if (!p) return;
  vfhe::ProveJob job;
  job.file = file ? file : "";
  job.name = name ? name : "";
  job.args.reserve(nargs > 0 ? static_cast<std::size_t>(nargs) : 0);
  for (int i = 0; i < nargs; ++i) job.args.emplace_back(args[i] ? args[i] : "");
  job.remove_after = p->removeAfter;
  p->impl.submit(std::move(job));
}

void vfhe_pool_wait(vfhe_pool *p, long *passed, long *failed, long *retried) {
  if (!p) return;
  const vfhe::ProverTally t = p->impl.wait();
  if (passed) *passed = t.passed;
  if (failed) *failed = t.failed;
  if (retried) *retried = t.retried;
}

void vfhe_pool_free(vfhe_pool *p) { delete p; }

}  // extern "C"
