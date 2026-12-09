// vfhe_prove_all — GPU-load-balancing batch driver for the CoeffsToSlots proof set.
//
// The CtoS capture (HECATE_CTOS_DUMP=<dir>) writes one self-describing buffer per op
// (ctos_ks/md/rs/lt/pa_*.bin) plus a manifest (ctos_proofs.manifest) whose every line
// fully specifies ONE proof invocation of the single-proof prover:
//
//   <name> <bytes> <mod_count> <aux> <limb0> <topo0> [<limb1> <topo1> ...]
//
// This driver reads that manifest and runs every line through the existing
// `vfhe_prove_tool` (the out-of-process LatticeZKSink prover), spreading the jobs
// across all visible GPUs so a proof is always running on each device if work
// remains. Each job is pinned to one GPU via CUDA_VISIBLE_DEVICES (one worker thread
// per GPU, work-stealing from a shared queue — when a GPU's proof finishes the worker
// immediately grabs the next, so no GPU idles while jobs are pending). libsnark/CUDA
// global state isn't thread-safe, so each proof runs in its OWN child process (the
// child is the single-proof tool); the driver itself does no CUDA work.
//
// usage: vfhe_prove_all [<dump_dir>]   (default: $HECATE_CTOS_DUMP, else ".")
// env:   HECATE_PROVE_GPUS   override the GPU count (else parsed from nvidia-smi -L)
//        HECATE              repo root (locates build/bin/vfhe_prove_tool)
//        HECATE_CRS_CACHE    forwarded to children (CRS disk cache; recommended =1)
//        HECATE_CRS_GENONLY  =1 → CRS PRE-GEN mode: each child only generates +
//                            persists its CRS (no prove/verify), so the disk cache
//                            is populated for every proof shape up front. The same
//                            source is also built as `vfhe_crs_gen` (CRS_GEN_MODE),
//                            which defaults this mode on.
// exit:  0 iff every job succeeded (verified, or — in gen-only mode — CRS baked).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "vfhe/CrsPlan.h"

namespace fs = std::filesystem;

namespace {

// One proof job: the raw manifest line (everything after the buffer name is passed
// straight through to the child) plus the buffer name for logging.
struct Job {
  std::string name;       // ctos_*.bin (for log naming)
  std::string child_args; // "<dir>/<name> <bytes> <mod_count> <aux> <limb> <topo> ..."
  bool heavy = false;     // large trace buffer (e.g. the 811MB multi-P key-switch):
                          // its CRS gen is memory-heavy, so it is admitted under a
                          // concurrency cap to avoid the 8-way-concurrent OOM that
                          // failed ctos_ks/ctos_md.
};

// shell-single-quote a path so spaces / odd chars survive /bin/sh -c.
std::string shq(const std::string &s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'')
      out += "'\\''";
    else
      out += c;
  }
  out += "'";
  return out;
}

int gpu_count() {
  if (const char *e = std::getenv("HECATE_PROVE_GPUS")) {
    int n = std::atoi(e);
    if (n > 0)
      return n;
  }
  // Count `nvidia-smi -L` lines (one per GPU). Fall back to 1 if unavailable.
  int n = 0;
  if (FILE *p = popen("nvidia-smi -L 2>/dev/null", "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, p))
      if (line[0] == 'G') // "GPU 0: ..."
        ++n;
    pclose(p);
  }
  return n > 0 ? n : 1;
}

} // namespace

// CRS_GEN_MODE (compile-time) makes this binary default to gen-only; otherwise
// gen-only is opt-in via HECATE_CRS_GENONLY=1.
bool genonly_mode() {
#ifdef CRS_GEN_MODE
  const char *e = std::getenv("HECATE_CRS_GENONLY");
  return !(e && std::string(e) == "0");  // on unless explicitly disabled
#else
  const char *e = std::getenv("HECATE_CRS_GENONLY");
  return e && std::string(e) == "1";
#endif
}

int main(int argc, char **argv) {
  const bool genonly = genonly_mode();
  const char *tag = genonly ? "vfhe_crs_gen" : "vfhe_prove_all";
  const std::string dir = argc > 1 ? argv[1]
                          : std::getenv("HECATE_CTOS_DUMP")
                              ? std::getenv("HECATE_CTOS_DUMP")
                              : ".";
  const std::string manifest = (fs::path(dir) / "ctos_proofs.manifest").string();

  const char *hecate = std::getenv("HECATE");
  const std::string tool =
      (fs::path(hecate ? hecate : ".") / "build" / "bin" / "vfhe_prove_tool")
          .string();
  if (!fs::exists(tool)) {
    std::cerr << tag << ": prover not found at " << tool
              << " (set $HECATE)\n";
    return 2;
  }

  // Parse the manifest into a job list. Each line: <name> <rest...>; the child gets
  // "lattigo <dir>/<name> <rest...>".
  std::vector<Job> jobs;
  {
    std::ifstream f(manifest);
    if (!f) {
      std::cerr << tag << ": no manifest at " << manifest
                << " (run a capture with HECATE_CTOS_DUMP set)\n";
      return 2;
    }
    std::string line;
    std::map<std::string, std::size_t> buf_index;  // dump buffer -> sub-op index
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#')
        continue;
      std::istringstream ls(line);
      std::string name;
      ls >> name;
      if (name.empty())
        continue;
      std::string rest;
      std::getline(ls, rest); // remaining tokens (bytes mod_count aux limb topo ...)

      // Every proof on this line needs a program op index, and inside a bootstrap
      // the compiler has none to give: it emits ONE ckks.bootstrapc mark for a
      // family of thousands of boards. Left at the family's index, any two boards
      // publishing the same port role at the same limb would land on one chaining
      // net and an honest run would report them as conflicts, so each manifest LINE
      // gets a synthetic index from a band above anything the compiler emits
      // (vfhe::bootstrap_sub_op, CrsPlan.h), keyed on the DUMP BUFFER: a split
      // key-switch writes several lines against one buffer, and those boards chain
      // to each other through `t` nets that are keyed on the owner op, so they must
      // share an index.
      //
      // The index is the buffer's POSITION, which is the only identity this driver
      // and the plan probe can agree on -- both walk the same deterministic
      // bootstrap and write the manifest through the same code path, while a
      // content hash would collide whenever two proofs share a topology key and
      // limb (the same rotation shape at the same prime, on different data).
      // Counted exactly as vfhe::read_bootstrap_manifest counts: only lines that
      // carry at least one (limb, topology_key) pair get an index at all.
      std::size_t pairs = 0;
      {
        std::istringstream rs(rest);
        unsigned long long b = 0, mc = 0, ax = 0;
        if (rs >> b >> mc >> ax) {
          std::string limb_s, topo;
          while (rs >> limb_s >> topo)
            ++pairs;
        }
      }
      Job j;
      j.name = name;
      j.child_args = shq((fs::path(dir) / name).string()) + rest;
      if (pairs > 0) {
        const auto it = buf_index.emplace(name, buf_index.size()).first;
        j.child_args += " --op " + std::to_string(vfhe::bootstrap_sub_op(it->second));
      }
      // First token of `rest` is the trace-buffer byte count; flag big buffers as
      // heavy so they run under a concurrency cap (HECATE_CRS_HEAVY_BYTES,
      // default 256MB). The 811MB multi-P key-switch is the one that OOM'd.
      {
        std::istringstream rs(rest);
        unsigned long long bytes = 0;
        rs >> bytes;
        // Default 64MB catches BOTH the 811MB multi-P key-switch and the 95MB
        // ÷P mod-down (both are multi-factor big-int ops whose CRS gen OOM'd);
        // the 3.6MB LINTRANS/perm-accum stay light. Override: HECATE_CRS_HEAVY_BYTES.
        const char *thr = std::getenv("HECATE_CRS_HEAVY_BYTES");
        const unsigned long long heavy_bytes =
            thr ? std::strtoull(thr, nullptr, 10) : (64ull << 20);
        j.heavy = bytes >= heavy_bytes;
      }
      jobs.push_back(std::move(j));
    }
  }
  if (jobs.empty()) {
    std::cerr << tag << ": manifest is empty\n";
    return 2;
  }

  const int gpus = gpu_count();
  const fs::path logdir = fs::path(dir) / "proof_logs";
  std::error_code ec;
  fs::create_directories(logdir, ec);

  std::cout << "[" << tag << "] " << jobs.size()
            << (genonly ? " CRS-gen jobs across " : " proof jobs across ") << gpus
            << " GPU(s); dir=" << dir << "\n";

  std::atomic<std::size_t> next{0};
  std::atomic<int> passed{0}, failed{0};
  std::mutex log_mtx;
  std::atomic<int> retried{0};
  const auto t0 = std::chrono::steady_clock::now();

  // Heavy-job admission: cap how many big-buffer keygens (e.g. the 811MB multi-P
  // key-switch, 24 big-int factors) run at once. Eight of them concurrently was
  // the OOM that failed ctos_ks/ctos_md; default 2. HECATE_CRS_MAX_HEAVY overrides.
  std::mutex heavy_mtx;
  std::condition_variable heavy_cv;
  int heavy_running = 0;
  const int max_heavy =
      std::getenv("HECATE_CRS_MAX_HEAVY")
          ? std::max(1, std::atoi(std::getenv("HECATE_CRS_MAX_HEAVY")))
          : 2;
  int n_heavy = 0;
  for (const auto &j : jobs) n_heavy += j.heavy ? 1 : 0;
  if (n_heavy)
    std::cout << "[" << tag << "] " << n_heavy
              << " heavy jobs capped at " << max_heavy << " concurrent\n";

  // Robustness knobs (the de-risk pass showed big-field keygens occasionally fail
  // under heavy concurrent GPU load — transient, they pass on retry):
  //  HECATE_PROVE_RETRY   re-attempts per job after a failure (default 2)
  //  HECATE_PROVE_STAGGER seconds × gpu delay before each worker's FIRST job, so 8
  //                       ~35 GB big-field keygens don't all spike at once (default 5)
  const int max_retry =
      std::getenv("HECATE_PROVE_RETRY") ? std::atoi(std::getenv("HECATE_PROVE_RETRY")) : 2;
  const int stagger =
      std::getenv("HECATE_PROVE_STAGGER") ? std::atoi(std::getenv("HECATE_PROVE_STAGGER")) : 5;

  auto worker = [&](int gpu) {
    if (stagger > 0)
      std::this_thread::sleep_for(std::chrono::seconds(stagger * gpu));
    for (;;) {
      const std::size_t idx = next.fetch_add(1);
      if (idx >= jobs.size())
        return;
      const Job &job = jobs[idx];
      // Heavy jobs wait for a memory slot (RAII-released at the end of this
      // iteration, after all retries).
      bool admitted_heavy = false;
      if (job.heavy) {
        std::unique_lock<std::mutex> lk(heavy_mtx);
        heavy_cv.wait(lk, [&] { return heavy_running < max_heavy; });
        ++heavy_running;
        admitted_heavy = true;
      }
      struct HeavyRelease {
        bool active;
        int &running;
        std::mutex &m;
        std::condition_variable &cv;
        ~HeavyRelease() {
          if (!active) return;
          { std::lock_guard<std::mutex> lk(m); --running; }
          cv.notify_one();
        }
      } heavy_release{admitted_heavy, heavy_running, heavy_mtx, heavy_cv};
      // Unique per-job log (idx) — several manifest lines share a buffer name (e.g.
      // the split MPKSD/MPKSC lines of one ks), so name-only logs would overwrite.
      const std::string logfile =
          (logdir / (job.name + "." + std::to_string(idx) + ".log")).string();
      // Pin this proof to one GPU; forward the CRS disk cache. system() blocks this
      // worker until the child exits, so each GPU runs exactly one proof at a time
      // and the worker immediately steals the next job when it returns.
      std::string cmd = "CUDA_VISIBLE_DEVICES=" + std::to_string(gpu) +
                        " HECATE_CRS_CACHE=" +
                        (std::getenv("HECATE_CRS_CACHE")
                             ? std::getenv("HECATE_CRS_CACHE")
                             : "1") +
                        (genonly ? " HECATE_CRS_GENONLY=1" : "") + " " +
                        shq(tool) + " lattigo " + job.child_args + " > " +
                        shq(logfile) + " 2>&1";
      // Retry transient failures, backing off to let GPU memory/contention clear.
      // The atomic CRS cache makes re-attempts safe (a partial gen left no file).
      bool ok = false;
      for (int attempt = 0; attempt <= max_retry; ++attempt) {
        if (attempt > 0) {
          retried.fetch_add(1);
          {
            std::lock_guard<std::mutex> lk(log_mtx);
            std::cout << "[vfhe_prove_all] gpu" << gpu << " retry " << attempt << "/"
                      << max_retry << " " << job.name << " (job " << idx << ")\n";
          }
          std::this_thread::sleep_for(std::chrono::seconds(20 * attempt));
        }
        if (std::system(cmd.c_str()) == 0) { ok = true; break; }
      }
      (ok ? passed : failed).fetch_add(1);
      std::lock_guard<std::mutex> lk(log_mtx);
      std::cout << "[" << tag << "] gpu" << gpu << " ["
                << (passed.load() + failed.load()) << "/" << jobs.size() << "] "
                << (ok ? (genonly ? "CRS  " : "PASS ") : "FAIL ") << job.name
                << (ok ? "" : "  (see " + logfile + ")") << "\n";
    }
  };

  std::vector<std::thread> pool;
  for (int g = 0; g < gpus; ++g)
    pool.emplace_back(worker, g);
  for (auto &t : pool)
    t.join();

  const auto secs = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  std::cout << "[" << tag << "] DONE "
            << (genonly ? "crs_ready=" : "passed=") << passed.load()
            << " failed=" << failed.load() << " of " << jobs.size()
            << " (" << retried.load() << " retries) in " << secs << "s\n";
  return failed.load() == 0 ? 0 : 1;
}
