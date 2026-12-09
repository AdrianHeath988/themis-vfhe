// Residency-aware scheduler over persistent prover servers: traces queue behind the
// crs_id that proves them, so a key is loaded once, drained, and evicted rather than
// re-loaded per proof. This TU links only libc/pthread -- it fork/execs servers
// through a Servicer and never touches libsnark -- and trace bytes never cross a pipe,
// commands carry on-disk paths only.
//
// keys_per_gpu counts KEYS and therefore cannot bound memory: a key here spans ~1 GB
// (a plaintext-op board) to ~18 GB (an Lq=8 key-switch board), and eviction is
// demand-driven -- it fires only when an admit candidate has nowhere to go -- so once
// total slots exceed the program's distinct keys, nothing is ever evicted and the
// steady state is the whole CRS working set resident. Measured: 24 servers x 4 slots
// against ~42 distinct keys held 584 GB of a 1 TB box and starved the page cache.
// host_resident_budget is the real ceiling, in bytes the prover reports with each
// reply (only it knows the size of the key it just loaded), enforced from a key's
// second sighting onward.
//
// REGION proofs are routed here rather than to the spawn-per-proof pool, which
// re-loads the CRS in a fresh process for every proof. Measured on
// RegionMiddlingBehaviour2: the shared-universal-key plan -- whose whole point is one
// key serving many ops -- amortised WORSE there (1.97 proofs per load vs 4.05) because
// each of its 30 universal ops re-loaded the same 1 GB key in its own process.
//
// gpu_of exists because per_gpu_servers > 1 puts several servers on one device: balance
// across DEVICES, not server indices. Sticky keys are never evicted -- their residency
// is not server-addressable, so eviction would only churn the mirror. No ChainVerifier
// lives here: composition moved to the `verify` binary rather than being fixed in the
// digest-over-a-pipe form.

#ifndef VFHE_PROOF_SCHEDULER_H
#define VFHE_PROOF_SCHEDULER_H

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <atomic>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "vfhe/ChainVerifier.h"
#include "vfhe/CrsKeySlot.h"

namespace vfhe {

class Servicer {
 public:
  virtual ~Servicer() = default;
  virtual int num_servers() const = 0;
  virtual int gpu_of(int server) const { return server; }
  virtual void send(int server, const std::string &line) = 0;
  virtual void start(std::function<void(int, std::string)> on_reply) = 0;
  virtual void stop() = 0;
};

class PipeServicer : public Servicer {
 public:
  PipeServicer(std::string tool, std::string backend, int nGPU,
               std::string logDir = "");
  ~PipeServicer() override;
  PipeServicer(const PipeServicer &) = delete;
  PipeServicer &operator=(const PipeServicer &) = delete;

  int num_servers() const override { return static_cast<int>(servers_.size()); }
  int gpu_of(int server) const override {
    return (server >= 0 && server < static_cast<int>(servers_.size()))
               ? servers_[server].gpu
               : 0;
  }
  void send(int server, const std::string &line) override;
  void start(std::function<void(int, std::string)> on_reply) override;
  void stop() override;

 private:
  struct Server {
    long pid = -1;
    int cmd_fd = -1;
    int reply_fd = -1;
    int gpu = 0;
  };
  void reader(int idx);

  std::string tool_, backend_, logDir_;
  std::vector<Server> servers_;
  std::vector<std::thread> readers_;
  std::function<void(int, std::string)> on_reply_;
  bool started_ = false;
  // Read by every reader thread to tell an ORDERLY shutdown EOF from a server
  // that died: atomic because stop() writes it while the readers are still live.
  std::atomic<bool> stopped_{false};
};

struct SchedulerConfig {
  int keys_per_gpu = 4;
  // Concurrent PROVE commands one server may hold. Must not exceed the server's own
  // HECATE_SERVER_THREADS or commands just queue inside the server, which buys
  // nothing and hides the queue from the scheduler's accounting.
  int prove_slots_per_server = 1;
  std::int64_t evict_min_ops = 8;
  std::size_t host_byte_budget = 0;
  std::size_t host_resident_budget = 0;
  bool prefetch = true;
};

class ProofScheduler {
 public:
  ProofScheduler(Servicer &svc, SchedulerConfig cfg = {});

  void load_sidecar(const std::string &sidecar_path);

  void chain_report(std::ostream &os) const;
  void start();

  void on_trace(const std::string &topology_key, std::uint32_t op_index,
                std::uint32_t limb_index, std::uint32_t mod_count,
                std::uint64_t aux_prime, const std::string &trace_path,
                std::uint64_t bytes);

  void on_region(const std::string &topology_key, std::uint32_t op_index,
                 std::uint32_t limb_index, std::uint32_t mod_count,
                 const std::string &cmd_tail);

  struct Tally {
    long proved = 0, failed = 0, evicts = 0, prefetched = 0;
  };
  Tally finish();

  static std::string crs_id_for(const std::string &topology_key,
                                std::uint32_t mod_count);

  std::size_t resident_total() const;
  std::size_t resident_bytes() const;

 private:
  void on_reply(int server, const std::string &line);
  void try_dispatch();
  void dispatch_prove(int s, const std::string &crs_id, bool admit);
  void dispatch_evict(int s, const std::string &crs_id);
  void dispatch_load(int s, const std::string &crs_id);
  std::string pick_drain(int s, bool ripe_only) const;
  bool batch_ripe(const CrsKeySlot &slot) const;
  std::string pick_admit() const;
  int gpu_busy(int gpu) const;
  int gpu_free(int gpu) const;
  int gpu_servers(int gpu) const;
  std::uint64_t gpu_pending(int gpu) const;
  // HECATE_SCHED_DEBUG: timestamped dispatch/reply timeline (see sched_trace).
  static void sched_trace(const char *ev, int server, const std::string &crs_id,
                          std::size_t n);
  int pick_server_with_capacity() const;
  int pick_least_loaded_server() const;
  std::string pick_evict(int s) const;
  bool over_resident_budget() const;
  void drop_resident_bytes(const std::string &crs_id);
  void charge_resident_bytes(const std::string &crs_id);
  bool try_shed_bytes();
  std::string pick_prefetch() const;
  bool try_prefetch();
  static bool prefetchable(const std::string &crs_id);
  std::int64_t x_ops() const;
  bool all_drained() const;

  struct ServerState {
    // "can accept a NEW prove". Kept as a bool because every reader in the
    // scheduler asks exactly that question; it is now DERIVED from the job count
    // (see refresh_available) rather than meaning "nothing in flight".
    bool available = true;
    int gpu = 0;
    std::set<std::string> resident;
    enum class Op { None, Prove, Evict, Load };

    // The jobs this server is running, keyed by the id= tag its reply echoes. With
    // worker threads a server holds several at once and replies come back OUT OF
    // ORDER, so "whatever we last sent here" is not a safe way to attribute one --
    // that was fine only while a server held a single command.
    struct Job {
      Op op = Op::None;
      std::string crs;
      PendingTrace trace;
      std::size_t batch = 1;
    };
    std::unordered_map<std::string, Job> jobs;

    // Concurrent PROVEs allowed here. 1 reproduces the old one-command server
    // exactly. LOAD and EVICT are always exclusive regardless: EVICT frees a key a
    // running proof may hold, and dispatch_load's optimistic residency bookkeeping
    // assumes nothing else is in flight.
    std::size_t prove_slots = 1;
    bool idle() const { return jobs.empty(); }
    bool exclusive_inflight = false;  // a LOAD or EVICT owns the whole server
  };

  // available := has a free prove slot and no exclusive command running.
  void refresh_available(ServerState &s) {
    s.available = !s.exclusive_inflight && s.jobs.size() < s.prove_slots;
  }

  Servicer &svc_;
  SchedulerConfig cfg_;
  mutable std::mutex mtx_;
  std::condition_variable done_cv_;
  std::unordered_map<std::string, CrsKeySlot> slots_;
  std::unordered_map<std::string, int> home_;
  std::unordered_set<std::string> sticky_;
  // Keys a LOAD came back unwarmed for. Prefetch must not re-offer them or the
  // rollback in on_reply turns into a livelock (see the Op::Load branch).
  std::unordered_set<std::string> no_prefetch_;
  std::vector<ServerState> servers_;
  std::uint32_t current_op_ = 0;
  // Monotonic tag for PROVE jobs; the server echoes it so an out-of-order reply can
  // be matched back to the job that produced it.
  std::uint64_t job_seq_ = 0;
  bool finishing_ = false;
  std::size_t pending_bytes_ = 0;
  std::unordered_map<std::string, std::size_t> key_bytes_;
  // What each resident key is charged against the budget. Charged at DISPATCH, so a
  // load in flight already counts; a key never loaded before is charged at the
  // largest size seen and corrected when the server reports its real size.
  std::unordered_map<std::string, std::size_t> charged_bytes_;
  std::size_t max_key_bytes_ = 0;
  std::size_t resident_bytes_ = 0;
  Tally tally_;
  std::chrono::steady_clock::time_point start_ =
      std::chrono::steady_clock::now();
};

}

#endif
