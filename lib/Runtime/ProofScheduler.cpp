// ProofScheduler + PipeServicer — see ProofScheduler.h.

#include "vfhe/ProofScheduler.h"

#include "vfhe/CrsPlan.h"      // make_crs_id / crs_field_slot_from_topology_key
#include "vfhe/ProverPool.h"   // prover_per_gpu_servers (header-inline)
#include "vfhe/SidecarPlan.h"

#include <iostream>  // read_sidecar / SidecarPlan

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern char **environ;

namespace vfhe {

// LOAD/EVICT take the whole server, so they need no unique tag -- and they predate
// the id= protocol, so their replies carry none. One reserved key holds them.
static const char *const kExclusiveJobId = "#excl";


// =============================== PipeServicer ================================

PipeServicer::PipeServicer(std::string tool, std::string backend, int nGPU,
                           std::string logDir)
    : tool_(std::move(tool)),
      backend_(std::move(backend)),
      logDir_(std::move(logDir)) {
  if (nGPU <= 0) nGPU = 1;
  if (!logDir_.empty()) {
    std::string acc;  // mkdir -p (best effort)
    for (std::size_t i = 0; i < logDir_.size(); ++i) {
      acc += logDir_[i];
      if (logDir_[i] == '/' || i + 1 == logDir_.size())
        if (!acc.empty() && acc != "/") ::mkdir(acc.c_str(), 0755);
    }
  }

  // nGPU * perGPU servers; server i is pinned to GPU (i % nGPU). Each server holds
  // ONE in-flight command (ServerState::available), so perGPU is exactly the number
  // of concurrent proofs per device. The scheduler already models servers as
  // independent units -- each has its own `resident` set and home_ maps crs_id to a
  // SERVER, not a GPU -- so nothing downstream needs to know two servers share a
  // device. Modulo (not blocked) assignment keeps the first nGPU servers, which the
  // scheduler fills first, on distinct devices.
  const int perGPU = std::max(1, prover_per_gpu_servers());
  const int nServers = nGPU * perGPU;
  std::fprintf(stderr, "[scheduler] %d GPU(s) x %d server = %d concurrent proofs\n",
               nGPU, perGPU, nServers);
  for (int i = 0; i < nServers; ++i) {
    const int g = i % nGPU;
    int cmd_pipe[2] = {-1, -1};    // parent writes [1] → child reads [0] as stdin
    int reply_pipe[2] = {-1, -1};  // child writes [1] as fd 3 → parent reads [0]
    if (::pipe(cmd_pipe) != 0 || ::pipe(reply_pipe) != 0) {
      std::fprintf(stderr, "[scheduler] pipe() failed for gpu%d\n", g);
      continue;
    }

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, cmd_pipe[0], 0);    // stdin ← cmd read
    posix_spawn_file_actions_adddup2(&fa, reply_pipe[1], 3);  // fd 3 → reply write
    // Close every ORIGINAL pipe fd except the two dup2 targets (0 and 3), which now
    // hold the cmd-read / reply-write ends. CRITICAL: pipe() hands out low fds, so an
    // original (e.g. cmd_pipe[0]==3) can ALIAS the reply target; closing it by its
    // raw number would clobber fd 3 and the server would fall back to stdout, so its
    // replies would never reach the reply pipe. Guarding on the target numbers avoids
    // that. (The 4 pipe fds are all distinct, so no double-close.)
    const int origs[4] = {cmd_pipe[0], cmd_pipe[1], reply_pipe[0], reply_pipe[1]};
    for (int fd : origs)
      if (fd != 0 && fd != 3) posix_spawn_file_actions_addclose(&fa, fd);
    if (!logDir_.empty()) {
      const std::string logfile =
          // Index by SERVER, not GPU: with perGPU > 1 several servers share a
          // device and a gpu-only name would have them all O_TRUNC the same file.
          logDir_ + "/server" + std::to_string(i) + ".gpu" + std::to_string(g) +
          ".log";
      posix_spawn_file_actions_addopen(&fa, 1, logfile.c_str(),
                                       O_WRONLY | O_CREAT | O_TRUNC, 0644);
      posix_spawn_file_actions_adddup2(&fa, 1, 2);
    }

    // envp = environ with CUDA_VISIBLE_DEVICES pinned + HECATE_CRS_CACHE defaulted.
    const std::string gpuVar = "CUDA_VISIBLE_DEVICES=" + std::to_string(g);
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

    // argv = [tool, backend, "--server", NULL]
    std::string srv = "--server";
    char *argv[] = {const_cast<char *>(tool_.c_str()),
                    const_cast<char *>(backend_.c_str()),
                    const_cast<char *>(srv.c_str()), nullptr};
    pid_t pid = 0;
    const int rc =
        ::posix_spawn(&pid, tool_.c_str(), &fa, nullptr, argv, envp.data());
    posix_spawn_file_actions_destroy(&fa);
    ::close(cmd_pipe[0]);
    ::close(reply_pipe[1]);
    if (rc != 0) {
      std::fprintf(stderr, "[scheduler] posix_spawn(%s) gpu%d failed: %s\n",
                   tool_.c_str(), g, std::strerror(rc));
      ::close(cmd_pipe[1]);
      ::close(reply_pipe[0]);
      continue;
    }
    servers_.push_back(Server{static_cast<long>(pid), cmd_pipe[1], reply_pipe[0], g});
  }
  std::fprintf(stderr, "[scheduler] %zu prover server(s) up\n", servers_.size());
}

PipeServicer::~PipeServicer() { stop(); }

void PipeServicer::start(std::function<void(int, std::string)> on_reply) {
  if (started_) return;
  started_ = true;
  on_reply_ = std::move(on_reply);
  readers_.reserve(servers_.size());
  for (int i = 0; i < static_cast<int>(servers_.size()); ++i)
    readers_.emplace_back([this, i] { reader(i); });
}

void PipeServicer::reader(int idx) {
  FILE *f = ::fdopen(servers_[idx].reply_fd, "r");
  if (!f) return;
  char buf[8192];
  while (std::fgets(buf, sizeof buf, f)) {
    std::string line(buf);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
      line.pop_back();
    if (!line.empty() && on_reply_) on_reply_(idx, line);
  }
  // EOF. Two very different situations reach this line.
  //
  // ORDERLY: stop() closed the command pipe, the server's getline loop ended, it
  // exited, and its reply-pipe write end closed. Expected; just clean up.
  //
  // A DEAD SERVER: the child went away on its own. Every dispatch it was holding
  // will never be answered, so the scheduler waits for completions that cannot
  // arrive — and the run hangs rather than fails. That is not hypothetical: a
  // missing region CRS makes the child std::abort() (CrsDiskCache.h), and a
  // transient CUDA fault has killed one mid-run before. Both presented as a
  // silent stall with idle GPUs, and the second one cost a run plus the time to
  // work out that silence meant "a child died 80 minutes ago".
  //
  // Aborting is the right response and the same one the child already takes: the
  // run cannot complete, the only question is whether anyone is told. A hang
  // hides the cause behind whatever the last log line happened to be; this names
  // the server, its pid, and points at its log.
  const bool orderly = stopped_.load();
  std::fclose(f);  // also closes reply_fd
  servers_[idx].reply_fd = -1;
  if (!orderly) {
    std::fprintf(stderr,
                 "[scheduler] FATAL prover server %d (pid %ld) closed its reply "
                 "pipe before shutdown — it died, and every proof it was holding "
                 "is now unanswerable. The run cannot complete; failing instead "
                 "of waiting. Check that server's log for the cause (a missing "
                 "CRS aborts the child, as does a CUDA fault).\n",
                 idx, servers_[idx].pid);
    std::fflush(stderr);
    std::abort();
  }
}

void PipeServicer::send(int server, const std::string &line) {
  if (server < 0 || server >= static_cast<int>(servers_.size())) return;
  const int fd = servers_[server].cmd_fd;
  if (fd < 0) return;
  std::string out = line;
  out.push_back('\n');
  const char *p = out.data();
  std::size_t left = out.size();
  while (left > 0) {
    ssize_t n = ::write(fd, p, left);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;  // broken pipe: server gone; reply reader will observe EOF
    }
    p += n;
    left -= static_cast<std::size_t>(n);
  }
}

void PipeServicer::stop() {
  if (stopped_) return;
  stopped_ = true;
  // Closing the command pipe sends EOF → the server's getline loop ends → it exits,
  // which closes its reply-pipe write end → our reader thread sees EOF and returns.
  for (auto &s : servers_)
    if (s.cmd_fd >= 0) {
      ::close(s.cmd_fd);
      s.cmd_fd = -1;
    }
  for (auto &t : readers_)
    if (t.joinable()) t.join();
  for (auto &s : servers_)
    if (s.pid > 0) {
      int st = 0;
      while (::waitpid(static_cast<pid_t>(s.pid), &st, 0) < 0 && errno == EINTR) {
      }
      s.pid = -1;
    }
}

// =============================== ProofScheduler =============================

ProofScheduler::ProofScheduler(Servicer &svc, SchedulerConfig cfg)
    : svc_(svc), cfg_(cfg) {
  servers_.resize(static_cast<std::size_t>(std::max(0, svc_.num_servers())));
  // Record each server's device. With per_gpu_servers > 1 the servers are NOT a
  // proxy for GPUs any more, and admission has to know the difference.
  const std::size_t slots =
      static_cast<std::size_t>(std::max(1, cfg_.prove_slots_per_server));
  for (std::size_t s = 0; s < servers_.size(); ++s) {
    servers_[s].gpu = svc_.gpu_of(static_cast<int>(s));
    // How many proofs this server may hold at once. Must match the server's own
    // worker count (HECATE_SERVER_THREADS): more slots than workers just queues the
    // surplus INSIDE the server, where the scheduler cannot see it and cannot
    // rebalance it. 1 reproduces the one-command-per-server model exactly.
    servers_[s].prove_slots = slots;
    refresh_available(servers_[s]);
  }
  if (slots > 1)
    std::fprintf(stderr, "[scheduler] %zu concurrent proof(s) per server\n", slots);
}

// Servers on `gpu` that are mid-command. This is the load signal that matters: a
// server is either idle or running exactly one proof, so this counts concurrent
// proofs on that DEVICE.
int ProofScheduler::gpu_busy(int gpu) const {
  int n = 0;
  for (const auto &s : servers_)
    if (s.gpu == gpu && !s.available) ++n;
  return n;
}

int ProofScheduler::gpu_free(int gpu) const {
  int n = 0;
  for (const auto &s : servers_)
    if (s.gpu == gpu && s.available) ++n;
  return n;
}

int ProofScheduler::gpu_servers(int gpu) const {
  int n = 0;
  for (const auto &s : servers_)
    if (s.gpu == gpu) ++n;
  return n;
}

// LOOKAHEAD load: the work already committed to `gpu`, summed over every key homed
// to one of its servers as (remaining uses) x (trace bytes).
//
// The sidecar tells us the whole future -- use_ops lists every op# that will use a
// key -- so placement does not need to react or migrate. A key homed here will pull
// ALL of its remaining proofs onto this device, so the right question at admit time
// is "how much work have I already committed to this GPU", not "is it busy right
// now". gpu_busy answers the latter and is useless during the startup burst, when
// every key is admitted at once and every GPU reads gpu_busy=2: the tie then falls
// to server index, which is how 13 keys landed 1/0/2/3/3/2/1/1 across 8 GPUs with
// gpu1 getting none (duty 13% vs gpu3's 79%).
//
// Weight = uses x bytes rather than a plain key count, so one heavy key outranks
// several light ones. With no sidecar entry (use_ops empty) a key counts as one use,
// degrading to a size-weighted round robin.
//
// TRIED AND REVERTED: weighting by a per-op-kind cost (relin 3.3 / region 2.5 /
// rescale 1.0, calibrated from measured per-proof prove+verify) instead of bytes. It
// did flatten the spread -- the idle 4.1s server went away -- but wall did not move,
// because the servers are ~85% occupied either way and the run is bound by total
// host work, not by which server holds it. Rebalancing saturated servers buys
// nothing.
// HECATE_SCHED_DEBUG timeline: one timestamped line per server state change, so
// server-busy intervals can be reconstructed and the gap between "sum of server
// work" and wall attributed. ms since the first call (≈ scheduler start).
//
// This is the plumbing that showed the drain is THROUGHPUT-bound, not blocked on any
// single proof: servers sit ~85% occupied across a 61s span while the GPUs read 21%,
// so the time is host-side work inside each proof. It also caught a prefetch
// livelock (385 LOAD round-trips for one key) that no other log surfaced.
void ProofScheduler::sched_trace(const char *ev, int server,
                                 const std::string &crs_id, std::size_t n) {
  static const bool on = std::getenv("HECATE_SCHED_DEBUG") != nullptr;
  if (!on) return;
  static const auto t0 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  std::fprintf(stderr, "[sched-t] %10.1f %-5s server=%d n=%zu crs_id=%s\n", ms, ev,
               server, n, crs_id.c_str());
}

std::uint64_t ProofScheduler::gpu_pending(int gpu) const {
  std::uint64_t w = 0;
  for (const auto &srv : servers_) {
    if (srv.gpu != gpu) continue;
    for (const auto &id : srv.resident) {
      auto it = slots_.find(id);
      if (it == slots_.end()) continue;
      const CrsKeySlot &sl = it->second;
      const std::uint64_t uses =
          sl.use_ops.empty()
              ? 1
              : (sl.use_ops.size() > sl.proven ? sl.use_ops.size() - sl.proven : 0);
      w += uses * (sl.bytes ? sl.bytes : 1);
    }
  }
  return w;
}

std::string ProofScheduler::crs_id_for(const std::string &tk,
                                       std::uint32_t mod_count) {
  const std::string fs = crs_field_slot_from_topology_key(tk);
  if (fs.empty()) return std::string();
  std::string ok;
  std::string variant;  // rotate folds its offset into the crs_id
  if (tk.rfind("ADD_", 0) == 0) ok = "add";
  else if (tk.rfind("MUL_", 0) == 0) ok = "mul";
  else if (tk.rfind("RESCALE_", 0) == 0) ok = "rescale";
  else if (tk.rfind("RELIN_", 0) == 0) ok = "relin";
  else if (tk.rfind("ROTATE_", 0) == 0) {
    ok = "rotate";
    variant = crs_rotate_variant_from_topology_key(tk);
  }
  else if (tk.rfind("PMUL_", 0) == 0) ok = "mulcp";
  else if (tk.rfind("PADD_", 0) == 0) ok = "addcp";
  else if (tk.rfind("NEG_", 0) == 0) ok = "negate";
  else if (tk.rfind("MODSWITCH_", 0) == 0) ok = "modswitch";
  if (ok.empty()) return std::string();
  return make_crs_id(ok, fs, mod_count, kCrsGadgetVersion, variant);
}

void ProofScheduler::load_sidecar(const std::string &sidecar_path) {
  SidecarPlan sc;
  if (!read_sidecar(sidecar_path, sc)) {
    std::fprintf(stderr, "[scheduler] could not read sidecar %s\n",
                 sidecar_path.c_str());
    return;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  for (const auto &e : sc.entries) {
    const std::string id = crs_id_for(e.topology_key, e.mod_count);
    if (id.empty()) continue;  // unplanned op: proved on demand, no scheduled key
    CrsKeySlot &slot = slots_[id];
    slot.crs_id = id;
    slot.use_ops.push_back(e.op_index);
    // Remember one representative (topo, mod_count) so read-ahead can address a LOAD
    // for this key before any trace for it exists. Any entry works — the LOAD warms
    // the crs_id, which is identical across all topos that map to it.
    if (slot.load_topo.empty()) {
      slot.load_topo = e.topology_key;
      slot.load_mod_count = e.mod_count;
    }
  }
  for (auto &kv : slots_) {
    auto &u = kv.second.use_ops;
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
  }
  std::fprintf(stderr,
               "[scheduler] sidecar: %zu distinct crs_id(s) scheduled, "
               "%zu declared chain edge(s)\n",
               slots_.size(), sc.chain_edges.size());
}

// The scheduler no longer checks composition. It used to: provers returned their
// boundary ports as FNV digests over the reply pipe and this class, the only
// component with a global view of which proof was which op, attributed them.
//
// That view was worth having and the digests were not. FNV collides by
// construction, so the check could never mean anything against a dishonest
// server; and the reason to compress a port at all -- fitting it down a pipe --
// applies only to a checker living inside the prover, which is exactly the
// arrangement that made it untrustworthy. So the check moved out rather than
// being patched: run the prover with --proof-dir and check the directory with
// `verify`, which holds the keys and compares the port VALUES.
void ProofScheduler::chain_report(std::ostream &os) const {
  os << "[chain] composition is not checked here -- run the prover with "
        "--proof-dir <dir>\n"
        "[chain] and check it with:  verify <dir> <sidecar.json> <crs_key_dir>\n";
}

void ProofScheduler::start() {
  svc_.start([this](int s, std::string line) { on_reply(s, std::move(line)); });
  // Kick initial read-ahead: fill idle GPUs with the soonest-needed keys now, before
  // the FHE thread produces any trace, so the first proofs land on already-warm CRS.
  std::lock_guard<std::mutex> lk(mtx_);
  try_dispatch();
}

void ProofScheduler::on_trace(const std::string &topology_key,
                              std::uint32_t op_index, std::uint32_t limb_index,
                              std::uint32_t mod_count, std::uint64_t aux_prime,
                              const std::string &trace_path,
                              std::uint64_t bytes) {
  // Leveled ops (add/mul/rescale/relin/rotate/pmul/padd) get the compiler's crs_id,
  // which matches the server's g_current_crs_id so EVICT frees them. Bootstrap-
  // internal ops (MODUP/LINTRANS/PERMACC/MPKS/...) aren't in that scheme: their CRS
  // is server-addressed by internal keys (step/component/digit) and isn't registered
  // for eviction, and different steps share a topology_key but differ in aux. Route
  // them by topology_key+aux (distinct shapes -> distinct home servers, same shape ->
  // reuse) and mark them STICKY (never evicted; bounded shapes fit resident).
  std::string id = crs_id_for(topology_key, mod_count);
  const bool sticky = id.empty();
  if (sticky) id = topology_key + "|a" + std::to_string(aux_prime);

  std::lock_guard<std::mutex> lk(mtx_);
  current_op_ = op_index;  // program advances monotonically
  if (sticky) sticky_.insert(id);
  CrsKeySlot &slot = slots_[id];
  if (slot.crs_id.empty()) slot.crs_id = id;  // trace with no sidecar entry: still schedule
  if (slot.bytes == 0) slot.bytes = bytes;    // load weight for gpu_pending()
  if (slot.load_topo.empty()) {  // remember a LOAD address (read-ahead); harmless for sticky
    slot.load_topo = topology_key;
    slot.load_mod_count = mod_count;
  }

  PendingTrace pt;
  pt.file = trace_path;
  pt.op_index = op_index;
  pt.limb_index = limb_index;
  // args tail = the server's PROVE tokens: <bytes> <mod_count> <aux> <limb> <topo>
  pt.bytes = bytes;
  pt.args = {std::to_string(bytes), std::to_string(mod_count),
             std::to_string(aux_prime), std::to_string(limb_index), topology_key};
  slot.add_trace(std::move(pt));
  pending_bytes_ += bytes;
  try_dispatch();
}

void ProofScheduler::on_region(const std::string &topology_key,
                               std::uint32_t op_index, std::uint32_t limb_index,
                               std::uint32_t mod_count,
                               const std::string &cmd_tail) {
  // Same identity rule as on_trace: group by the compile-time crs_id so every
  // trace sharing a (shape, limb) queues behind ONE key and drains together.
  std::string id = crs_id_for(topology_key, mod_count);
  const bool sticky = id.empty();
  if (sticky) id = topology_key;

  std::lock_guard<std::mutex> lk(mtx_);
  current_op_ = op_index;
  if (sticky) sticky_.insert(id);
  CrsKeySlot &slot = slots_[id];
  if (slot.crs_id.empty()) slot.crs_id = id;
  // No LOAD address: prefetch skips region keys. Their board IS derivable without
  // traces (pbgen::parse_region_spec off the topology_key, and generate_crs_only
  // already routes REGION_/UNIVERSAL_ to gen_crs_region_universal), and wiring that
  // up was TRIED -- but pick_prefetch drops any slot whose use_ops is empty as
  // "dead", region slots have none, so it never fired once in a 114-proof run.
  // Reverted rather than left as dead configuration.

  PendingTrace pt;
  pt.region = true;
  pt.op_index = op_index;
  pt.limb_index = limb_index;
  pt.args = {cmd_tail};   // pre-joined; dispatch_prove space-joins args verbatim
  if (slot.bytes == 0) slot.bytes = 1;  // load weight: region keys rank by count
  slot.add_trace(std::move(pt));
  try_dispatch();
}

// Core dispatch, strict priority (one action per pass, repeat until quiescent):
//   (a) DRAIN  — prove a queued trace for a key already resident (free work).
//   (b) ADMIT  — first-prove the deepest-queue new key onto a server with room.
//   (c) EVICT  — ONLY when an admit candidate exists but every server is full:
//                free an idle far/dead resident key so the waiter can land.
// Eviction is demand-driven: with no waiter (e.g. end-of-program drain) nothing is
// evicted — keys are released when the servers stop.
void ProofScheduler::try_dispatch() {
  const int n = static_cast<int>(servers_.size());
  for (;;) {
    // (a) DRAIN keys whose queue is RIPE for a batch (see batch_ripe).
    bool acted = false;
    for (int s = 0; s < n; ++s) {
      if (!servers_[s].available) continue;
      const std::string drain = pick_drain(s, /*ripe_only=*/true);
      if (!drain.empty()) {
        dispatch_prove(s, drain, /*admit=*/false);
        acted = true;
        break;
      }
    }
    if (acted) continue;

    // (a2) SHED — resident CRS bytes over the host ceiling. Unlike the demand-driven
    // eviction below, this fires with no waiter at all: the budget itself is the
    // demand. Without it, a slot budget larger than the distinct-key count means
    // nothing is ever released and the entire working set stays resident.
    if (try_shed_bytes()) continue;

    // (a3) RELEASE THE HOLD. Nothing ripe. If there is also nothing to admit,
    // draining a not-yet-full queue beats leaving the GPU idle -- the batch would
    // only have grown if more traces were coming, and by construction we get here
    // when no other work is placeable right now.
    if (pick_admit().empty()) {
      for (int s = 0; s < n; ++s) {
        if (!servers_[s].available) continue;
        const std::string drain = pick_drain(s, /*ripe_only=*/false);
        if (!drain.empty()) {
          dispatch_prove(s, drain, /*admit=*/false);
          acted = true;
          break;
        }
      }
      if (acted) continue;
    }

    // (b)/(c) ADMIT the deepest-queue waiting key.
    const std::string admit = pick_admit();
    if (admit.empty()) {
      // (d) PREFETCH — nothing queued to prove right now, so use idle GPU capacity to
      // READ-AHEAD the soonest-needed CRS key. This never delays real proofs (it only
      // fires when drain+admit are both empty) and never exceeds keys_per_gpu.
      if (try_prefetch()) continue;
      break;  // nothing left to place or prefetch
    }
    const int s = pick_server_with_capacity();
    if (s >= 0) {
      dispatch_prove(s, admit, /*admit=*/true);
      continue;
    }
    // No free capacity anywhere: evict an idle far/dead key to make room, then the
    // next pass admits the waiter into the freed slot.
    for (int e = 0; e < n; ++e) {
      if (!servers_[e].available) continue;
      const std::string ev = pick_evict(e);
      if (!ev.empty()) {
        dispatch_evict(e, ev);
        acted = true;
        break;
      }
    }
    if (acted) continue;
    // Nothing evictable (e.g. every resident key is sticky or soon-reused) but a
    // waiter exists: OVER-ADMIT to the least-loaded available server past its soft
    // capacity. The server just holds one more CRS; this guarantees forward progress
    // so the drain can never hang. If NO server is available, wait for a completion.
    // ...but not past the host budget while any proof is still running: its
    // completion idles a key that pick_evict (under budget pressure, no reuse-
    // distance guard) can then drop. With nothing in flight, waiting could hang,
    // so forward progress wins and the over-admit goes ahead.
    if (over_resident_budget()) {
      bool running = false;
      for (const auto &sv : servers_) running = running || !sv.jobs.empty();
      if (running) break;
    }
    const int over = pick_least_loaded_server();
    if (over >= 0) {
      dispatch_prove(over, admit, /*admit=*/true);
      continue;
    }
    break;
  }
  // HECATE_SCHED_DEBUG: queue depth vs busy servers at every dispatch decision.
  // The question this answers: are servers WAITING on an in-flight proof while work
  // is queued behind them? A server holds exactly one command (ServerState::
  // available), so queued>0 with every server busy means the drain is limited by
  // per-server serialisation, not by having nothing to do -- and since the GPUs read
  // ~21% at the same moments, that idle capacity is reachable only by making a
  // server work on more than one proof at a time.
  if (std::getenv("HECATE_SCHED_DEBUG")) {
    std::size_t queued = 0, busy = 0;
    for (const auto &kv : slots_) queued += kv.second.queued();
    for (const auto &s : servers_) busy += s.available ? 0 : 1;
    static const auto q0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[sched-q] %10.1f queued=%zu busy=%zu/%zu\n",
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - q0).count(),
                 queued, busy, servers_.size());
  }
  if (finishing_ && all_drained()) done_cv_.notify_all();
}

// Admission order: (1) fewest proofs already running on the server's GPU, then
// (2) fewest resident keys, then (3) lowest index.
//
// (1) is the fix for a real imbalance. Previously this ranked purely on
// resident.size() with ties going to the lowest index, and ServerState had no idea
// which device a server sat on -- so with per_gpu_servers=3 three keys could home to
// servers 0, 8 and 16, ALL of which are gpu0, while gpu1's servers stayed empty.
// Measured effect at k=3: per-GPU duty ranged 9%..89% within one run (gpu1 idle
// while gpu6 saturated) against 43%..75% at k=1. Placement was never the problem --
// servers are spawned round-robin as i % nGPU -- the SELECTION was device-blind.
int ProofScheduler::pick_server_with_capacity() const {
  int best = -1, best_gpu_load = 0;
  std::uint64_t best_gpu_work = 0;
  std::size_t best_load = 0;
  for (int s = 0; s < static_cast<int>(servers_.size()); ++s) {
    const ServerState &srv = servers_[s];
    if (!srv.available) continue;
    if (static_cast<int>(srv.resident.size()) >= cfg_.keys_per_gpu) continue;
    const std::uint64_t gwork = gpu_pending(srv.gpu);
    const int gload = gpu_busy(srv.gpu);
    if (best < 0 || gwork < best_gpu_work ||
        (gwork == best_gpu_work &&
         (gload < best_gpu_load ||
          (gload == best_gpu_load && srv.resident.size() < best_load)))) {
      best = s;
      best_gpu_work = gwork;
      best_gpu_load = gload;
      best_load = srv.resident.size();
    }
  }
  return best;
}

// Least-loaded AVAILABLE server ignoring the soft capacity — the over-admit target.
// Same device-first ordering as pick_server_with_capacity, but ignoring the
// keys_per_gpu cap (this is the over-admit path used when a waiter would otherwise
// stall). Keeping the two consistent matters: if only this one stayed device-blind,
// every over-admit would re-cluster the work the capacity path had just spread.
int ProofScheduler::pick_least_loaded_server() const {
  int best = -1, best_gpu_load = 0;
  std::uint64_t best_gpu_work = 0;
  std::size_t best_load = 0;
  for (int s = 0; s < static_cast<int>(servers_.size()); ++s) {
    const ServerState &srv = servers_[s];
    if (!srv.available) continue;
    const std::uint64_t gwork = gpu_pending(srv.gpu);
    const int gload = gpu_busy(srv.gpu);
    if (best < 0 || gwork < best_gpu_work ||
        (gwork == best_gpu_work &&
         (gload < best_gpu_load ||
          (gload == best_gpu_load && srv.resident.size() < best_load)))) {
      best = s;
      best_gpu_work = gwork;
      best_gpu_load = gload;
      best_load = srv.resident.size();
    }
  }
  return best;
}

// How many traces one PROVE_BATCH may carry. HECATE_SCHED_BATCH=1 disables
// batching (every job goes out as a plain PROVE, exactly as before).
//
// The bound is host memory on the SERVER, not anything the scheduler holds: a
// batched proof parks one witness per trace until the flush, ~97 MB each at relin
// dimensions (6.06M variables x 16 B). The default of 8 is ~780 MB in the worst
// case here, and is above every per-key multiplicity this workload produces (the
// deepest was 5), so raising it further would not batch anything more.
static std::size_t batch_cap() {
  static const std::size_t cap = [] {
    if (const char *e = std::getenv("HECATE_SCHED_BATCH")) {
      const long v = std::strtol(e, nullptr, 10);
      if (v > 0) return static_cast<std::size_t>(v);
    }
    return static_cast<std::size_t>(8);
  }();
  return cap;
}

std::string ProofScheduler::pick_drain(int s, bool ripe_only) const {
  for (const auto &id : servers_[s].resident) {
    auto it = slots_.find(id);
    if (it == slots_.end() || it->second.queued() == 0) continue;
    if (ripe_only && !batch_ripe(it->second)) continue;
    return id;
  }
  return std::string();
}

// Is this key's queue worth dispatching AS A BATCH yet?
//
// Batching only pays if a key's traces are handed to the prover TOGETHER, and a
// queue that is drained the instant a server frees up never accumulates more than
// one. So a key with more uses still ahead of the program cursor is held back --
// but only while there is other work to place, see try_dispatch's second drain
// pass. Holding must never idle a GPU; it only reorders.
//
// Ripe when: batching is off; the queue already fills a batch; the run is
// finishing; or the sidecar says no further use of this key remains, so waiting
// could not add to it.
bool ProofScheduler::batch_ripe(const CrsKeySlot &slot) const {
  const std::size_t cap = batch_cap();
  if (cap <= 1) return true;
  if (slot.queued() >= cap) return true;
  if (finishing_) return true;
  if (slot.dead(current_op_)) return true;
  // IDLE SERVERS RIPEN A PARTIAL BATCH. Holding a queue back to fill a batch only
  // pays while the machine is otherwise busy: a batch amortises the A-matrix
  // generation across its traces, but an idle GPU costs the whole wall.
  //
  // Measured on ToyRegionOnly (8 limbs, 8x L40S): batch=8 cut A regeneration
  // 507 -> 313s exactly as intended, yet the wall went 219 -> 301s because
  // concurrency fell 4.44x -> 1.64x with 37% of the span at ZERO active provers --
  // servers sitting idle waiting for queues to fill. A short batch dispatched now
  // beats a full batch dispatched later whenever a server has nothing else to do.
  for (const auto &s : servers_)
    if (s.available) return true;
  return false;
}

std::string ProofScheduler::pick_admit() const {
  // Deepest CURRENT queue among keys not resident anywhere (home_ absent). Future
  // traces aren't produced yet, so current queue — not total future use — is the
  // right admission signal.
  std::string best;
  std::size_t best_q = 0;
  for (const auto &kv : slots_) {
    if (kv.second.queued() == 0) continue;
    if (home_.find(kv.first) != home_.end()) continue;  // already resident/admitting
    if (kv.second.queued() > best_q) {
      best_q = kv.second.queued();
      best = kv.first;
    }
  }
  return best;
}

bool ProofScheduler::over_resident_budget() const {
  return cfg_.host_resident_budget > 0 &&
         resident_bytes_ > cfg_.host_resident_budget;
}

void ProofScheduler::drop_resident_bytes(const std::string &crs_id) {
  auto it = charged_bytes_.find(crs_id);
  if (it == charged_bytes_.end()) return;   // nothing was charged
  resident_bytes_ -= std::min(resident_bytes_, it->second);
  charged_bytes_.erase(it);
}

// Charge a key the moment its LOAD/admit is sent. Counting it only on the reply
// left every load in flight invisible to the budget, and counting it only on the
// FIRST reply (when its size is learned) dropped every reload after an evict:
// LeNet held 19 x 31 GB keys under a 300 GB budget and OOM'd.
void ProofScheduler::charge_resident_bytes(const std::string &crs_id) {
  if (charged_bytes_.count(crs_id)) return;
  auto it = key_bytes_.find(crs_id);
  const std::size_t b = it != key_bytes_.end() ? it->second : max_key_bytes_;
  charged_bytes_[crs_id] = b;
  resident_bytes_ += b;
}

std::size_t ProofScheduler::resident_bytes() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return resident_bytes_;
}

// Shed residency until back under the host ceiling. This is the piece keys_per_gpu
// cannot express: demand-driven eviction only fires when an admit candidate is
// blocked, so with more slots than distinct keys nothing is ever released and the
// whole working set stays resident. Here the BUDGET is the demand -- one eviction
// per call, dispatched on the server holding the farthest-idle key, and try_dispatch
// re-enters until quiescent.
bool ProofScheduler::try_shed_bytes() {
  if (!over_resident_budget()) return false;
  for (int s = 0; s < static_cast<int>(servers_.size()); ++s) {
    if (!servers_[s].available) continue;
    const std::string victim = pick_evict(s);
    if (victim.empty()) continue;
    dispatch_evict(s, victim);
    return true;
  }
  return false;   // everything resident is busy or sticky; retry after a completion
}

std::string ProofScheduler::pick_evict(int s) const {
  // Two independent pressures: the legacy queued-trace backlog, and (the one that
  // actually bounds memory) resident CRS bytes over the host ceiling. Either drops
  // the reuse-distance guard so the farthest idle key goes.
  const bool pressure =
      (cfg_.host_byte_budget > 0 && pending_bytes_ > cfg_.host_byte_budget) ||
      over_resident_budget();
  std::string best;
  std::int64_t best_dist = -2;  // kNever(-1) beats any finite distance
  for (const auto &id : servers_[s].resident) {
    if (sticky_.count(id)) continue;  // never evict sticky (bootstrap) keys
    auto it = slots_.find(id);
    if (it == slots_.end() || it->second.queued() > 0) continue;  // must be idle
    const std::int64_t dist = it->second.next_use_distance(current_op_);
    const bool dead = (dist == CrsKeySlot::kNever);
    // Evict if dead, or reuse is far enough to cover a reload; under host-memory
    // pressure, drop the distance guard and evict the farthest idle key.
    if (!dead && !pressure && dist <= x_ops()) continue;
    // Farthest next use wins (kNever == farthest).
    const std::int64_t rank = dead ? INT64_MAX : dist;
    if (rank > best_dist) {
      best_dist = rank;
      best = id;
    }
  }
  return best;
}

// Only add/mul/mulcp/addcp have a trace-free (crs_only) circuit the server can warm
// via LOAD; the prime-baking ops (rescale/relin/rotate) are "deferred" server-side and
// must warm on their first PROVE, so they can't be read-ahead. The crs_id is
// "<op_kind>__<field_slot>[...]" (make_crs_id), so the op-kind is its leading token.
bool ProofScheduler::prefetchable(const std::string &crs_id) {
  return crs_id.rfind("add__", 0) == 0 || crs_id.rfind("mul__", 0) == 0 ||
         crs_id.rfind("mulcp__", 0) == 0 || crs_id.rfind("addcp__", 0) == 0;
}

// The best key to read-ahead: the non-resident, prefetchable, LOAD-addressable key
// whose next scheduled use is SOONEST (Belady-forward — warm what is needed first).
// Skips keys already resident/loading (home_ present), sticky keys, and dead keys
// (no use strictly after current_op — warming them would be wasted memory).
std::string ProofScheduler::pick_prefetch() const {
  std::string best;
  std::int64_t best_next = INT64_MAX;
  for (const auto &kv : slots_) {
    const std::string &id = kv.first;
    const CrsKeySlot &slot = kv.second;
    if (home_.find(id) != home_.end()) continue;   // already resident or being loaded
    if (sticky_.count(id)) continue;               // bootstrap keys aren't crs_only
    if (!prefetchable(id)) continue;               // deferred op: warms on first PROVE
    if (no_prefetch_.count(id)) continue;          // server already refused to warm it
    if (slot.load_topo.empty()) continue;          // no representative topo to LOAD
    const std::int64_t nu = slot.next_use_op_inclusive(current_op_);
    if (nu == CrsKeySlot::kNever) continue;        // dead from here on: don't warm
    if (nu < best_next) {
      best_next = nu;
      best = id;
    }
  }
  return best;
}

// Read-ahead one key onto a server with free capacity. Bounded by keys_per_gpu (never
// over-admits — prefetch must leave room for real admits), so it fills to capacity and
// then naturally stops until an eviction or completion frees a slot.
bool ProofScheduler::try_prefetch() {
  if (!cfg_.prefetch || finishing_) return false;
  const std::string id = pick_prefetch();
  if (id.empty()) return false;
  const int s = pick_server_with_capacity();
  if (s < 0) return false;
  // A read-ahead LOAD must never take the LAST free server on a device. Admission
  // skips unavailable servers, so a GPU whose servers are all mid-prefetch is
  // invisible to placement and can finish the run with NO keys homed to it.
  // Measured at per_gpu_servers=3: 12 prefetches across 24 servers left gpu2/gpu3/
  // gpu7 with zero keys and ~12% duty while the other five ran at ~63-75%.
  // Prefetch is opportunistic -- skipping a pass costs nothing, the key still warms
  // on its first PROVE. Guarded on gpu_servers>1 so per_gpu_servers=1 (where every
  // device has exactly one server, and this test would block prefetch entirely)
  // keeps its previous behaviour.
  const int g = servers_[s].gpu;
  if (gpu_servers(g) > 1 && gpu_free(g) <= 1) return false;
  dispatch_load(s, id);
  return true;
}

void ProofScheduler::dispatch_load(int s, const std::string &crs_id) {
  // Exclusive: never start a read-ahead beside a running proof (the residency
  // bookkeeping below assumes this server has nothing else in flight).
  if (!servers_[s].idle()) return;
  CrsKeySlot &slot = slots_[crs_id];
  // Optimistically mark resident so capacity accounting + the home_ guard treat the key
  // as placed here; rolled back in on_reply if the server couldn't warm it (deferred/ERR).
  home_[crs_id] = s;
  servers_[s].resident.insert(crs_id);
  charge_resident_bytes(crs_id);
  ServerState &srv = servers_[s];
  srv.exclusive_inflight = true;   // a LOAD owns the server; no prove alongside it
  srv.jobs[kExclusiveJobId] = ServerState::Job{ServerState::Op::Load, crs_id, {}, 1};
  refresh_available(srv);
  sched_trace("LOAD", s, crs_id, 0);
  svc_.send(s, "LOAD " + std::to_string(slot.load_mod_count) + " " + slot.load_topo);
}

std::int64_t ProofScheduler::x_ops() const {
  // v1: a fixed floor. Measured reload_time/time_per_op calibration is a follow-up.
  return cfg_.evict_min_ops;
}

void ProofScheduler::dispatch_prove(int s, const std::string &crs_id, bool admit) {
  CrsKeySlot &slot = slots_[crs_id];
  // Order within a key is irrelevant (proofs are independent) → pop the back O(1).
  PendingTrace pt = std::move(slot.pending.back());
  slot.pending.pop_back();
  pending_bytes_ -= std::min<std::size_t>(pending_bytes_, pt.bytes);

  if (admit) {  // first prove admits the key: mark resident + home here
    home_[crs_id] = s;
    servers_[s].resident.insert(crs_id);
    charge_resident_bytes(crs_id);
    // HECATE_SCHED_DEBUG=1: one line per key ADMISSION recording where it landed and
    // how much total work the sidecar says it will carry. `uses` is the lookahead
    // signal -- a key homed here will pull ALL of its remaining proofs onto this GPU,
    // so admitting two heavy keys to one device is what strands the others.
    static const bool place_dbg = std::getenv("HECATE_SCHED_DEBUG") != nullptr;
    if (place_dbg)
      std::fprintf(stderr,
                   "[sched-place] admit crs_id=%s server=%d gpu=%d "
                   "gpu_busy=%d resident_here=%zu uses=%zu proven=%llu\n",
                   crs_id.c_str(), s, servers_[s].gpu, gpu_busy(servers_[s].gpu),
                   servers_[s].resident.size(), slot.use_ops.size(),
                   (unsigned long long)slot.proven);
  }

  // BATCHING. Everything queued behind this key that proves the SAME (mod_count,
  // aux, limb, topo) is provable in one call, and the prover can then share the
  // per-key work between them -- the a_vec matrix A (index*n AES blocks, too large
  // to keep resident on the big keys, so it was re-derived for every proof) and the
  // enc_qs upload. Those two are what made a key's Nth proof cost the same as its
  // first. `slot.pending` is already exactly this queue, grouped by crs_id; this
  // drains a RUN of it instead of a single entry.
  //
  // Match on (limb, topo), NOT on the whole tail. Those two are what select the
  // key -- one crs_id legitimately holds traces that differ in mod_count and aux
  // (rescale's four LIMB_0_Q14_28 proofs carry mod_count 1..4 and a different
  // dropped prime each, because make_crs_id ignores mod_count for these ops: the
  // R1CS shape does not depend on it, only the witness does). Requiring the whole
  // tail to match therefore batched nothing at all. mod_count and aux travel
  // PER TRACE in the command instead.
  //
  // Matching still has to be checked rather than assumed from the crs_id: sticky
  // bootstrap keys group by topology_key+aux and can hold several limbs behind one
  // id (relin__P0_28__g1 queues RELIN_LIMB_1..5_P0_28 together), and those are
  // genuinely different keys.
  std::vector<PendingTrace> run;
  const std::size_t cap = batch_cap();
  if (!pt.region && cap > 1 && pt.args.size() >= 5) {
    auto same_key = [&pt](const PendingTrace &o) {
      return !o.region && o.args.size() >= 5 && o.args[3] == pt.args[3] &&
             o.args[4] == pt.args[4];
    };
    for (std::size_t i = slot.pending.size(); i-- > 0 && run.size() + 1 < cap;) {
      if (!same_key(slot.pending[i])) continue;
      pending_bytes_ -= std::min<std::size_t>(pending_bytes_, slot.pending[i].bytes);
      run.push_back(std::move(slot.pending[i]));
      slot.pending.erase(slot.pending.begin() + static_cast<long>(i));
    }
  }

  // PROVE_REGION carries N member files behind one key; PROVE carries one trace;
  // PROVE_BATCH carries N traces that all prove one (limb, topo). All three leave
  // the CRS resident in the server's ProverContext, so the NEXT queued trace for
  // this key short-circuits ensure_crs and skips the disk load entirely.
  //
  // `op=<n>` leads the arguments. The prover does not know which program op it is
  // working on -- the command carries a trace file, a limb and a topology key --
  // but the proof ARTIFACT it writes has to be attributable to one, or an
  // independent verifier cannot place it in the program (and would read every
  // artifact as undeclared). The scheduler dispatched the job, so it is the one
  // component that knows. A leading `op=` token is unambiguous: the next
  // positional is a path or a count, neither of which can start with "op=".
  // PROVE_BATCH instead carries one op# per trace, inline before each file.
  std::string line;
  if (!run.empty()) {
    // PROVE_BATCH <limb> <topo> <n> then per trace: <op> <mod_count> <aux> <file> <bytes>
    line = "PROVE_BATCH " + pt.args[3] + " " + pt.args[4] + " " +
           std::to_string(run.size() + 1);
    auto add = [&line](const PendingTrace &t) {
      line += " " + std::to_string(t.op_index) + " " + t.args[1] + " " + t.args[2] +
              " " + t.file + " " + t.args[0];
    };
    add(pt);
    for (const auto &t : run) add(t);
  } else {
    const std::string op_tag = " op=" + std::to_string(pt.op_index);
    line = pt.region ? ("PROVE_REGION" + op_tag) : ("PROVE" + op_tag + " " + pt.file);
    for (const auto &a : pt.args) line += " " + a;
  }

  static const bool batch_dbg = std::getenv("HECATE_SCHED_DEBUG") != nullptr;
  if (batch_dbg && !pt.region)
    std::fprintf(stderr,
                 "[sched-batch] crs_id=%s batch=%zu still_queued=%zu cap=%zu "
                 "limb=%s topo=%s\n",
                 crs_id.c_str(), run.size() + 1, slot.pending.size(), batch_cap(),
                 pt.args.size() > 4 ? pt.args[3].c_str() : "?",
                 pt.args.size() > 4 ? pt.args[4].c_str() : "?");

  ServerState &srv = servers_[s];
  // Tag the job so its reply can be matched when several are in flight here. The
  // token goes right after the command word; the server echoes it back.
  const std::string job_id = std::to_string(++job_seq_);
  srv.jobs[job_id] = ServerState::Job{ServerState::Op::Prove, crs_id,
                                      std::move(pt), run.size() + 1};
  refresh_available(srv);
  const std::size_t sp = line.find(' ');
  line = (sp == std::string::npos ? line : line.substr(0, sp)) + " id=" + job_id +
         (sp == std::string::npos ? std::string() : line.substr(sp));
  sched_trace("SEND", s, crs_id, run.size() + 1);
  svc_.send(s, line);
}

void ProofScheduler::dispatch_evict(int s, const std::string &crs_id) {
  ServerState &srv = servers_[s];
  srv.exclusive_inflight = true;   // never evict a key out from under a live proof
  srv.jobs[kExclusiveJobId] = ServerState::Job{ServerState::Op::Evict, crs_id, {}, 1};
  refresh_available(srv);
  sched_trace("EVICT", s, crs_id, 0);
  svc_.send(s, "EVICT " + crs_id);
}

void ProofScheduler::on_reply(int server, const std::string &line) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (server < 0 || server >= static_cast<int>(servers_.size())) return;
  // Lifecycle lines are unsolicited (not a command reply) — ignore.
  if (line.rfind("OK READY", 0) == 0 || line.rfind("OK PONG", 0) == 0 ||
      line.rfind("OK BYE", 0) == 0)
    return;

  ServerState &srv = servers_[server];
  // Match the reply to ITS job. A tagged reply names the job; an untagged one is a
  // LOAD/EVICT (exclusive, one at a time) or a server that predates the tag, in
  // which case there is at most one job to attribute it to anyway.
  std::string job_key = kExclusiveJobId;
  if (const auto ip = line.find(" id="); ip != std::string::npos) {
    const std::size_t b = ip + 4;
    const std::size_t e = line.find(' ', b);
    job_key = line.substr(b, e == std::string::npos ? std::string::npos : e - b);
  } else if (srv.jobs.size() == 1) {
    job_key = srv.jobs.begin()->first;
  }
  auto jit = srv.jobs.find(job_key);
  if (jit == srv.jobs.end()) {
    std::fprintf(stderr,
                 "[scheduler] reply from server %d names job '%s' that is not in "
                 "flight here -- dropping: %s\n",
                 server, job_key.c_str(), line.c_str());
    return;
  }
  const ServerState::Op op = jit->second.op;
  const std::string id = jit->second.crs;
  sched_trace("REPLY", server, id, static_cast<std::size_t>(op));
  // Boundary-port observations no longer come back over this pipe. They used to
  // arrive as 64-bit FNV digests (a port's real contents are ~128 kB, too much to
  // ship per proof) and be attributed here to the job the server was running. That
  // whole arrangement is gone: FNV is trivially collidable, so the digests could
  // not carry a security claim, and a party that should be making this comparison
  // holds the statements anyway. Each prover now writes proof artifacts
  // (--proof-dir) and the `verify` binary does the composition check afterwards,
  // over the values themselves.
  // The prover reports the size of any key it just made resident (crs_bytes=N,
  // 0 when the key was already warm). Only it knows: the plan carries no size and
  // the FNV cache filename is not derivable from a crs_id.
  if (!id.empty()) {
    const auto bp = line.find("crs_bytes=");
    if (bp != std::string::npos) {
      const std::size_t b = static_cast<std::size_t>(
          std::strtoull(line.c_str() + bp + 10, nullptr, 10));
      if (b > 0) {
        key_bytes_[id] = b;
        max_key_bytes_ = std::max(max_key_bytes_, b);
        // Replace the dispatch-time charge (an estimate on a first load) with the
        // real size.
        auto ch = charged_bytes_.find(id);
        if (ch != charged_bytes_.end()) {
          resident_bytes_ = resident_bytes_ - std::min(resident_bytes_, ch->second) + b;
          ch->second = b;
        }
      }
    }
  }
  // Read what this job carried BEFORE dropping it: the batch size decides how many
  // traces the single reply credits, and it belongs to the job, not the server.
  const std::size_t job_batch = jit->second.batch ? jit->second.batch : 1;
  srv.jobs.erase(jit);
  if (op != ServerState::Op::Prove) srv.exclusive_inflight = false;
  refresh_available(srv);

  if (op == ServerState::Op::Prove) {
    // One reply covers every trace the command carried (PROVE_BATCH drains a run
    // of them), so credit the whole batch or the drain never reaches zero.
    const std::size_t n = job_batch;
    if (line.rfind("OK PROVE", 0) == 0) {
      auto it = slots_.find(id);
      if (it != slots_.end()) it->second.proven += n;
      tally_.proved += n;
    } else {
      tally_.failed += n;  // ERR: the CRS still loaded, so the key stays resident
    }
  } else if (op == ServerState::Op::Load) {
    // Read-ahead completion. "OK LOAD warmed=<n> deferred=<m>": n>=1 means the CRS is
    // now resident in the server's ctx cache, so the optimistic residency stands and a
    // future trace for this key drains for free. Otherwise (ERR, or deferred with
    // warmed=0) the server did NOT load it — roll back so it's admitted on first PROVE.
    bool warmed = false;
    if (line.rfind("OK LOAD", 0) == 0) {
      const auto p = line.find("warmed=");
      warmed = p != std::string::npos &&
               std::strtol(line.c_str() + p + 7, nullptr, 10) > 0;
    }
    if (warmed) {
      ++tally_.prefetched;
    } else {
      srv.resident.erase(id);
      home_.erase(id);
      drop_resident_bytes(id);
      // The server could not warm it, so STOP offering it to prefetch. Without
      // this the rollback restores exactly the state pick_prefetch selected from,
      // and it re-picks the same key on the very next pass: measured 385 futile
      // LOAD round-trips for one mulcp key in a 65s run, each one occupying a
      // server. The key still warms normally on its first PROVE -- this only
      // removes it from read-ahead, which is what "deferred" means.
      no_prefetch_.insert(id);
    }
  } else if (op == ServerState::Op::Evict) {
    // OK or ERR: either way the key is no longer resident here.
    srv.resident.erase(id);
    home_.erase(id);
    drop_resident_bytes(id);
    ++tally_.evicts;
    const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_)
            .count();
    std::fprintf(stderr, "[scheduler] evict #%ld crs_id=%s server=%d t=%.1fs\n",
                 tally_.evicts, id.c_str(), server, t);
    std::fflush(stderr);
  }

  try_dispatch();
}

bool ProofScheduler::all_drained() const {
  for (const auto &kv : slots_)
    if (kv.second.queued() > 0) return false;
  for (const auto &s : servers_)
    if (!s.available) return false;
  return true;
}

ProofScheduler::Tally ProofScheduler::finish() {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    finishing_ = true;
    try_dispatch();
  }
  // Wait for the drain. HECATE_SCHED_DEBUG=1 logs a concise progress line every 30s
  // (queued slots + per-server busy state) so a genuinely stuck run is diagnosable;
  // silent otherwise. Slow proofs (e.g. 60-bit big-int CRS gen) legitimately hold a
  // server busy for minutes — that is progress, not a stall.
  const bool dbg = std::getenv("HECATE_SCHED_DEBUG") != nullptr;
  {
    std::unique_lock<std::mutex> lk(mtx_);
    while (!all_drained()) {
      if (done_cv_.wait_for(lk, std::chrono::seconds(30),
                            [this] { return all_drained(); }))
        break;
      if (!dbg) continue;
      std::size_t queued = 0, busy = 0;
      for (const auto &kv : slots_) queued += kv.second.queued();
      for (const auto &s : servers_) busy += s.available ? 0 : 1;
      std::fprintf(stderr,
                   "[scheduler] draining: %zu trace(s) queued, %zu/%zu server(s) "
                   "busy\n",
                   queued, busy, servers_.size());
      std::fflush(stderr);
    }
  }
  for (int s = 0; s < static_cast<int>(servers_.size()); ++s)
    svc_.send(s, "QUIT");
  svc_.stop();
  std::lock_guard<std::mutex> lk(mtx_);
  std::fprintf(stderr,
               "[scheduler] tally: proved=%ld failed=%ld evicts=%ld prefetched=%ld\n",
               tally_.proved, tally_.failed, tally_.evicts, tally_.prefetched);
  // COMPLETENESS. Every trace handed to on_trace/on_region must come back as a
  // proof or a failure. A dispatch that dies inside the server (CUDA OOM in the
  // batched multi-exp, a killed child) returns fewer verdicts than it was given,
  // and nothing else notices: measured at per_gpu_servers=8, a run proved 95 of
  // 114 ops and still reported failed=0 -- it just finished 6s sooner. An
  // unproven op is an unproven op, so name the gap here rather than let a short
  // run look like a fast one.
  std::size_t submitted = 0;
  for (const auto &kv : slots_) submitted += kv.second.proven + kv.second.queued();
  const long accounted = tally_.proved + tally_.failed;
  if (static_cast<long>(submitted) != accounted)
    std::fprintf(stderr,
                 "[scheduler] INCOMPLETE: %zu trace(s) submitted but only %ld "
                 "accounted for (proved+failed) -- %ld op(s) have NO proof\n",
                 submitted, accounted,
                 static_cast<long>(submitted) - accounted);
  std::fflush(stderr);
  return tally_;
}

std::size_t ProofScheduler::resident_total() const {
  std::lock_guard<std::mutex> lk(mtx_);
  std::size_t n = 0;
  for (const auto &s : servers_) n += s.resident.size();
  return n;
}

}  // namespace vfhe

// ---- C ABI ------------------------------------------------------------------
#include "vfhe/ProofSchedulerC.h"

struct vfhe_sched {
  vfhe::PipeServicer svc;
  vfhe::ProofScheduler sched;
  vfhe_sched(const char *tool, const char *backend, int nGPU, const char *logDir,
             int keys_per_gpu, long evict_min_ops)
      : svc(tool ? tool : "", backend ? backend : "lattigo", nGPU,
            logDir ? logDir : ""),
        sched(svc, make_cfg(keys_per_gpu, evict_min_ops)) {}
  static vfhe::SchedulerConfig make_cfg(int kpg, long emo) {
    vfhe::SchedulerConfig c;
    if (kpg > 0) c.keys_per_gpu = kpg;
    if (emo > 0) c.evict_min_ops = emo;
    // Read-ahead is on by default; HECATE_SCHED_PREFETCH=0 disables it (A/B testing
    // the prefetch win against the old lazy-load behavior).
    if (const char *pf = std::getenv("HECATE_SCHED_PREFETCH"))
      c.prefetch = std::string(pf) != "0";
    // Host residency ceiling in GB across every server. keys_per_gpu counts KEYS and
    // cannot bound memory when keys span 1..18 GB; this does. Unset = unlimited (the
    // historical behaviour).
    if (const char *hb = std::getenv("HECATE_SCHED_HOST_GB")) {
      const double gb = std::strtod(hb, nullptr);
      if (gb > 0)
        c.host_resident_budget =
            static_cast<std::size_t>(gb * 1024.0 * 1024.0 * 1024.0);
    }
    return c;
  }
};

extern "C" {

vfhe_sched *vfhe_sched_new(const char *tool, const char *backend, int nGPU,
                           const char *logDir, int keys_per_gpu,
                           long evict_min_ops) {
  return new vfhe_sched(tool, backend, nGPU, logDir, keys_per_gpu, evict_min_ops);
}

void vfhe_sched_load_sidecar(vfhe_sched *s, const char *sidecar_path) {
  if (s && sidecar_path) s->sched.load_sidecar(sidecar_path);
}

void vfhe_sched_start(vfhe_sched *s) {
  if (s) s->sched.start();
}

void vfhe_sched_on_trace(vfhe_sched *s, const char *topo, unsigned op,
                         unsigned limb, unsigned mod_count,
                         unsigned long long aux, const char *file,
                         unsigned long long bytes) {
  if (s && topo && file)
    s->sched.on_trace(topo, op, limb, mod_count, aux, file, bytes);
}

void vfhe_sched_on_region(vfhe_sched *s, const char *topo, unsigned op,
                          unsigned limb, unsigned mod_count,
                          const char *cmd_tail) {
  if (!s || !topo || !cmd_tail) return;
  s->sched.on_region(topo, op, limb, mod_count, cmd_tail);
}

void vfhe_sched_finish(vfhe_sched *s, long *proved, long *failed, long *evicts) {
  if (!s) return;
  const vfhe::ProofScheduler::Tally t = s->sched.finish();
  // Every proof is in and every reply has been attributed: this is the point at
  // which the declared op-to-op hand-offs can be walked. Reported here rather
  // than from a destructor so it fires under the Go driver too.
  s->sched.chain_report(std::cerr);
  if (proved) *proved = t.proved;
  if (failed) *failed = t.failed;
  if (evicts) *evicts = t.evicts;
}

void vfhe_sched_free(vfhe_sched *s) { delete s; }

}  // extern "C"
