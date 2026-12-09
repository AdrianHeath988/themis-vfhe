// vfhe_prove_tool — standalone lattice-zksnark prover invoked out-of-process by
// the Go/Lattigo runtime (which can't link the C++ prover into its c-shared lib
// cleanly). Reads a raw trace buffer + a list of (limb, topology_key) entries,
// runs the SAME LatticeZKSink the SEAL backend uses, and exits 0 iff every proof
// verifies. The backend tag selects the trace semantics (add/mul are shared).
//
// usage: vfhe_prove_tool <backend> <trace_file> <bytes> <mod_count> <aux_prime>
//                        <limb0> <topo0> [<limb1> <topo1> ...]
//
// aux_prime carries the op's auxiliary modulus: q_last (the dropped prime) for
// rescale, P for key-switch, 0 for add/mul. The shared LatticeZKSink uses it for
// the producing-side binding proofs.

#include "vfhe/BackendKind.h"
#include "vfhe/CrsGenOnly.h"
#include "vfhe/LatticeZKSink.h"
#include "vfhe/CrsPlan.h"

#include <execinfo.h>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <condition_variable>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---- Persistent resident-key server (build step 1 of the runtime scheduler) ----
//
// The pool's spawn-a-child-per-trace model re-loads every CRS from disk on each
// job (~5.7s even on a cache hit) because the process EXITS after one proof. This
// server keeps ONE LatticeZKSink alive for the process lifetime, so every CRS it
// touches stays resident in the sink's magic-static ctx cache (get_*_ctx →
// ensure_crs's `if (crs) return;` short-circuit). The scheduler pins the server to
// one GPU via CUDA_VISIBLE_DEVICES and drives it with line commands; the server
// never sees trace BYTES over the wire — only on-disk paths.
//
// Protocol: one command per line on stdin, one reply per command on the response
// channel (fd 3 if the parent opened it — keeping control separate from the
// prover's noisy stdout/stderr — else stdout so a human can drive it by hand).
//   READY line at startup: OK READY backend=<b>
//   PING                                  -> OK PONG
//   LOAD  <mod_count> <topo> [<topo> ...] -> OK LOAD warmed=<n> deferred=<m>
//   PROVE [op=<n>] <file> <bytes> <mod_count> <aux> <limb> <topo> [<limb> <topo> ...]
//                                         -> OK PROVE pass=<d> fail=<d> skipped=<d>
//     op=<n> is the program op index this trace belongs to. Optional (a hand-driven
//     session may omit it), but a proof artifact written without it cannot be
//     attributed to the program and `verify` will report it as undeclared.
//   EVICT <crs_id> [<crs_id> ...]         -> OK EVICT freed=<n> notfound=<m> resident=<r>
//   QUIT | EXIT | EOF                     -> OK BYE, exit 0
// Any failure -> "ERR <CMD> <detail>"; the scheduler reads the reply line, not the
// exit code (a crash/OOM just closes the pipe and the scheduler respawns).

// Response channel, resolved once. fd 3 when open, else stdout.
FILE *server_resp() {
  static FILE *r = [] () -> FILE * {
    if (::fcntl(3, F_GETFD) != -1)
      if (FILE *f = ::fdopen(3, "w")) return f;
    return stdout;
  }();
  return r;
}

// Serialised: with worker threads several jobs finish at once, and an interleaved
// write would splice two reply lines into one the scheduler cannot parse.
void reply(const std::string &line) {
  static std::mutex m;
  std::lock_guard<std::mutex> lk(m);
  FILE *r = server_resp();
  std::fputs(line.c_str(), r);
  std::fputc('\n', r);
  std::fflush(r);
}

// How many proofs this server runs at once. 1 (the default) keeps the historical
// behaviour exactly: the reader thread executes each command inline, replies in
// command order, and nothing below ever runs concurrently.
//
// Above 1, PROVE/PROVE_REGION/PROVE_BATCH are handed to workers and their replies
// come back OUT OF ORDER, which is why every such command carries an id= the reply
// echoes. LOAD/EVICT/PING stay on the reader thread: EVICT frees a key that a
// running proof may hold, so the scheduler only issues it when this server has no
// proof in flight, and keeping it inline preserves that.
int server_threads() {
  static const int w = [] {
    if (const char *e = std::getenv("HECATE_SERVER_THREADS")) {
      const long v = std::strtol(e, nullptr, 10);
      if (v > 0) return static_cast<int>(v);
    }
    return 1;
  }();
  return w;
}

// The id= token the scheduler tags a job with, echoed in its reply so replies can
// be matched to jobs when they arrive out of order. Absent (hand-driven session or
// an older scheduler) -> empty, and the reply carries no id, exactly as before.
std::string take_job_id(std::istringstream &is) {
  const std::streampos save = is.tellg();
  std::string tok;
  if ((is >> tok) && tok.rfind("id=", 0) == 0) return tok.substr(3);
  is.clear();
  is.seekg(save);
  return std::string();
}
inline std::string id_tag(const std::string &id) {
  return id.empty() ? std::string() : (" id=" + id);
}

// add/mul/mulcp/addcp have a fixed per-limb R1CS whose SHAPE needs no trace, so
// their CRS can be warmed via generate_crs_only. rotate is also crs_only-capable:
// its output-automorphism permutation is rebuilt from the rotation offset baked
// into the topology_key (ROTATE_OFF<token>_...), no trace advice. (relin/rescale
// bake catalog primes and warm on first PROVE via their own crs_only path.)
//
// The bootstrap ops are crs_only-capable too: MODUP takes its source prime from the
// catalog, and the multi-P family (MPKS/MPKSD/MPKSC/MPRANGE/MDP/MDRANGE) sizes its
// board from the L/nP/k tokens in the topology_key plus the RNS header + automorphism
// in the public-constants manifest. They therefore require HECATE_CRS_PUBCONST to
// point at a manifest captured from a prove run (HECATE_PUBCONST_WRITE); without one
// generate_crs_only reports the missing key and warming is skipped rather than
// silently generating a CRS for the wrong R1CS.
bool topo_is_crs_only_capable(const std::string &t) {
  return t.rfind("ADD_", 0) == 0 || t.rfind("MUL_", 0) == 0 ||
         // The plaintext ops are marked PMUL_/PADD_ (crs_id_for maps those to the
         // "mulcp"/"addcp" op kinds). The MULCP_/ADDCP_ spellings never appear as a
         // topology key, so testing only for those made every plaintext-op LOAD
         // report "deferred" -- and the scheduler's rollback then re-picked the key
         // forever. Accept both.
         t.rfind("PMUL_", 0) == 0 || t.rfind("PADD_", 0) == 0 ||
         t.rfind("MULCP_", 0) == 0 || t.rfind("ADDCP_", 0) == 0 ||
         t.rfind("NEG_", 0) == 0 || t.rfind("MODSWITCH_", 0) == 0 ||
         t.rfind("ROTATE_", 0) == 0 || t.rfind("RSDROP_", 0) == 0 ||
         t.rfind("MODUP", 0) == 0 || t.rfind("MPKS", 0) == 0 ||
         t.rfind("MPRANGE", 0) == 0 || t.rfind("MDP", 0) == 0 ||
         t.rfind("MDRANGE", 0) == 0;
}

// Prove one trace file's (limb,topo) entries against the RESIDENT sink. Returns
// pass/fail/skipped DELTAS for this call (the sink's counters are cumulative).
struct ProveDelta {
  long pass = 0, fail = 0, skipped = 0;
  bool ok = true;
  std::string err;
};
ProveDelta prove_one(
    vfhe::LatticeZKSink &sink, const std::string &trace_file, std::size_t bytes,
    std::uint32_t mod_count, std::uint64_t aux_prime,
    const std::vector<std::pair<std::uint32_t, std::string>> &entries) {
  const long p0 = static_cast<long>(sink.proof_pass_count());
  const long f0 = static_cast<long>(sink.proof_fail_count());
  const long s0 = static_cast<long>(sink.proof_skipped_count());
  auto deltas = [&](bool ok, std::string err) {
    return ProveDelta{static_cast<long>(sink.proof_pass_count()) - p0,
                      static_cast<long>(sink.proof_fail_count()) - f0,
                      static_cast<long>(sink.proof_skipped_count()) - s0, ok,
                      std::move(err)};
  };

  std::vector<std::uint8_t> buf(bytes);
  {
    std::ifstream f(trace_file, std::ios::binary);
    f.read(reinterpret_cast<char *>(buf.data()),
           static_cast<std::streamsize>(bytes));
    if (!f) return deltas(false, "read-failed " + trace_file);
  }
  try {
    for (const auto &e : entries) {
      // crs_genonly_done is per-ENTRY, not per-invocation. ensure_crs throws it
      // once a shape's key is baked (and also when the key already EXISTS, so a
      // resumed bake skips it cheaply). One trace commonly carries many entries --
      // a rotate/relin dispatches all 8 key-switch factors, each its own R1CS and
      // its own key -- so catching this around the whole loop made the FIRST entry
      // abort the rest, and the bake could never converge: every later factor's key
      // stayed missing, and re-running just threw on entry 0 again (which now
      // exists) without ever reaching them. Swallow it here and keep going so a
      // single gen-only pass warms EVERY shape the trace needs.
      try {
        sink.on_trace_complete(e.second, e.first, mod_count, buf.data(), bytes,
                               aux_prime);
      } catch (const vfhe::crs_genonly_done &) {
        continue;
      }
    }
  } catch (const std::exception &ex) {
    return deltas(false, ex.what());
  } catch (...) {
    return deltas(false, "unknown-exception");
  }
  return deltas(true, "");
}

// Consume a leading "op=<n>" token, if present, and announce it to the sink.
//
// The prover is told which trace, limb and topology to prove -- never which
// program op it is. That was fine while the only consumer was an in-process
// check, but a proof ARTIFACT has to name its op or no independent verifier can
// place it in the program. The dispatcher (scheduler, or the Go VM) knows, so it
// prefixes the command; unset leaves the sink's UINT32_MAX sentinel, which marks
// the artifact unattributable rather than inventing an index.
void take_op_index(std::istringstream &is) {
  const std::streampos save = is.tellg();
  std::string tok;
  if ((is >> tok) && tok.rfind("op=", 0) == 0) {
    vfhe::LatticeZKSink::set_op_index(
        static_cast<std::uint32_t>(std::strtoul(tok.c_str() + 3, nullptr, 10)));
    return;
  }
  is.clear();
  is.seekg(save);  // no op= token: put the positional back
}

// Bytes the last prove/load made newly resident in this server, consumed once.
// The scheduler needs a BYTE-denominated residency budget but cannot know key sizes
// itself: the compile-time plan carries no size and the FNV-addressed cache filename
// is not derivable from a crs_id. Only the prover, which just opened the file, knows.
static std::string crs_bytes_tag() {
  const std::uint64_t b = vfhe::LatticeZKSink::take_last_resident_crs_bytes();
  return " crs_bytes=" + std::to_string(b);
}

// The reply used to carry an `obs=` tag: this proof's boundary ports as 64-bit
// FNV digests, drained unlabelled for the scheduler to attribute. It is gone.
//
// The digest existed only to fit an observation down this pipe -- a port's real
// contents are ~128 kB. But FNV is a hash-table hash, invertible step by step, so
// an adversary that controls both ends of a net constructs a collision rather than
// searching for one; and the party that should be doing this comparison holds the
// statements already, so it has no need of a compressed stand-in. Composition is
// now checked by `verify` over the artifacts written with --proof-dir, against the
// values themselves.

// Fixed-size worker pool. At size 1 it runs the task INLINE on the calling thread,
// so a single-worker server is byte-for-byte the old synchronous server: no thread
// is created, ordering is unchanged, and nothing below can interleave.
class WorkerPool {
 public:
  explicit WorkerPool(int n) : n_(n) {
    for (int i = 0; i < n_ && n_ > 1; ++i)
      workers_.emplace_back([this] { run(); });
  }
  ~WorkerPool() { shutdown(); }

  void post(std::function<void()> job) {
    if (n_ <= 1) { job(); return; }          // inline: identical to the old path
    {
      std::lock_guard<std::mutex> lk(m_);
      q_.push_back(std::move(job));
      ++outstanding_;
    }
    cv_.notify_one();
  }

  // Block until every posted job has finished. QUIT uses this so a shutdown cannot
  // acknowledge while proofs are still running -- the parent would see OK BYE, close
  // the pipe, and those proofs would vanish with no verdict.
  void drain() {
    if (n_ <= 1) return;
    std::unique_lock<std::mutex> lk(m_);
    done_cv_.wait(lk, [this] { return outstanding_ == 0; });
  }

  void shutdown() {
    if (n_ <= 1) return;
    { std::lock_guard<std::mutex> lk(m_); stop_ = true; }
    cv_.notify_all();
    for (auto &t : workers_) if (t.joinable()) t.join();
    workers_.clear();
  }

 private:
  void run() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) return;
        job = std::move(q_.front());
        q_.pop_front();
      }
      try {
        job();
      } catch (const std::exception &e) {
        // A worker must never die: the parent is waiting for a reply on this job and
        // would hang forever. Report and keep serving.
        std::fprintf(stderr, "[vfhe-server] worker exception: %s\n", e.what());
      } catch (...) {
        std::fprintf(stderr, "[vfhe-server] worker exception: unknown\n");
      }
      {
        std::lock_guard<std::mutex> lk(m_);
        --outstanding_;
      }
      done_cv_.notify_all();
    }
  }

  const int n_;
  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> q_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  std::size_t outstanding_ = 0;
  bool stop_ = false;
};

// One command, executed either on the reader thread (server_threads()==1) or on a
// worker. Was the body of the read loop; `continue` became `return`. `sink` is
// shared -- its per-proof state is thread_local and its shared device/CRS
// resources are locked (see LatticeZKSink / a_cache_mutex / ensure_crs).
void handle_command(vfhe::LatticeZKSink &sink, const std::string &line) {
  std::istringstream is(line);
  std::string cmd;
  if (!(is >> cmd) || cmd.empty()) return;

  if (cmd == "PING") {
    reply("OK PONG");
    return;
  }

  if (cmd == "PROVE") {
    const std::string job_id = take_job_id(is);
    vfhe::LatticeZKSink::job_counters_reset();
    take_op_index(is);
    std::string trace_file;
    std::size_t bytes = 0;
    std::uint32_t mod_count = 0;
    std::uint64_t aux = 0;
    if (!(is >> trace_file >> bytes >> mod_count >> aux)) {
      reply("ERR PROVE bad-args");
      return;
    }
    std::vector<std::pair<std::uint32_t, std::string>> entries;
    std::uint32_t limb = 0;
    std::string topo;
    while (is >> limb >> topo) entries.emplace_back(limb, topo);
    if (entries.empty()) {
      reply("ERR PROVE no-entries");
      return;
    }
    const ProveDelta d =
        prove_one(sink, trace_file, bytes, mod_count, aux, entries);
    if (!d.ok) {
      reply("ERR PROVE " + d.err);
      return;
    }
    reply("OK PROVE" + id_tag(job_id) + " pass=" + std::to_string(d.pass) +
          " fail=" + std::to_string(d.fail) +
          " skipped=" + std::to_string(d.skipped) + crs_bytes_tag());
    return;
  }

  if (cmd == "PROVE_BATCH") {
    const std::string job_id = take_job_id(is);
    vfhe::LatticeZKSink::job_counters_reset();
    // PROVE_BATCH <limb> <topo> <n>
    //             then per trace: <op> <mod_count> <aux> <file> <bytes>
    //
    // N traces that all prove the SAME (limb, topo) -- i.e. the same key --
    // handed over together so the prover can share the per-key work between
    // them (the a_vec matrix A and the enc_qs upload). The scheduler already
    // queues traces per crs_id in CrsKeySlot::pending; this is that queue
    // draining as a run instead of one at a time.
    //
    // mod_count and aux are PER TRACE, not per batch: one key legitimately
    // serves traces that differ in both (rescale's LIMB_0 proofs carry a
    // different surviving-limb count and dropped prime at each level). They
    // feed the witness, not the R1CS shape, which is why one CRS covers them.
    //
    // Each trace still gets its own board, its own proof and its own verdict:
    // the reply carries the summed pass/fail exactly as PROVE does, and the
    // per-proof "[LatticeZKSink] ... proof=" lines are unchanged.
    std::uint32_t limb = 0;
    std::string topo;
    int n = 0;
    if (!(is >> limb >> topo >> n) || n <= 0) {
      reply("ERR PROVE_BATCH bad-args");
      return;
    }
    struct Item {
      std::uint32_t op = UINT32_MAX;
      std::uint32_t mod_count = 0;
      std::uint64_t aux = 0;
      std::string file;
      std::size_t bytes = 0;
    };
    std::vector<Item> items;
    bool bad = false;
    for (int m = 0; m < n; ++m) {
      Item it;
      if (!(is >> it.op >> it.mod_count >> it.aux >> it.file >> it.bytes)) {
        bad = true;
        break;
      }
      items.push_back(std::move(it));
    }
    if (bad) { reply("ERR PROVE_BATCH bad-args"); return; }

    const long p0 = static_cast<long>(sink.proof_pass_count());
    const long f0 = static_cast<long>(sink.proof_fail_count());
    const long s0 = static_cast<long>(sink.proof_skipped_count());
    std::string err;
    sink.batch_begin();
    try {
      for (const auto &it : items) {
        std::vector<std::uint8_t> buf(it.bytes);
        std::ifstream f(it.file, std::ios::binary);
        f.read(reinterpret_cast<char *>(buf.data()),
               static_cast<std::streamsize>(it.bytes));
        if (!f) { err = "read-failed " + it.file; break; }
        vfhe::LatticeZKSink::set_op_index(it.op);
        try {
          sink.on_trace_complete(topo, limb, it.mod_count, buf.data(), it.bytes,
                                 it.aux);
        } catch (const vfhe::crs_genonly_done &) {
          return;  // key baked; nothing to prove for this entry
        }
      }
    } catch (const std::exception &ex) {
      err = ex.what();
    } catch (...) {
      err = "unknown-exception";
    }
    // ALWAYS flush, including after an error: witnesses collected before the
    // failure are still valid proofs, and leaving them parked would carry them
    // into the next batch (a different key).
    sink.batch_flush();
    if (!err.empty()) { reply("ERR PROVE_BATCH " + err); return; }
    long jp = 0, jf = 0, js = 0;
      vfhe::LatticeZKSink::job_counters_get(jp, jf, js);
      reply("OK PROVE" + id_tag(job_id) + " pass=" + std::to_string(jp) +
            " fail=" + std::to_string(jf) +
            " skipped=" + std::to_string(js) +
          " batch=" + std::to_string(items.size()) + crs_bytes_tag());
    return;
  }

  if (cmd == "PROVE_REGION") {
    const std::string job_id = take_job_id(is);
    vfhe::LatticeZKSink::job_counters_reset();
    take_op_index(is);
    // PROVE_REGION [op=<n>] <mod_count> <limb> <topo> <nmem> <file0> <bytes0> ...
    // A region/universal proof: N member traces proved TOGETHER against one
    // bundled key. Runs against the RESIDENT sink, so the second and later
    // PROVE_REGIONs for the same crs_id short-circuit ensure_crs and skip the
    // disk load -- the whole point of routing these here instead of the
    // spawn-per-proof pool, which re-loaded the key in a fresh process every
    // time (measured 1.97 proofs per CRS load at alpha=0.5 vs 4.05 at 2.0).
    std::uint32_t mod_count = 0, limb = 0;
    std::string topo;
    int nmem = 0;
    if (!(is >> mod_count >> limb >> topo >> nmem) || nmem <= 0) {
      reply("ERR PROVE_REGION bad-args");
      return;
    }
    std::vector<std::vector<std::uint8_t>> bufs;
    bool bad = false;
    for (int m = 0; m < nmem; ++m) {
      std::string file;
      std::size_t bytes = 0;
      if (!(is >> file >> bytes)) { bad = true; break; }
      std::vector<std::uint8_t> b(bytes);
      std::ifstream f(file, std::ios::binary);
      f.read(reinterpret_cast<char *>(b.data()),
             static_cast<std::streamsize>(bytes));
      if (!f) { bad = true; break; }
      bufs.push_back(std::move(b));
    }
    if (bad) { reply("ERR PROVE_REGION read-failed"); return; }
    // Optional trailing "--seg <offset>": where these member traces sit on a
    // GROUPED board (several region shapes concatenated into one key). Absent = 0,
    // the ungrouped case.
    //
    // This MUST be parsed here and not only on the --prove-region argv path: the
    // scheduler is the live route (sched_pool.submitRegion forwards the whole tail
    // to this command), so dropping it here silently placed every segment at
    // offset 0 -- shape B's traces filling shape A's board positions. The buffer
    // COUNT still matched, so the count-mismatch guard never fired; it showed up
    // only as an unsatisfied R1CS.
    std::uint32_t seg_offset = 0;
    for (std::string tok; is >> tok;)
      if (tok == "--seg") { is >> seg_offset; break; }
    const long p0 = static_cast<long>(sink.proof_pass_count());
    const long f0 = static_cast<long>(sink.proof_fail_count());
    bool ok = false;
    try {
      ok = sink.prove_region(topo, bufs, limb, mod_count, seg_offset);
    } catch (const vfhe::crs_genonly_done &) {
      ok = true;  // key baked; gen-only pass, nothing to prove
    } catch (const std::exception &ex) {
      reply(std::string("ERR PROVE_REGION ") + ex.what());
      return;
    } catch (...) {
      reply("ERR PROVE_REGION unknown-exception");
      return;
    }
    // Reply with the PROVE prefix: the scheduler matches on "OK PROVE" and does
    // not need to distinguish the two job classes.
    long jp = 0, jf = 0, js = 0;
    vfhe::LatticeZKSink::job_counters_get(jp, jf, js);
    (void)p0; (void)f0;
    reply("OK PROVE" + id_tag(job_id) + " pass=" + std::to_string(jp) +
          " fail=" + std::to_string(jf) +
          " skipped=0 region=" + (ok ? "1" : "0") + crs_bytes_tag());
    return;
  }

  if (cmd == "LOAD") {
    std::uint32_t mod_count = 0;
    if (!(is >> mod_count)) {
      reply("ERR LOAD bad-args");
      return;
    }
    // Read-ahead for crs_only-capable shapes: confirm the key is in the store. This
    // is a PRESENCE PROBE, never generation. It used to scope HECATE_CRS_GENONLY=1
    // here, which made ensure_crs mint any missing planned key -- proving key AND
    // .vk -- inside the untrusted prover, and rewrite the verifier-trusted .meta of
    // present ones. A missing key is now reported as `missing` (warmed=0, so the
    // scheduler drops it from read-ahead); a PROVE that needs it aborts in ensure_crs.
    struct ProbeScope {
      ProbeScope() { vfhe::g_crs_presence_probe = true; }
      ~ProbeScope() { vfhe::g_crs_presence_probe = false; }
    } probe_scope;
    long warmed = 0, deferred = 0, missing = 0;
    std::string err;
    std::string topo;
    while (is >> topo) {
      if (!topo_is_crs_only_capable(topo)) {
        ++deferred;
        continue;
      }
      try {
        sink.generate_crs_only(topo, mod_count, /*aux_prime=*/0);
      } catch (const vfhe::crs_genonly_done &) {
        ++warmed;
      } catch (const vfhe::crs_missing_at_load &) {
        ++missing;
        std::cerr << "[vfhe-server] LOAD " << topo
                  << ": no key in the store -- not generating (untrusted-prover model)\n";
      } catch (const std::exception &ex) {
        err = ex.what();
      } catch (...) {
        err = "unknown-exception";
      }
    }
    if (!err.empty()) {
      reply("ERR LOAD " + err);
      return;
    }
    reply("OK LOAD warmed=" + std::to_string(warmed) +
          " deferred=" + std::to_string(deferred) +
          " missing=" + std::to_string(missing) + crs_bytes_tag());
    return;
  }

  if (cmd == "EVICT") {
    // Free the resident CRS+VK for each crs_id (releasing its GPU/host memory).
    // A later PROVE for the same crs_id transparently re-loads it from the disk
    // cache. `resident` is the live-key count after this batch of evictions.
    std::string crs_id;
    long freed = 0, notfound = 0;
    while (is >> crs_id) (sink.evict_crs(crs_id) ? ++freed : ++notfound);
    reply("OK EVICT freed=" + std::to_string(freed) +
          " notfound=" + std::to_string(notfound) +
          " resident=" + std::to_string(sink.resident_crs_count()));
    return;
  }

  reply("ERR UNKNOWN " + cmd);
}

int run_server(const std::string &backend) {
  vfhe::LatticeZKSink sink(vfhe::backend_from_string(backend));
  std::fprintf(stderr, "[vfhe-server] backend=%s pid=%d ready (resident-key)\n",
               backend.c_str(), static_cast<int>(::getpid()));

  std::fflush(stderr);
  // Workers exist before READY so the parent never races a half-built pool. At size
  // 1 no thread is created and post() runs the task inline, which is exactly the
  // historical single-threaded server.
  WorkerPool pool(server_threads());
  if (server_threads() > 1)
    std::fprintf(stderr, "[vfhe-server] %d worker thread(s)\n", server_threads());
  reply("OK READY backend=" + backend);

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream peek(line);
    std::string cmd0;
    peek >> cmd0;
    if (cmd0 == "QUIT" || cmd0 == "EXIT") {
      pool.drain();   // finish in-flight proofs before acknowledging
      reply("OK BYE");
      break;
    }
    pool.post([&sink, line] { handle_command(sink, line); });
  }
  return 0;
}

}  // namespace

namespace {
void vfhe_fatal_signal(int sig, siginfo_t *si, void *) {
  const char *name = sig == SIGFPE    ? "SIGFPE"
                     : sig == SIGSEGV ? "SIGSEGV"
                     : sig == SIGBUS  ? "SIGBUS"
                     : sig == SIGILL  ? "SIGILL"
                                      : "signal";
  const char *why = "";
  if (sig == SIGFPE) {
    why = si->si_code == FPE_INTDIV   ? " (integer divide by zero)"
          : si->si_code == FPE_INTOVF ? " (integer overflow)"
                                      : "";
  } else if (sig == SIGSEGV) {
    why = si->si_code == SEGV_MAPERR ? " (address not mapped)"
          : si->si_code == SEGV_ACCERR ? " (bad permissions)"
                                       : "";
  }
  char buf[512];
  int n = std::snprintf(
      buf, sizeof buf,
      "\n[vfhe_prove_tool] FATAL %s%s at %p (si_code=%d)\n"
      "  A prover crash can wedge the GPU it was using -- see the RmInitAdapter\n"
      "  note above this handler. Backtrace:\n",
      name, why, si->si_addr, si->si_code);
  if (n > 0) { ssize_t w = ::write(2, buf, (size_t)n); (void)w; }
  void *frames[64];
  const int nf = ::backtrace(frames, 64);
  ::backtrace_symbols_fd(frames, nf, 2);
  // Orderly-ish teardown: reset the signal to default and re-raise, so the parent
  // still sees a real signal exit (retry/accounting upstream keys on it) but the
  // diagnostic above is already on stderr and in the job log.
  ::signal(sig, SIG_DFL);
  ::raise(sig);
}

void install_fatal_signal_guard() {
  struct sigaction sa;
  std::memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = vfhe_fatal_signal;
  sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
  sigemptyset(&sa.sa_mask);
  for (int s : {SIGFPE, SIGSEGV, SIGBUS, SIGILL}) ::sigaction(s, &sa, nullptr);
}
}  // namespace

int main(int argc, char **argv) {
  install_fatal_signal_guard();
  // --proof-dir <dir>: write one artifact per verified proof into <dir>, for the
  // independent verifier (`verify`). Consumed here and STRIPPED from argv so every
  // mode below keeps its positional layout.
  //
  // It is forwarded through the environment rather than threaded down: the sink
  // resolves the directory lazily from HECATE_VFHE_PROOF_DIR, the SEAL backend
  // drives that same sink in-process where there is no argv to extend, and the
  // scheduler's `--server` children inherit the environment — so one channel
  // covers all three entry points. Setting it before the first proof is what
  // matters, and argv parsing happens well before that.
  {
    int w = 1;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--proof-dir" && i + 1 < argc) {
        ::setenv("HECATE_VFHE_PROOF_DIR", argv[i + 1], /*overwrite=*/1);
        ++i;  // skip the value too
        continue;
      }
      // --op <n>: the program op index this invocation is proving. The one-shot
      // counterpart of the server's `op=` token — the Go VM dispatches per op and
      // knows the index; without it the artifact cannot be placed in the program.
      if (std::string(argv[i]) == "--op" && i + 1 < argc) {
        vfhe::LatticeZKSink::set_op_index(
            static_cast<std::uint32_t>(std::strtoul(argv[i + 1], nullptr, 10)));
        ++i;
        continue;
      }
      argv[w++] = argv[i];
    }
    argc = w;
  }

  // Persistent resident-key server:  vfhe_prove_tool <backend> --server
  if (argc >= 3 && std::string(argv[2]) == "--server") return run_server(argv[1]);

  // Plan-driven CRS pre-generation mode (no trace):
  //   vfhe_prove_tool <backend> --crs-only <mod_count> <topology_key> [<topo> ...]
  // Builds each op's R1CS from compile-time params alone and generates its CRS
  // (requires HECATE_CRS_GENONLY=1 + HECATE_CRS_PLAN_DIR set so ensure_crs
  // addresses the key by the compile-time crs_id). One representative
  // topology_key per distinct crs_id is enough — the dispatcher (vfhe_crs_gen)
  // supplies it from the crs_plan. Symbolic ops (add/mul/mulcp/addcp) only.
  if (argc >= 5 && std::string(argv[2]) == "--crs-only") {
    const std::string backend = argv[1];
    // The plan records mod_count=0 for shape-invariant ops (add/mul/mulcp/addcp
    // — crs_shape_depends_on_mod_count is false). on_trace_complete skips
    // limb_index >= mod_count, so use 1 as the representative single-limb circuit;
    // make_crs_id ignores mod_count for these ops, so the crs_id is unchanged.
    const std::uint32_t mod_count = std::max<std::uint32_t>(
        1u, static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10)));
    vfhe::LatticeZKSink sink(vfhe::backend_from_string(backend));
    int crs_ready = 0;
    for (int i = 4; i < argc; ++i) {
      const std::string topo = argv[i];
      try {
        sink.generate_crs_only(topo, mod_count, /*aux_prime=*/0);
      } catch (const vfhe::crs_genonly_done &) {
        std::cout << "[vfhe_prove_tool] crs-ready " << topo << " mod_count="
                  << mod_count << " (crs-only)\n";
        ++crs_ready;
      }
    }
    std::cout << "[vfhe_prove_tool] backend=" << backend
              << " crs_only_ready=" << crs_ready << " of " << (argc - 4) << "\n";
    return crs_ready == (argc - 4) ? 0 : 1;
  }

  // Region PROVE path (live region proofs):
  //   <backend> --prove-region <mod_count> <limb> <topology> <nmembers> \
  //             <file0> <bytes0> <file1> <bytes1> ...
  // Each <file> is member i's ordinary per-op trace (same format the single-op
  // provers read); they are proved TOGETHER against the region/universal key.
  if (argc >= 8 && std::string(argv[2]) == "--prove-region") {
    const std::string backend = argv[1];
    const std::uint32_t mod_count =
        static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10));
    const std::uint32_t limb =
        static_cast<std::uint32_t>(std::strtoul(argv[4], nullptr, 10));
    const std::string topo = argv[5];
    const int nmem = std::atoi(argv[6]);
    std::vector<std::vector<std::uint8_t>> bufs;
    int idx = 7;
    for (int m = 0; m < nmem; ++m) {
      if (idx + 1 >= argc) {
        std::cerr << "vfhe_prove_tool: --prove-region expected " << nmem
                  << " <file> <bytes> pairs\n";
        return 2;
      }
      const std::string file = argv[idx];
      const std::size_t bytes = std::strtoull(argv[idx + 1], nullptr, 10);
      idx += 2;
      std::vector<std::uint8_t> b(bytes);
      std::ifstream f(file, std::ios::binary);
      f.read(reinterpret_cast<char *>(b.data()),
             static_cast<std::streamsize>(bytes));
      if (!f) {
        std::cerr << "vfhe_prove_tool: --prove-region failed to read " << bytes
                  << " bytes from " << file << "\n";
        return 2;
      }
      bufs.push_back(std::move(b));
    }
    // Optional trailing "--seg <offset>": where these buffers sit on a GROUPED
    // board (several region shapes concatenated into one key). Absent = 0, which is
    // the ungrouped case and every pre-grouping caller. Parsed as a named token
    // after the <file> <bytes> pairs so the positional layout above is untouched.
    std::uint32_t seg_offset = 0;
    for (int m = idx; m + 1 < argc; ++m)
      if (std::string(argv[m]) == "--seg")
        seg_offset =
            static_cast<std::uint32_t>(std::strtoul(argv[m + 1], nullptr, 10));
    vfhe::LatticeZKSink sink(vfhe::backend_from_string(backend));
    bool ok = false;
    try {
      ok = sink.prove_region(topo, bufs, limb, mod_count, seg_offset);
    } catch (const vfhe::crs_genonly_done &) {
      // GEN-ONLY: ensure_crs persists the key and then throws this as ordinary
      // control flow. Every other entry point catches it (see the standard,
      // --crs-only and LOAD paths); this one did not, so the exception escaped
      // main() and std::terminate'd the child. The pool logged a failure the
      // gen driver never surfaced, leaving PARTIAL limb coverage -- measured on
      // RegionMiddlingBehaviour2 at alpha=0.2: the universal key baked for 4 of 6
      // limbs, another shape for 5 of 6, and one shape not at all, which then
      // aborted the prove run with "[crs] FATAL missing CRS at prove time"
      // (12 failed proofs). Region/universal keys are exactly the ones a partial
      // -admission plan depends on, so this made every middling alpha unrunnable.
      std::cout << "[vfhe_prove_tool] crs-ready " << topo << " limb=" << limb
                << " (genonly, region)\n";
      return 0;
    }
    std::cout << "[vfhe_prove_tool] prove-region " << topo << " -> "
              << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
  }

  if (argc < 8 || (argc - 6) % 2 != 0) {
    std::cerr << "usage: " << argv[0]
              << " <backend> <trace_file> <bytes> <mod_count> <aux_prime> "
                 "<limb> <topology_key> [<limb> <topology_key> ...]\n";
    return 2;
  }
  const std::string backend = argv[1];
  const std::string trace_file = argv[2];
  const std::size_t bytes = std::strtoull(argv[3], nullptr, 10);
  const std::uint32_t mod_count =
      static_cast<std::uint32_t>(std::strtoul(argv[4], nullptr, 10));
  const std::uint64_t aux_prime = std::strtoull(argv[5], nullptr, 10);

  std::vector<std::uint8_t> buf(bytes);
  {
    std::ifstream f(trace_file, std::ios::binary);
    f.read(reinterpret_cast<char *>(buf.data()),
           static_cast<std::streamsize>(bytes));
    if (!f) {
      std::cerr << "vfhe_prove_tool: failed to read " << bytes << " bytes from "
                << trace_file << "\n";
      return 2;
    }
  }

  vfhe::LatticeZKSink sink(vfhe::backend_from_string(backend));

  // Plan consumption: if HECATE_CRS_PLAN points at a crs_plan.json and
  // HECATE_CRS_PLAN_DIR at the key subdir, report coverage (work-list for
  // gen-only; upfront missing-key check before proving).
  if (const char *planPath = std::getenv("HECATE_CRS_PLAN")) {
    if (const char *planDir = std::getenv("HECATE_CRS_PLAN_DIR")) {
      vfhe::CrsPlan plan;
      if (vfhe::read_crs_plan(planPath, plan)) {
        const auto missing = vfhe::crs_plan_missing(plan, planDir, backend);
        std::cout << "[crs-plan] " << planPath << ": " << plan.entries.size()
                  << " distinct CRS, " << (plan.entries.size() - missing.size())
                  << " present, " << missing.size() << " missing for backend="
                  << backend << "\n";
        for (const auto &m : missing) std::cout << "[crs-plan]   missing " << m << "\n";
        // ...AND REFUSE. This check has always computed the right answer and then
        // proceeded anyway, which is why a missing key presents as a HANG rather
        // than an error: proving runs until it reaches the absent one, aborts a
        // child mid-flight, and the scheduler waits forever for a completion that
        // will never come. That is how the mis-slotted rescale key (§3c) showed up,
        // and it costs a run plus the time to work out that the silence means
        // "one key of N was never generated".
        //
        // The plan is the compiler's statement of every CRS the program needs, and
        // crs_id is content-derived, so "the file named by this crs_id exists" is
        // exactly the right question -- a present key IS the correct key for its
        // board, which ensure_crs then confirms against fnv_cs. Nothing is gained by
        // starting a run that cannot finish.
        //
        // Region plans make this sharper: the partition is budget-driven, so
        // anything that moves CRS SIZE can move the partition and invalidate the
        // planned key set wholesale (§4d). Recompiling and proving against the old
        // keys is a completely ordinary mistake, and this is where it should stop.
        //
        // Gen-only is the exception, and the only one: missing keys are precisely
        // what that mode exists to create.
        if (!missing.empty() && !vfhe::crs_genonly_enabled()) {
          std::cerr << "[crs-plan] REFUSING TO PROVE: " << missing.size()
                    << " of " << plan.entries.size()
                    << " planned CRS are absent for backend=" << backend
                    << ".\n[crs-plan] Generate them first (vfhe_crs_plan_gen), or"
                       " set HECATE_CRS_GENONLY=1 to bake them.\n[crs-plan] Proving"
                       " anyway would abort partway and hang the scheduler.\n";
          return 3;
        }
      } else {
        std::cerr << "[crs-plan] failed to read plan " << planPath << "\n";
      }
    }
  }

  int crs_ready = 0;  // gen-only (HECATE_CRS_GENONLY): CRS baked, prove skipped
  for (int i = 6; i + 1 < argc; i += 2) {
    const std::uint32_t limb =
        static_cast<std::uint32_t>(std::strtoul(argv[i], nullptr, 10));
    const std::string topo = argv[i + 1];
    try {
      sink.on_trace_complete(topo, limb, mod_count, buf.data(), bytes, aux_prime);
    } catch (const vfhe::crs_genonly_done &) {
      // CRS generated (or already cached) for this shape; prove skipped.
      std::cout << "[vfhe_prove_tool] crs-ready " << topo << " limb=" << limb
                << " (genonly)\n";
      ++crs_ready;
    }
  }

  if (crs_ready > 0) {
    std::cout << "[vfhe_prove_tool] backend=" << backend
              << " crs_ready=" << crs_ready << " (genonly: no proofs run)\n";
    return 0;
  }

  std::cout << "[vfhe_prove_tool] backend=" << backend
            << " passed=" << sink.proof_pass_count()
            << " failed=" << sink.proof_fail_count()
            << " skipped=" << sink.proof_skipped_count() << "\n";
  // Cross-proof chaining verdict: base-extension proofs (per RNS factor + the
  // ranges) must commit the SAME hidden shared integers — "X" (mod-down CRT) and
  // "D<i>" (mod-up digits) — matched via their PUBLIC bits across the separate
  // per-field proofs. match = a peer agreeing with the first; mismatch = divergent.
  if (sink.chain_match_count() > 0 || sink.chain_mismatch_count() > 0) {
    const bool chained = sink.chain_mismatch_count() == 0;
    std::cout << "[vfhe_prove_tool] chaining: " << (chained ? "SOUND" : "UNSOUND")
              << " (" << sink.chain_match_count() << " shared-integer matches, "
              << sink.chain_mismatch_count() << " mismatches)\n";
    if (!chained) return 1;
  }
  return sink.proof_fail_count() == 0 ? 0 : 1;
}
