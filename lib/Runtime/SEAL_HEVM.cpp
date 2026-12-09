#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>

#include <map>
#include <seal/encryptionparams.h>
#include <seal/galoiskeys.h>
#include <seal/seal.h>

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "hecate/Support/ConstData.h"
#include "vfhe/ChainVerifier.h"
#include "vfhe/CrsPlan.h"
#include "vfhe/ExpectFile.h"
#include "vfhe/MaintenanceKeys.h"
#include "vfhe/Sha256.h"
#include "hecate/Support/HEVMHeader.h"
#include "vfhe/LatticeZKSink.h"
#include "vfhe/PrimeCatalogGenerated.h"
#include "vfhe/ProverPool.h"
#include "vfhe/ProofScheduler.h"
#include "vfhe/SidecarPlan.h"
#include "vfhe/TraceLayout.h"
#include "vfhe/TraceSink.h"
// #include "hecate/Support/Support.h"

namespace {
// Catalog-driven Q-chain selection. Picks the first `count` Q-slots in the
// catalog whose bit_width matches `bit_width`. Hard-fails with actionable
// diagnostics if the catalog can't satisfy the request.
std::vector<seal::Modulus> pick_q_slot_chain(std::size_t count,
                                             std::uint8_t bit_width) {
  std::vector<seal::Modulus> moduli;
  moduli.reserve(count);
  for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i) {
    const auto &slot = vfhe::kPrimeCatalog[i];
    if (slot.role != vfhe::PrimeRole::Q || slot.bit_width != bit_width) continue;
    moduli.emplace_back(slot.value);
    if (moduli.size() == count) return moduli;
  }
  std::cerr << "vfhe::PrimeCatalog has only " << moduli.size()
            << " Q-slots of bit_width " << unsigned{bit_width}
            << " (need " << count
            << "). Edit tools/prime_catalog.spec.yaml and re-run "
               "tools/gen_prime_catalog.py.\n";
  std::abort();
}

seal::Modulus pick_p_slot(std::uint8_t bit_width) {
  for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i) {
    const auto &slot = vfhe::kPrimeCatalog[i];
    if (slot.role == vfhe::PrimeRole::P && slot.bit_width == bit_width)
      return seal::Modulus(slot.value);
  }
  std::cerr << "vfhe::PrimeCatalog has no P-slot of bit_width "
            << unsigned{bit_width}
            << ". Edit tools/prime_catalog.spec.yaml and re-run "
               "tools/gen_prime_catalog.py.\n";
  std::abort();
}

std::vector<seal::Modulus> pick_provable_chain(std::size_t q_count) {
  auto chain = pick_q_slot_chain(q_count, 28);
  // Single prover-bound 28-bit special prime (P0_28). A 60-bit P can't be
  // proven under the lattice SNARK's 128-bit limb budget (see paper).
  chain.emplace_back(pick_p_slot(28));
  return chain;
}
}  // namespace

struct SEAL_HEVM {
  hecate::ConstData constData;
  HEVMHeader header;
  ConfigBody config;
  /* std::vector<uint64_t> config_dats; */
  std::vector<HEVMOperation> ops;
  std::vector<uint64_t> arg_scale;
  std::vector<uint64_t> arg_level;
  std::vector<uint64_t> res_scale;
  std::vector<uint64_t> res_level;
  std::vector<uint64_t> res_dst;

  std::vector<seal::Ciphertext> ciphers;
  std::vector<seal::Plaintext> plains;
  std::map<uint64_t, seal::Plaintext> upscale_const;

  seal::EncryptionParameters parms;
  std::unique_ptr<seal::GaloisKeys> gal_key;
  // Retained so Galois keys can be regenerated for the loaded program's exact
  // rotation steps (see ensure_galois_keys_for_ops): the traced key-switch
  // proves one keyswitch per rotation, but SEAL's default power-of-2 key set
  // forces non-power-of-2 steps (e.g. 65 = 64+1) to decompose into multiple
  // sub-rotations, which the single-trace path cannot capture.
  std::unique_ptr<seal::SEALContext> context_;
  // The context directory this VM was loaded from, kept so loadHEVM can RE-READ
  // the published keys. See the note there for why construction time is too early.
  std::string dir_;
  seal::SecretKey secret_key_;
  bool has_secret_key_ = false;
  // PROBE mode: the client-side setup pass (client_setup) walks the program for its
  // EXPECTATIONS and dispatches no proofs. It runs the same interpreter over the same
  // schedule, so the boards it reaches and the key slices they read are the ones a
  // real run reaches -- but it produces no proof, and its ciphertext values are
  // dummies that must never be pinned.
  bool probe_ = false;
  std::unique_ptr<seal::RelinKeys> relin_key;
  std::unique_ptr<seal::Encryptor> encryptor;
  std::unique_ptr<seal::Evaluator> evaluator;
  std::unique_ptr<seal::Decryptor> decryptor;
  std::unique_ptr<seal::CKKSEncoder> encoder;

  static constexpr int N = vfhe::ActiveConfig::kPolyDegreeLog2;
  static constexpr int L = vfhe::ActiveConfig::kQChainLength;

  bool debug = false;

  vfhe::SidecarPlan sidecar;
  vfhe::NullSink null_sink;
  std::unique_ptr<vfhe::LatticeZKSink> lattice_sink;
  vfhe::TraceSink *sink = &null_sink;
  std::vector<std::uint8_t> trace_buf;
  std::uint32_t op_index = 0;

  // Streaming prover pool (opt-in via HECATE_CTOS_STREAM=1). When set, traced ops
  // dump their buffer to a file and dispatch `vfhe_prove_tool seal ...` onto a free
  // GPU (non-blocking, drained at end of run()) instead of proving inline via the
  // in-process sink. Backend-independent pool shared with the Lattigo runtime.
  std::unique_ptr<vfhe::ProverPool> pool;
  // Resident-key scheduler (opt-in via HECATE_SCHED=1; takes precedence over the
  // pool). Persistent per-GPU prover servers keep each CRS loaded across ops instead
  // of the pool's spawn-per-trace reload. servicer MUST outlive sched (declared
  // first). Same dispatcher the Lattigo runtime drives via its C ABI — SEAL, being
  // C++, calls the class directly.
  std::unique_ptr<vfhe::PipeServicer> servicer;
  std::unique_ptr<vfhe::ProofScheduler> sched;
  std::string dumpDir;           // HECATE_CTOS_DUMP (persist buffers + manifest); "" = temp only
  std::string proveToolPath;     // $HECATE/build/bin/vfhe_prove_tool

  SEAL_HEVM() {
    bool lattice = false;
    if (const char *s = std::getenv("HECATE_VFHE_SINK");
        s && std::string_view(s) == "lattice") {
      // This runtime produces SEAL traces, so bind the SEAL prover path.
      lattice_sink =
          std::make_unique<vfhe::LatticeZKSink>(vfhe::BackendKind::SEAL);
      sink = lattice_sink.get();
      lattice = true;
    }
    if (lattice) {
      auto envIs1 = [](const char *k) {
        const char *v = std::getenv(k);
        return v && std::string_view(v) == "1";
      };
      const bool schedMode = envIs1("HECATE_SCHED");
      const bool streamMode = envIs1("HECATE_CTOS_STREAM");
      if (schedMode || streamMode) {
        const char *hecate = std::getenv("HECATE");
        proveToolPath =
            std::string(hecate ? hecate : ".") + "/build/bin/vfhe_prove_tool";
        if (const char *d = std::getenv("HECATE_CTOS_DUMP")) dumpDir = d;
        const int n = vfhe::prover_pool_gpu_count();
        if (schedMode) {
          // Resident-key scheduler. sidecar load + start happen in load(), once the
          // sidecar path is known; the PipeServicer spawns the servers now.
          vfhe::SchedulerConfig cfg;
          if (const char *k = std::getenv("HECATE_SCHED_KEYS"))
            if (int v = std::atoi(k); v > 0) cfg.keys_per_gpu = v;
          if (const char *e = std::getenv("HECATE_SCHED_EVICT_OPS"))
            if (long v = std::atol(e); v > 0) cfg.evict_min_ops = v;
          // In-process proof concurrency. The scheduler may hold this many PROVEs
          // per server; the server needs a matching HECATE_SERVER_THREADS or the
          // surplus just queues inside it, invisible to placement. Defaulting both
          // to 1 keeps the historical one-proof-per-server behaviour.
          if (const char *w = std::getenv("HECATE_SERVER_THREADS"))
            if (int v = std::atoi(w); v > 0) cfg.prove_slots_per_server = v;
          const std::string logDir = dumpDir.empty() ? "" : (dumpDir + "/sched_logs");
          servicer =
              std::make_unique<vfhe::PipeServicer>(proveToolPath, "seal", n, logDir);
          sched = std::make_unique<vfhe::ProofScheduler>(*servicer, cfg);
        } else {
          vfhe::ProverPoolOpts opts;
          opts.nGPU = n;
          opts.queueDepth = n;  // backpressure: bound queued temp traces to ~1/GPU
          opts.maxRetry = std::getenv("HECATE_PROVE_RETRY")
                              ? std::atoi(std::getenv("HECATE_PROVE_RETRY"))
                              : 2;
          opts.stagger = std::getenv("HECATE_PROVE_STAGGER")
                             ? std::atoi(std::getenv("HECATE_PROVE_STAGGER"))
                             : 0;
          opts.logToFile = false;  // stream child verdicts live to stderr
          pool = std::make_unique<vfhe::ProverPool>(proveToolPath, std::move(opts));
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Region proofs
  // -------------------------------------------------------------------------
  // A region board proves a whole pointwise subcircuit at once, so its members are
  // NOT proved per-op: each member's trace is buffered here and ONE region proof
  // (per limb) fires when the last member of the instance arrives. Mirrors the
  // Lattigo runtime's accumulateRegion / dispatchRegionProof -- same topology-key
  // spelling, so both backends build the board the compiler hashed into the crs_id.
  struct RegionMemberTrace {
    std::string kind;               // "<kind>[:<src>]" -- the token pbgen parses
    std::vector<std::uint8_t> buf;  // inline path: the member's own trace
    std::string file;               // streaming path: same bytes on disk
    std::size_t bytes = 0;
  };
  struct RegionAccum {
    std::string crsID;
    int count = 0;              // REAL members of this instance -- what we wait for
    std::uint32_t modCount = 0;
    // Shape grouping: the concatenated board this instance sits on, its length, and
    // where the segment starts. board empty = ungrouped (the board IS this region).
    std::string board;
    int boardLen = 0;
    int segOffset = 0;
    // Keyed by position WITHIN the segment, not by absolute board position.
    std::map<int, RegionMemberTrace> got;
  };
  std::map<std::int64_t, RegionAccum> regionAccums;
  std::vector<std::string> regionFiles;  // member traces to unlink after the run

  // Is this op proved as part of a region board rather than on its own? The op
  // KIND decides, not the assignment alone: a mulcc inside a region still has its
  // fused key-switch proved separately per factor, and those relin marks inherit
  // the mulcc's region fields.
  static bool is_region_member(const vfhe::TraceEntry &e) {
    return e.region_id >= 0 && !e.region_crs_id.empty() &&
           vfhe::op_is_region_member_kind(e.op_kind);
  }

  // Buffer one member; fire the instance's proofs once every member has arrived.
  // `bytes` is the member's OWN region of trace_buf (for a fused mulcc that is the
  // layout_mul prefix, not the whole [mul|relin] buffer the relin marks read).
  void accumulateRegion(const vfhe::TraceEntry &e, std::uint32_t mod_count,
                        std::size_t bytes) {
    // PROBE: no proof, and no buffering toward one. A region proof fires from
    // dispatchRegion once the last member arrives, which is a second dispatch path
    // out of this file -- guarding only the per-op one would let the probe prove
    // every REGION, which is exactly what the trace-heavy programs are made of.
    // Buffering is skipped too: the accumulator holds a full copy of every member's
    // trace, and the probe has no use for any of it.
    if (probe_) return;
    RegionAccum &acc = regionAccums[e.region_id];
    if (acc.count == 0) {
      acc.crsID = e.region_crs_id;
      acc.count = e.region_member_count;
      acc.modCount = mod_count;
      acc.board = e.region_group_spec;
      acc.boardLen = e.region_board_members;
      acc.segOffset = e.region_seg_offset;
      if (acc.boardLen < acc.count)
        acc.boardLen = acc.count;  // pre-grouping sidecar: the board IS the region
    }
    // region_member_index is the ABSOLUTE board position, so a grouped instance at
    // offset 2 reports 2 and 3. Store by position within the SEGMENT: indexing by
    // the absolute value would leave got[0..count) empty, so the completeness test
    // below would never fire and every proof of that region would be dropped.
    const int local = e.region_member_index - acc.segOffset;
    if (local < 0 || local >= acc.count) {
      std::cerr << "[SEAL_HEVM] region " << e.region_id << ": member index "
                << e.region_member_index << " outside segment [" << acc.segOffset
                << "," << acc.segOffset + acc.count << "); skipped\n";
      return;
    }
    RegionMemberTrace m;
    m.kind = e.op_kind;
    if (!e.region_member_src.empty()) m.kind += ":" + e.region_member_src;
    m.bytes = bytes;
    m.buf.assign(trace_buf.data(), trace_buf.data() + bytes);
    if (pool || sched) {
      m.file = (dumpDir.empty() ? std::string("/tmp/") : dumpDir + "/") +
               "ctos_seal_rgn_" + std::to_string(e.region_id) + "_m" +
               std::to_string(e.region_member_index) + ".bin";
      std::ofstream of(m.file, std::ios::binary | std::ios::trunc);
      of.write(reinterpret_cast<const char *>(m.buf.data()),
               static_cast<std::streamsize>(bytes));
      regionFiles.push_back(m.file);
    }
    acc.got[local] = std::move(m);
    if (static_cast<int>(acc.got.size()) == acc.count)
      dispatchRegion(e.region_id, acc);
  }

  void dispatchRegion(std::int64_t region_id, RegionAccum &acc) {
    std::vector<const RegionMemberTrace *> ordered(acc.count, nullptr);
    std::string kinds;
    for (int i = 0; i < acc.count; ++i) {
      auto it = acc.got.find(i);
      if (it == acc.got.end()) {
        std::cerr << "[SEAL_HEVM] region " << region_id << " missing member " << i
                  << " of " << acc.count << "; skipped\n";
        regionAccums.erase(region_id);
        return;
      }
      ordered[i] = &it->second;
      kinds += (i ? "-" : "") + it->second.kind;
    }
    const std::string hash =
        acc.crsID.rfind("region_", 0) == 0 ? acc.crsID.substr(7) : acc.crsID;
    // The _K_ token names the WHOLE board, not this instance's segment: the crs_id
    // hashes the board and the prover rebuilds the R1CS by parsing this token. With
    // shapes grouped, the compiler ships the board string on every member because
    // the traces gathered here cover one segment only. Ungrouped -- and any
    // pre-grouping sidecar -- has no board string, and there the members ARE the
    // board, so the joined kinds are already right.
    const std::string board = acc.board.empty() ? kinds : acc.board;
    // One proof per prover-bound limb, exactly the runtime's own dispatch rule:
    // a limb whose prime has no catalog slot has no field to prove in.
    for (std::uint32_t li = 0; li < acc.modCount; ++li) {
      const std::string slot = slot_id_for_limb(li);
      if (slot.empty()) continue;
      const std::string topo = "REGION_" + hash + "_K_" + board + "_LIMB_" +
                               std::to_string(li) + "_" + slot;
      // Where these buffers sit on the board, as a NAMED trailing token so the
      // <file> <bytes> pairs keep their positional layout (mirrors vm.go).
      const std::string seg =
          acc.segOffset != 0 ? " --seg " + std::to_string(acc.segOffset)
                             : std::string();
      if (sched || pool) {
        std::string tail = std::to_string(acc.count);
        for (const auto *m : ordered)
          tail += " " + m->file + " " + std::to_string(m->bytes);
        tail += seg;
        if (sched) {
          sched->on_region(topo, static_cast<std::uint32_t>(region_id), li,
                           acc.modCount, tail);
          continue;
        }
        vfhe::ProveJob job;
        job.name = "region_" + std::to_string(region_id) + "_l" + std::to_string(li);
        job.args = {"seal", "--prove-region", std::to_string(acc.modCount),
                    std::to_string(li), topo, std::to_string(acc.count)};
        for (const auto *m : ordered) {
          job.args.push_back(m->file);
          job.args.push_back(std::to_string(m->bytes));
        }
        if (acc.segOffset != 0) {
          job.args.push_back("--seg");
          job.args.push_back(std::to_string(acc.segOffset));
        }
        job.remove_after = false;  // shared across the per-limb jobs
        pool->submit(std::move(job));
        continue;
      }
      // Inline: hand the sink this segment's buffers; it synthesizes the zero-fill
      // for the rest of the board.
      std::vector<std::vector<std::uint8_t>> bufs;
      bufs.reserve(acc.count);
      for (const auto *m : ordered) bufs.push_back(m->buf);
      vfhe::LatticeZKSink::set_op_index(static_cast<std::uint32_t>(region_id));
      if (auto *lz = dynamic_cast<vfhe::LatticeZKSink *>(sink))
        lz->prove_region(topo, bufs, li, acc.modCount,
                         static_cast<std::uint32_t>(acc.segOffset));
    }
    regionAccums.erase(region_id);
  }

  // The catalog slot id of chain limb `li`, or "" when that prime is not
  // prover-bound. The compiler's marks already carry a slot, but a region topology
  // key is built here rather than read off a mark, so the mapping is needed.
  std::string slot_id_for_limb(std::uint32_t li) const {
    if (!context_) return {};
    auto cd = context_->first_context_data();
    if (!cd) return {};
    const auto &cm = cd->parms().coeff_modulus();
    if (li >= cm.size()) return {};
    const std::uint64_t v = cm[li].value();
    for (std::size_t i = 0; i < vfhe::kPrimeCatalogSize; ++i)
      if (vfhe::kPrimeCatalog[i].value == v)
        return std::string(vfhe::kPrimeCatalog[i].id);
    return {};
  }

  // Dispatch one op's captured trace: either dump+stream to the GPU pool
  // (HECATE_CTOS_STREAM=1) or prove inline via the in-process sink (default). All
  // `entries` share the one `trace_buf` (they are the per-limb proofs of this op),
  // so streaming groups them into ONE job — exactly like the Lattigo multi-limb job.
  void emitOrStream(const std::vector<const vfhe::TraceEntry *> &entries,
                    std::uint32_t actual_mod_count, std::size_t bytes,
                    std::uint64_t aux, const char *kind) {
    // Region members are not proved per-op: buffer this member's trace and let the
    // region proof fire once its instance is complete. The relin marks of a fused
    // mulcc are NOT members (op_is_region_member_kind excludes relin) and reach
    // here in their own call with the full [mul|relin] buffer.
    if (!entries.empty() && is_region_member(*entries[0])) {
      accumulateRegion(*entries[0], actual_mod_count, bytes);
      return;
    }
    // PROBE: the client-side setup walks the program to learn which boards it reaches
    // and which key slices they read, and produces no proof. Suppressing HERE rather
    // than earlier is deliberate -- everything upstream (the trace capture and the
    // expectKeySwitch calls inside it) must run, because those are exactly the steps
    // that decide which nets the real run will present.
    if (probe_) return;
    if (!pool && !sched) {
      // The port observations a proof records are keyed by op_index, which is not
      // in on_trace_complete's argument list; announce it here.
      vfhe::LatticeZKSink::set_op_index(static_cast<std::uint32_t>(op_index));
      for (const auto *e : entries)
        sink->on_trace_complete(e->topology_key, e->limb_index, actual_mod_count,
                                trace_buf.data(), bytes, aux);
      return;
    }
    // Name unique per op; persisted under the dump dir (batch tooling parity) or a
    // temp file removed after proving.
    const std::string base =
        std::string("ctos_seal_") + kind + "_" + std::to_string(op_index) + ".bin";
    std::string path = dumpDir.empty() ? (std::string("/tmp/") + base)
                                       : (dumpDir + "/" + base);
    {
      std::ofstream of(path, std::ios::binary | std::ios::trunc);
      of.write(reinterpret_cast<const char *>(trace_buf.data()),
               static_cast<std::streamsize>(bytes));
    }
    // argv-after-tool: seal <file> <bytes> <mod_count> <aux> <limb> <topo> ...
    std::vector<std::string> args = {"seal", path, std::to_string(bytes),
                                     std::to_string(actual_mod_count),
                                     std::to_string(aux)};
    for (const auto *e : entries) {
      args.push_back(std::to_string(e->limb_index));
      args.push_back(e->topology_key);
    }
    if (!dumpDir.empty()) {
      // Append the batch manifest line (basename + tail) so vfhe_crs_gen /
      // vfhe_prove_all can also drive this SEAL dump.
      std::ofstream mf(dumpDir + "/ctos_proofs.manifest", std::ios::app);
      mf << base;
      for (std::size_t i = 2; i < args.size(); ++i) mf << " " << args[i];
      mf << "\n";
    }
    if (sched) {
      // Resident-key scheduler: one on_trace per (limb, topo), all sharing this op's
      // buffer file. crs_id is derived the same way the compiler emits it, so keys
      // stay resident + reused across ops. (Files persist for deferred proving — the
      // pool's remove-after doesn't apply; temp-only dumps accumulate under /tmp.)
      for (const auto *e : entries)
        sched->on_trace(e->topology_key, op_index, e->limb_index, actual_mod_count,
                        aux, path, bytes);
      return;
    }
    vfhe::ProveJob job;
    job.file = path;
    job.name = base;
    job.args = std::move(args);
    job.remove_after = dumpDir.empty();  // keep dumped buffers; remove temp-only
    pool->submit(std::move(job));
  }

  static void create_context(char *dir) {

    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    auto strdir = std::string(dir);
    // No dir_ here: create_context is static and owns no VM. The instance loaders
    // (loadSEAL / loadClient / loadServer) are what record the directory.
    parms.set_poly_modulus_degree(1LL << N);
    parms.set_coeff_modulus(pick_provable_chain(static_cast<std::size_t>(L)));
    {
      std::ofstream f(strdir + "/parm.seal", std::ios::out | std::ios::binary);
      parms.save(f);
      f.close();
    }
    auto context = seal::SEALContext(parms, true, seal::sec_level_type::none);
    seal::KeyGenerator keygen(context);
    seal::PublicKey pubkey;
    {
      std::ofstream f(strdir + "/pub.seal", std::ios::out | std::ios::binary);
      keygen.create_public_key(pubkey);
      pubkey.save(f);
      f.close();
    }
    seal::SecretKey seckey = keygen.secret_key();
    {

      std::ofstream f(strdir + "/sec.seal", std::ios::out | std::ios::binary);
      seckey.save(f);
      f.close();
    }
    seal::RelinKeys relkey;
    {
      std::ofstream f(strdir + "/relin.seal", std::ios::out | std::ios::binary);
      keygen.create_relin_keys(relkey);
      relkey.save(f);
      f.close();
    }
    seal::GaloisKeys galkey;
    keygen.create_galois_keys(galkey);
    {
      std::ofstream f(strdir + "/gal.seal", std::ios::out | std::ios::binary);
      galkey.save(f);
      f.close();
    }
  }

  void loadSEAL(char *dir) {
    auto strdir = std::string(dir);
    dir_ = strdir;
    parms = seal::EncryptionParameters(seal::scheme_type::ckks);
    {
      std::ifstream f(strdir + "/parm.seal", std::ios::in | std::ios::binary);
      parms.load(f);
      f.close();
    }
    auto context = seal::SEALContext(parms, true, seal::sec_level_type::none);
    seal::PublicKey public_key;
    {
      std::ifstream f(strdir + "/pub.seal", std::ios::in | std::ios::binary);
      public_key.load(context, f);
      f.close();
    }
    seal::SecretKey secret_key;
    {
      std::ifstream f(strdir + "/sec.seal", std::ios::in | std::ios::binary);
      secret_key.load(context, f);
      f.close();
    }
    relin_key = std::make_unique<seal::RelinKeys>();
    {
      std::ifstream f(strdir + "/relin.seal", std::ios::in | std::ios::binary);
      relin_key->load(context, f);
      f.close();
    }
    gal_key = std::make_unique<seal::GaloisKeys>();
    {
      std::ifstream f(strdir + "/gal.seal", std::ios::in | std::ios::binary);
      gal_key->load(context, f);
      f.close();
    }

    encryptor = std::make_unique<seal::Encryptor>(context, public_key);
    decryptor = std::make_unique<seal::Decryptor>(context, secret_key);
    encoder = std::make_unique<seal::CKKSEncoder>(context);
    evaluator = std::make_unique<seal::Evaluator>(context);

    context_ = std::make_unique<seal::SEALContext>(context);
    secret_key_ = secret_key;
    has_secret_key_ = true;
  }

  // The traced key-switch path proves exactly one keyswitch per rotation, so
  // every rotation must have a *direct* Galois key (no NAF decomposition into
  // power-of-2 sub-rotations, which would emit multiple untraced keyswitches).
  // SEAL's default create_galois_keys() only covers power-of-2 steps, so scan
  // the loaded program for its actual rotation steps and regenerate keys for
  // exactly those if any is missing. Cheap (few steps), done once at load.
  // The rotation steps THIS program performs, which is what decides which Galois keys
  // have to exist. Shared by the client setup that generates them and the check that
  // the published set covers them, so the two cannot disagree about the set.
  std::set<int> program_rotation_steps() const {
    std::set<int> steps;
    for (const HEVMOperation &op : ops) {
      if (op.opcode == 1) {  // RotateC
        const int step = static_cast<int>(static_cast<std::int16_t>(op.rhs));
        if (step != 0) steps.insert(step);
      }
    }
    return steps;
  }

  // Which of the program's steps the LOADED key set cannot serve.
  std::vector<int> missing_galois_steps() const {
    std::vector<int> missing;
    if (!context_) return missing;
    auto galois_tool = context_->key_context_data()->galois_tool();
    for (int s : program_rotation_steps())
      if (!gal_key || !gal_key->has_key(galois_tool->get_elt_from_step(s)))
        missing.push_back(s);
    return missing;
  }

  // Check -- no longer generate -- that the published Galois keys cover the program.
  //
  // This used to REGENERATE the keys from secret_key_ at load time, which forced every
  // proving run to hold the secret key. A prover holding sk can mint a whole
  // self-consistent alternative world (its own keys, and the --expect records derived
  // from them), so the proofs were sound about whatever it chose. The keys are now
  // generated and published by the client setup (client_setup), and a proving run
  // switches under exactly those.
  //
  // A program whose rotations the published set does not cover is a SETUP mistake, and
  // it must fail here with the steps named rather than later inside SEAL as an opaque
  // key-switch error.
  void ensure_galois_keys_for_ops() {
    if (!context_) return;
    const std::vector<int> missing = missing_galois_steps();
    if (missing.empty()) return;
    std::ostringstream ss;
    for (std::size_t i = 0; i < missing.size(); ++i)
      ss << (i ? "," : "") << missing[i];
    // The client setup is the one caller allowed to find them missing: it is about to
    // generate them. Everyone else is trying to prove against a context that was never
    // set up for this program.
    if (probe_ || !has_secret_key_) {
      std::cerr << "[SEAL_HEVM] FATAL: published Galois keys do not cover rotation "
                   "step(s) " << ss.str()
                << "; re-run the client setup against THIS program\n";
      std::abort();
    }
    std::cerr << "[SEAL_HEVM] WARNING: deriving Galois keys for step(s) " << ss.str()
              << " from the secret key -- this context was not set up by the client "
                 "for this program, so nothing published pins them\n";
    const std::set<int> steps = program_rotation_steps();
    std::vector<int> stepv(steps.begin(), steps.end());
    seal::KeyGenerator keygen(*context_, secret_key_);
    auto gk = std::make_unique<seal::GaloisKeys>();
    keygen.create_galois_keys(stepv, *gk);
    gal_key = std::move(gk);
  }

  // Generate the program's Galois keys and PUBLISH them into the context directory,
  // replacing SEAL's default power-of-2 set. Client-side: it needs the secret key.
  //
  // The traced key-switch path proves exactly one keyswitch per rotation, so every
  // rotation needs a DIRECT key -- the default set forces a non-power-of-2 step (65 =
  // 64+1) to decompose into several sub-rotations the single-trace path cannot capture.
  bool publish_galois_keys(const std::string &dir) {
    if (!has_secret_key_ || !context_) {
      std::cerr << "[SEAL_HEVM] publish_galois_keys: needs the secret key\n";
      return false;
    }
    const std::set<int> steps = program_rotation_steps();
    if (steps.empty()) return true;  // nothing to rotate: the default set will do
    std::vector<int> stepv(steps.begin(), steps.end());
    seal::KeyGenerator keygen(*context_, secret_key_);
    auto gk = std::make_unique<seal::GaloisKeys>();
    keygen.create_galois_keys(stepv, *gk);
    std::ofstream f(dir + "/gal.seal", std::ios::out | std::ios::binary);
    if (!f) {
      std::cerr << "[SEAL_HEVM] publish_galois_keys: cannot write " << dir
                << "/gal.seal\n";
      return false;
    }
    gk->save(f);
    f.close();
    gal_key = std::move(gk);
    std::cerr << "[setup] published gal.seal (" << stepv.size()
              << " program rotation step(s))\n";
    return true;
  }

  void loadClient(char *dir) {
    auto strdir = std::string(dir);
    dir_ = strdir;
    parms = seal::EncryptionParameters(seal::scheme_type::ckks);
    {
      std::ifstream f(strdir + "/parm.seal", std::ios::in | std::ios::binary);
      parms.load(f);
      f.close();
    }
    auto context = seal::SEALContext(parms, true, seal::sec_level_type::none);
    seal::PublicKey public_key;
    {
      std::ifstream f(strdir + "/pub.seal", std::ios::in | std::ios::binary);
      public_key.load(context, f);
      f.close();
    }
    seal::SecretKey secret_key;
    {
      std::ifstream f(strdir + "/sec.seal", std::ios::in | std::ios::binary);
      secret_key.load(context, f);
      f.close();
    }
    encryptor = std::make_unique<seal::Encryptor>(context, public_key);
    decryptor = std::make_unique<seal::Decryptor>(context, secret_key);
    encoder = std::make_unique<seal::CKKSEncoder>(context);
  }
  // The SERVER's view: the published keys, and NO secret key. This is the posture a
  // proving run must be in -- it evaluates and proves under keys the client generated
  // and pinned, and holds nothing it could derive an alternative from.
  void loadServer(char *dir) {
    auto strdir = std::string(dir);
    dir_ = strdir;
    parms = seal::EncryptionParameters(seal::scheme_type::ckks);
    {
      // NOTE: this path was missing its separator ("<dir>parm.seal"), so loadServer
      // only ever worked for a dir with a trailing slash. Nothing exercised it while
      // every run went through loadSEAL; the client/server split makes it load-bearing.
      std::ifstream f(strdir + "/parm.seal", std::ios::in | std::ios::binary);
      parms.load(f);
      f.close();
    }
    auto context = seal::SEALContext(parms, true, seal::sec_level_type::none);
    relin_key = std::make_unique<seal::RelinKeys>();
    {
      std::ifstream f(strdir + "/relin.seal", std::ios::in | std::ios::binary);
      relin_key->load(context, f);
      f.close();
    }
    gal_key = std::make_unique<seal::GaloisKeys>();
    {
      std::ifstream f(strdir + "/gal.seal", std::ios::in | std::ios::binary);
      gal_key->load(context, f);
      f.close();
    }
    // The PUBLIC key. A server legitimately holds it, and the setup probe needs it to
    // encrypt the dummy inputs it walks the schedule with -- values it never pins.
    {
      std::ifstream f(strdir + "/pub.seal", std::ios::in | std::ios::binary);
      if (f) {
        seal::PublicKey public_key;
        public_key.load(context, f);
        encryptor = std::make_unique<seal::Encryptor>(context, public_key);
      }
    }

    encoder = std::make_unique<seal::CKKSEncoder>(context);
    evaluator = std::make_unique<seal::Evaluator>(context);
    // Retained so the traced key-switch path and the Galois coverage check can reach
    // the context. has_secret_key_ stays FALSE: that is the whole point.
    context_ = std::make_unique<seal::SEALContext>(context);
  }

  void loadConstants(char *name) {
    std::string sname(name);
    constData.load(sname);
  }

  // ------------------------------------------------------------------------
  // The CLIENT side of the split
  // ------------------------------------------------------------------------
  //
  // Counterpart of the Lattigo runtime's client_setup.go; see that file for the full
  // argument. In brief: every unconstrained public wire has to be pinned from outside,
  // and BOTH halves of that pinning used to be produced by the proving process -- it
  // derived the Galois keys from its own secret key and wrote the --expect records
  // from those same objects, so the verifier compared the server against the server.
  //
  // Relocating key material alone does not fix it: `evk` is a PUBLIC INPUT of the
  // key-switch board by design (one CRS serves every deployment), so a prover that
  // ignores the published keys and writes its own residues into the statement still
  // produces a proof that verifies. What binds it is the `g:evk[...]` net being
  // compared against a digest of the CLIENT's key -- so the record must be authored
  // here.
  //
  //   1. generate  the program's Galois keys (which rotations exist is a property of
  //                the circuit, not of the parameters)
  //   2. publish   overwrite gal.seal; the server switches under exactly it
  //   3. pin       walk the program in PROBE mode and write the evk digests and the
  //                plaintext constants; record the boundary SHAPE for step 3b
  //   4. withhold  the prover holds no secret key, derives nothing, writes nothing
  //
  // WHY A PROBE IS SOUND. The evk records name nets whose spelling depends on the
  // dispatch walk -- which boards, which limb, which topology key, which blueprint cap.
  // None of that is a function of the DATA: the HEVM bytecode is a static schedule and
  // levels and scales are fixed by the compiler. So a probe on dummy inputs reaches the
  // same boards reading the same key slices. It pins WHICH KEY each board reads, not
  // what the data is -- and a divergence is not silent, it is [UNKNOWN] + [UNPINNED].
  static bool client_setup(char *dir, char *constant, char *vmfile,
                           const char *expect_out) {
    const std::string sdir(dir);
    // ---- steps 1-2: generate and publish --------------------------------
    {
      SEAL_HEVM setup;
      setup.loadSEAL(dir);  // needs the secret key
      setup.loadConstants(constant);
      // The program has to be parsed before the keys: its rotation steps are what
      // decide which Galois keys exist. loadHEVM's own coverage check would fire on
      // the default power-of-2 set, so read the ops directly rather than going
      // through it.
      {
        std::ifstream iff(std::string(vmfile), std::ios::binary);
        setup.loadHeader(iff);
        setup.ops.resize(setup.config.num_operations);
        iff.read(reinterpret_cast<char *>(setup.ops.data()),
                 static_cast<std::streamsize>(setup.ops.size() *
                                              sizeof(HEVMOperation)));
      }
      if (!setup.publish_galois_keys(sdir)) return false;
    }
    if (!expect_out || !*expect_out) {
      std::cerr << "[setup] no expectation path given; keys are published but "
                   "NOTHING is pinned\n";
      return true;
    }
    // ---- step 3: pin ----------------------------------------------------
    // Reload AS THE SERVER WILL. Two things ride on that: the probe pins the keys it
    // READ BACK from disk rather than the ones the process above held (a serialization
    // bug would otherwise survive setup and surface as a [MISMATCH] against every
    // proof), and it holds no secret key, so if anything on the walk still needs one
    // the setup fails here rather than the server failing later.
    SEAL_HEVM probe;
    probe.probe_ = true;
    probe.loadServer(dir);
    probe.loadConstants(constant);
    probe.loadHEVM(vmfile);
    probe.preprocess();
    // Dummy inputs. Their VALUES are never pinned (expectOpEndpoints records only the
    // shape in probe mode); they exist so the schedule has something to walk.
    {
      const std::vector<double> zeros(probe.encoder->slot_count(), 0.0);
      for (std::size_t i = 0; i < probe.header.config_header.arg_length; ++i) {
        seal::Plaintext ptxt;
        probe.encode_internal(ptxt, zeros, probe.arg_level[i], probe.arg_scale[i]);
        probe.encryptor->encrypt(ptxt, probe.ciphers[i]);
      }
    }
    probe.run();
    if (!probe.write_boundary_shape(boundary_path(expect_out))) {
      std::cerr << "[setup] could not write the boundary shape\n";
      return false;
    }
    std::cerr << "[setup] recorded " << probe.boundary.size()
              << " boundary net shape(s) -> " << boundary_path(expect_out) << "\n";
    return true;
  }

  // The other half of step 3: the program's own boundary -- the ciphertexts the client
  // encrypted and the ones it got back. Adds them to the records client_setup wrote and
  // rewrites the file, so one --expect path carries the whole pinning and
  // vfhe_verify_tool's single-file contract is unchanged.
  //
  // This CANNOT be part of the setup probe: an input is whatever the client chose to
  // send, and an output is not known until the server answers. It is still client-side
  // work -- it reads this VM's own ciphertext registers, never a trace or a statement.
  bool client_pin_io(const char *expect_path) {
    if (!expect_path || !*expect_path) return false;
    if (!read_boundary_shape(boundary_path(expect_path))) {
      std::cerr << "[expect] no boundary shape beside " << expect_path
                << " -- run the client setup first\n";
      return false;
    }
    // Start from what the setup probe pinned, so the merged file is one complete
    // manifest. A missing file is not fatal -- pinning only the boundary is a coherent,
    // weaker posture -- but it is worth saying, because the evk records are the ones
    // that stop key substitution.
    expect = vfhe::ExpectSet{};
    expect.path = expect_path;
    if (!expect.seed_from(expect_path)) {
      std::cerr << "[expect] no setup records at " << expect_path
                << "; pinning the boundary only -- the evaluation keys will verify "
                   "as UNPINNED\n";
    }
    std::size_t pinned = 0;
    std::vector<std::string> meta;
    for (const auto &n : boundary) {
      const seal::Ciphertext *ct = client_ciphertext(n);
      if (!ct) {
        std::cerr << "[expect] no client ciphertext for net " << n.stem << " ("
                  << n.kind << n.idx << ") -- it will verify as UNPINNED\n";
        continue;
      }
      // THE METADATA CHECK. The residues about to be pinned are only half of what
      // decoding uses; the scale and level are the other half and no proof covers
      // them. Compared against the probe's values, which are the honest ones by
      // construction (see BoundaryNet). Relative tolerance because the two are
      // produced by identical arithmetic and only the text round trip separates them;
      // it is far below the smallest substitution worth making.
      const int lvl = static_cast<int>(ct->coeff_modulus_size()) - 1;
      // Absolute tolerance in LOG2 space -- the same 1e-9 the Lattigo side uses, and
      // the same meaning: it absorbs the text round trip and nothing else.
      if (std::abs(std::log2(ct->scale()) - n.scale_log2) > 1e-9) {
        meta.push_back(n.stem + ": scale 2^" +
                       std::to_string(std::log2(ct->scale())) +
                       ", the program produces 2^" + std::to_string(n.scale_log2));
      }
      if (lvl != n.level) {
        meta.push_back(n.stem + ": level " + std::to_string(lvl) +
                       ", the program produces " + std::to_string(n.level));
      }
      expect_ct(n.stem, *ct, n.mod_count);
      ++pinned;
    }
    // Refuse to write a manifest for a ciphertext whose metadata is wrong. Pinning it
    // anyway produces a run that verifies perfectly and decodes to the wrong answer:
    // the residues agree with themselves and nothing downstream looks at the scale.
    if (!meta.empty()) {
      std::cerr << "[expect] returned ciphertext metadata does not match the program:\n";
      for (const auto &m : meta) std::cerr << "    " << m << "\n";
      std::cerr << "  The proofs are about RESIDUES; scale and level are not residues, "
                   "so a chain that\n  verifies perfectly still decodes to the wrong "
                   "answer under a substituted scale.\n  Refusing to pin.\n";
      return false;
    }
    std::cerr << "[expect] client boundary: " << pinned << "/" << boundary.size()
              << " net(s) pinned from the client's own ciphertexts\n";
    return expect.flush("SEAL client setup + boundary");
  }

  // RE-READ THE PUBLISHED KEYS BEFORE THE PROGRAM RUNS.
  //
  // loadSEAL/loadServer read relin.seal and gal.seal at CONSTRUCTION, which is too
  // early. client_setup publishes this program's Galois keys during LOAD -- the
  // runner builds the VM first, then calls clientSetup, which overwrites gal.seal
  // from its OWN SEAL_HEVM instance and pins what it published. A VM constructed
  // first therefore evaluates under the PREVIOUS publication while the client pins
  // the current one.
  //
  // The symptom is exactly what the Lattigo backend showed before the same fix: every
  // coefficient of every rotate evk port differs, deterministically, and it surfaces as
  //   [MISMATCH] g:evk[rotate__...] server's value differs from yours
  // which is indistinguishable from a SUBSTITUTED KEY. The check is right; the key
  // really was a different one.
  //
  // ensure_galois_keys_for_ops does NOT catch this: it checks that the published set
  // COVERS the program's rotation steps, not that this VM holds that same set. A
  // stale-but-covering set passes it and then fails at the pin.
  //
  // Relin hides the bug on both backends, for the same reason: relin.seal is written
  // once by createContext and republished unchanged, so its records match while every
  // rotate record fails -- which reads as a rotate-specific arithmetic fault rather
  // than staleness.
  //
  // Which keys exist is a property of the PROGRAM (the Galois steps come from its
  // rotations), so the published set is an input to loading a program, not to
  // constructing a VM.
  void reloadPublishedKeys() {
    if (dir_.empty() || !context_) return;
    {
      std::ifstream f(dir_ + "/relin.seal", std::ios::in | std::ios::binary);
      if (f) {
        auto rk = std::make_unique<seal::RelinKeys>();
        rk->load(*context_, f);
        relin_key = std::move(rk);
      }
    }
    {
      std::ifstream f(dir_ + "/gal.seal", std::ios::in | std::ios::binary);
      if (f) {
        auto gk = std::make_unique<seal::GaloisKeys>();
        gk->load(*context_, f);
        gal_key = std::move(gk);
      }
    }
  }

  void loadHEVM(char *name) {
    std::string sname(name);
    reloadPublishedKeys();

    std::ifstream iff(sname, std::ios::binary);

    loadHeader(iff);

    ops.resize(config.num_operations);
    iff.read((char *)ops.data(), ops.size() * sizeof(HEVMOperation));

    ciphers.resize(config.num_ctxt_buffer);
    plains.resize(config.num_ptxt_buffer);

    vfhe::read_sidecar(sname + ".sidecar.json", sidecar);
    // HECATE_EXPECT_OUT: collect the endpoint expectations and write them at the end
    // of run(). ONLY ON THE SETUP PROBE.
    //
    // This used to read the variable unconditionally, so a PROVING run -- which is how
    // the flow is documented -- collected the records from its own walk, over keys it
    // had derived itself, and wrote the very file the verifier then compared it
    // against. The prover cannot author the evidence that judges the prover. The
    // records come from client_setup now, and a proving run collects nothing.
    if (probe_)
      if (const char *p = std::getenv("HECATE_EXPECT_OUT")) expect.path = p;
    build_edge_index();
    // Inter-proof binding: hand the verifier the compiler's declared op-to-op
    // dataflow so chain_report() can walk it once the run's proofs are in.
    if (auto *lz = dynamic_cast<vfhe::LatticeZKSink *>(sink))
      lz->load_chain_edges(sname + ".sidecar.json");
    // Not on the setup probe: start() stands up a persistent prover server per GPU,
    // each loading a CRS. The probe dispatches nothing, so they would sit idle holding
    // gigabytes -- and on a machine already running the real prover they would
    // oversubscribe it.
    if (sched && !probe_) {  // preload the schedule (crs_id -> use_ops), then begin reply readers
      sched->load_sidecar(sname + ".sidecar.json");
      sched->start();
    }

    ensure_galois_keys_for_ops();
  }

  void loadHeader(std::istream &iff) {

    iff.read((char *)&header, sizeof(HEVMHeader));
    iff.read((char *)&config, sizeof(ConfigBody));

    arg_scale.resize(header.config_header.arg_length);
    arg_level.resize(header.config_header.arg_length);
    res_scale.resize(header.config_header.res_length);
    res_level.resize(header.config_header.res_length);
    res_dst.resize(header.config_header.res_length);
    iff.read((char *)arg_scale.data(), arg_scale.size() * sizeof(uint64_t));
    iff.read((char *)arg_level.data(), arg_level.size() * sizeof(uint64_t));
    iff.read((char *)res_scale.data(), res_scale.size() * sizeof(uint64_t));
    iff.read((char *)res_level.data(), res_level.size() * sizeof(uint64_t));
    iff.read((char *)res_dst.data(), res_dst.size() * sizeof(uint64_t));

    ciphers.resize(header.config_header.arg_length +
                   header.config_header.res_length);
  }

  void resetResDst() {
    for (int i = 0; i < header.config_header.res_length; i++) {
      res_dst[i] = i + header.config_header.arg_length;
    }
  }

  void preprocess() {

    std::vector<double> datas(1LL << (N - 1), 0.0);
    std::vector<double> identity(1LL << (N - 1), 1.0);
    for (HEVMOperation &op : ops) {
      if (op.opcode == 0) {
        encode_internal(plains[op.dst],
                        op.lhs == ((unsigned short)-1) ? identity
                                                       : constData[op.lhs],
                        op.rhs >> 10, op.rhs & 0x3FF);
      }
    }
  }

  void encode_internal(seal::Plaintext &dst, std::vector<double> src,
                       int64_t level, int64_t scale) {
    std::vector<double> datas(1LL << (N - 1), 0.0);
    for (int i = 0; i < datas.size(); i++) {
      datas[i] = src[i % src.size()];
    }
    encoder->encode(datas, std::pow(2.0, scale), dst);
    for (int i = L - 1; i > level; i--) {
      evaluator->mod_switch_to_next_inplace(dst);
    }
    return;
  }
  void encode(int16_t dst, int16_t src, int8_t level, int8_t scale) { return; }
  // The key-switch special prime P (last modulus of the key context). The
  // key-switch mod-down divides by P; the sink needs it to bind the divide-and-
  // round advice in F_P, exactly as rescale binds in F_{q_last}.
  std::uint64_t special_prime() const {
    if (context_)
      if (auto kd = context_->key_context_data()) {
        const auto &cm = kd->parms().coeff_modulus();
        if (!cm.empty()) return cm.back().value();
      }
    return 0;
  }
  void rotate(int16_t dst, int16_t src, int16_t offset) {
    if (debug)
      std::cout << std::log2(ciphers[src].scale()) << std::endl;
    // A rotate-by-0 is the identity: no automorphism, no key-switch, so there
    // is nothing to trace or prove. (SEAL's rotate_internal early-returns here;
    // the traced path would otherwise look up the conjugation element 2N-1.)
    if (offset == 0) {
      ciphers[dst] = ciphers[src];
      return;
    }
    auto entries = sidecar.find_all(op_index);
    if (!entries.empty()) {
      const std::size_t needed = entries[0]->trace_buffer_bytes;
      const std::size_t mc =
          static_cast<std::size_t>(ciphers[src].coeff_modulus_size());
      const std::size_t Npoly = ciphers[src].poly_modulus_degree();
      const std::size_t limb_bytes = Npoly * sizeof(std::uint64_t);
      // Appended "rot" region right after the RUNTIME key-switch trace (the
      // prover reads it at layout_relin(runtime).total_bytes, which differs from
      // the compile-time sidecar `needed` when the op runs below max level): one
      // meta limb (slot 0 = galois_elt) + the PRE-rotate input c0,c1 (NTT form).
      const ::vfhe::TraceParams rtp{Npoly, mc, 1};
      const std::size_t rot_off =
          ::vfhe::layout_relin(rtp, std::size_t(2)).total_bytes;
      const std::size_t rot_extra = (1 + 2 * mc) * limb_bytes;
      const std::size_t buf_need = std::max(needed, rot_off + rot_extra);
      if (trace_buf.size() < buf_need) trace_buf.resize(buf_need);
      // Capture the input BEFORE the automorphism overwrites it.
      std::uint8_t *rot = trace_buf.data() + rot_off;
      std::uint64_t galois_elt =
          context_->key_context_data()->galois_tool()->get_elt_from_step(offset);
      std::memset(rot, 0, limb_bytes);
      std::memcpy(rot, &galois_elt, sizeof(galois_elt));  // meta[0] = galois_elt
      std::memcpy(rot + limb_bytes, ciphers[src].data(0), mc * limb_bytes);
      std::memcpy(rot + (1 + mc) * limb_bytes, ciphers[src].data(1),
                  mc * limb_bytes);
      evaluator->rotate_vector_traced(ciphers[src], offset, *gal_key, ciphers[dst],
                                      trace_buf.data(), needed);
      const std::uint32_t actual_mod_count =
          static_cast<std::uint32_t>(ciphers[dst].coeff_modulus_size());
      const std::uint64_t P = special_prime();  // key-switch divides by P
      // The Galois key row this rotation switched under. Every Galois element is
      // a DIFFERENT key, and the offset is already part of the rotate crs_id, so
      // two offsets land on two nets rather than colliding on one.
      expectKeySwitch(entries, static_cast<const seal::KSwitchKeys &>(*gal_key),
                      seal::GaloisKeys::get_index(
                          static_cast<std::uint32_t>(galois_elt)),
                      actual_mod_count, "rotate");
      emitOrStream(entries, actual_mod_count, buf_need, P, "rotate");
    } else {
      evaluator->rotate_vector(ciphers[src], offset, *gal_key, ciphers[dst]);
    }
  }
  // -------------------------------------------------------------------------
  // Endpoint expectations: the CLIENT's half of the verifier's endpoint check
  // -------------------------------------------------------------------------
  // The Lattigo runtime's counterpart is evk_expect.go + endpoint_expect.go. This
  // is the same three authorities, and it is SHORTER for one reason worth stating:
  // being C++ in the verifier's own build, it calls the verifier's derivations
  // (crs_id_from_topology_key, maintenance_cap_for, ChainVerifier::evk_net)
  // instead of mirroring them. The Go side has to mirror, and pays for it with a
  // cross-checked test; here there is nothing to drift.
  //
  // PROVENANCE. Every value comes from a client-side object -- the ciphertext the
  // client encrypted, the one it gets back, this process's own encoding of the
  // program's declared weights, and relin_key / gal_key. Never from a trace buffer
  // or a proof statement. In this harness client and server are one process, the
  // same compromise the Lattigo runtime makes; in a real deployment this code runs
  // on the client.
  vfhe::ExpectSet expect;
  std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> producer_of;
  std::set<std::uint32_t> is_producer;

  void build_edge_index() {
    for (const auto &e : sidecar.chain_edges) {
      producer_of[{e.consumer_op_index, e.consumer_operand}] = e.producer_op_index;
      is_producer.insert(e.producer_op_index);
    }
  }

  // (lo, hi) per element -- an RNS residue is < 2^64, so the high half is zero.
  static std::vector<std::uint64_t> pairs_of(const std::uint64_t *v,
                                             std::size_t n) {
    std::vector<std::uint64_t> out(2 * n, 0);
    for (std::size_t i = 0; i < n; ++i) out[2 * i] = v[i];
    return out;
  }

  // One ciphertext's per-(component, limb) ports under `stem` -- "x<op>:<slot>" or
  // "v<op>". Exactly dumpCT's read, which is what the board's port slices.
  void expect_ct(const std::string &stem, const seal::Ciphertext &ct,
                 std::size_t mc) {
    const std::size_t Npoly = ct.poly_modulus_degree();
    for (std::size_t p = 0; p < ct.size(); ++p)
      for (std::size_t l = 0; l < mc; ++l)
        expect.add(stem + "." + std::to_string(p) + "@" + std::to_string(l),
                   pairs_of(ct.data(p) + l * Npoly, Npoly));
  }

  // The evaluation-key slices one key-switch factor reads, digested.
  //
  // The slicing is switch_key_traced_inplace's, verbatim (evaluator.cpp): for
  // digit J, component k, factor f the board sees key_vector[J].data().data(k) at
  // limb `f`, or at `key_modulus_size - 1` for the special-prime factor. Unlike
  // Lattigo there is no Montgomery conversion -- SEAL keeps key polys in plain NTT
  // form, so this is a straight copy of the same words the trace carries.
  //
  // Digits run to the BLUEPRINT cap, not to mod_count: a bucketed board is built
  // at Lq_bp and zero-fills digits [Lq..Lq_bp), and those ports exist in the
  // statement. They land on their own `evkpad` net (ChainVerifier::evk_net) and
  // must still BE zero, so they are pinned to the digest of the all-zero stream.
  void expect_evk(const seal::KSwitchKeys &keys, std::size_t key_index,
                  const std::string &crs_id, std::uint32_t net_limb,
                  std::uint32_t mod_count) {
    if (key_index >= keys.data().size()) return;
    const auto &key_vector = keys.data()[key_index];
    const std::size_t key_modulus_size =
        context_->key_context_data()->parms().coeff_modulus().size();
    const std::size_t Npoly = std::size_t{1} << N;
    const std::size_t Lq_bp =
        std::max<std::size_t>(vfhe::maintenance_cap_for(mod_count), mod_count);
    const std::vector<std::uint64_t> zero(Npoly, 0);
    const auto zero_digest = vfhe::digest_values(pairs_of(zero.data(), Npoly));
    for (std::size_t J = 0; J < Lq_bp; ++J) {
      // ctOut: the key-switch output degree. Read off the key rather than assumed.
      const std::size_t ctOut =
          J < key_vector.size() ? key_vector[J].data().size() : 2;
      for (std::size_t k = 0; k < ctOut; ++k) {
        const std::string port = "evk[" + crs_id + "]." + std::to_string(J) + "." +
                                 std::to_string(k);
        const std::string net =
            vfhe::ChainVerifier::evk_net(port, net_limb, mod_count);
        if (J >= mod_count) {
          expect.add(net, zero_digest);
          continue;
        }
        const std::size_t key_limb =
            net_limb == mod_count ? key_modulus_size - 1 : net_limb;
        const std::uint64_t *kp = key_vector[J].data().data(k) + key_limb * Npoly;
        expect.add(net, vfhe::digest_values(pairs_of(kp, Npoly)));
      }
    }
  }

  // Every key-switch factor of one op. `keys` is the relin or Galois key set and
  // `key_index` the row within it -- the same two the traced evaluator is handed,
  // so there is no second opinion about which key was used.
  void expectKeySwitch(const std::vector<const vfhe::TraceEntry *> &entries,
                       const seal::KSwitchKeys &keys, std::size_t key_index,
                       std::uint32_t mod_count, const char *kind) {
    if (!expect.want() || !context_) return;
    for (const auto *e : entries) {
      if (e->op_kind != kind) continue;
      const std::string crs_id =
          vfhe::crs_id_from_topology_key(e->topology_key, mod_count);
      if (crs_id.empty()) continue;
      // The net's limb is the FACTOR the board proves over, which is what
      // record_proof writes into the artifact: the mark's own limb for a Q
      // factor, and mod_count for the special prime (prove_relin is called with
      // factor_index = mod_count there).
      const std::string slot =
          vfhe::crs_field_slot_from_topology_key(e->topology_key);
      const bool p_factor = !slot.empty() && slot[0] == 'P';
      expect_evk(keys, key_index, crs_id,
                 p_factor ? mod_count : e->limb_index, mod_count);
    }
  }

  // The program's own boundary: an operand no proof produces, a result nothing
  // consumes, and a plaintext constant. WHICH nets those are is decided by the
  // same rule the verifier uses, from the same data -- the sidecar's chain_edges,
  // which is what ChainVerifier::producer_of_ is built from. Naming the set any
  // other way costs two failures for one slip: [UNKNOWN] for the record and
  // [UNPINNED] for the endpoint it was meant for.
  void expectOpEndpoints(std::uint32_t op,
                         const std::vector<const seal::Ciphertext *> &ins,
                         const seal::Plaintext *pt,
                         const seal::Ciphertext &out) {
    if (!expect.want()) return;
    auto entries = sidecar.find_all(op);
    if (entries.empty()) return;  // not traced: no proof, no ports, no nets
    const std::size_t mc = out.coeff_modulus_size();
    const std::size_t Npoly = out.poly_modulus_degree();
    // A CONSTANT net keeps the WHOLE port name, and a region board prefixes every
    // member's port with "m<j>." -- so the plaintext of a region member is
    // `k<op>:m<j>.pt@<l>`, not `k<op>:pt@<l>`. Getting this wrong is not silent,
    // but it does cost two failures for one slip: [UNKNOWN] for the record and
    // [UNPINNED] for the endpoint it was meant for.
    const std::string pre =
        entries[0]->region_crs_id.empty()
            ? std::string()
            : "m" + std::to_string(entries[0]->region_member_index) + ".";
    if (pt)
      for (std::size_t l = 0; l < mc; ++l)
        expect.add("k" + std::to_string(op) + ":" + pre + "pt@" +
                       std::to_string(l),
                   pairs_of(pt->data() + l * Npoly, Npoly));
    for (std::size_t slot = 0; slot < ins.size(); ++slot) {
      if (!ins[slot]) continue;
      // A declared producer means another proof's `out` lands on this net, so it
      // is an interior hand-off the composition check binds -- not an edge.
      if (producer_of.count({op, static_cast<std::uint32_t>(slot) + 1})) continue;
      const std::string stem =
          "x" + std::to_string(op) + ":" + std::to_string(slot);
      // PROBE: pin the SHAPE, not the value. A probe runs on dummy inputs, and pinning
      // a net to a dummy would either reject every honest run or, worse, pass because
      // the server echoed the dummy back. The real values come from the client's own
      // encryption afterwards (client_pin_io).
      if (probe_) {
        // An operand with no declared producer is a program ARGUMENT, and encrypt puts
        // argument k in register k. A register at or above arg_length is an
        // intermediate whose producer was never proved -- nobody can pin it, and naming
        // a ciphertext the client does not have would be worse than leaving it to
        // report as the UNPINNED endpoint it is.
        const std::uint32_t reg = op_operand_buf(op, slot);
        if (reg >= header.config_header.arg_length) {
          std::cerr << "[setup] net " << stem << " reads register " << reg
                    << ", not a program argument -- an unproved intermediate nobody "
                       "can pin; it will verify as UNPINNED\n";
          continue;
        }
        boundary.push_back({stem, 'i', reg, mc, std::log2(ins[slot]->scale()),
                            static_cast<int>(ins[slot]->coeff_modulus_size()) - 1});
      } else {
        expect_ct(stem, *ins[slot], mc);
      }
    }
    // A result some declared edge consumes is bound by that hand-off (or dangles
    // because the consumer was never proved, which nobody can pin). Only a result
    // NOTHING consumes leaves the program.
    if (!is_producer.count(op)) {
      const std::string stem = "v" + std::to_string(op);
      if (probe_) {
        std::uint32_t ri = 0;
        if (!result_index_of(op_dst_buf(op), ri)) {
          std::cerr << "[setup] net " << stem << " writes register "
                    << op_dst_buf(op)
                    << ", not a program result -- a dangling intermediate nobody can "
                       "pin; it will verify as UNPINNED\n";
          return;
        }
        boundary.push_back({stem, 'o', ri, mc, std::log2(out.scale()),
                            static_cast<int>(out.coeff_modulus_size()) - 1});
      } else {
        expect_ct(stem, out, mc);
      }
    }
  }

  // ------------------------------------------------------------------------
  // The boundary shape
  // ------------------------------------------------------------------------
  //
  // A program-boundary ciphertext net covers a specific limb count: the CONSUMING op's
  // result level, because every board sizes its regions by the result. That is a fact
  // about the SCHEDULE, and the client cannot read it off the ciphertext it encrypted
  // -- an input feeding a rescale is pinned over one fewer limb than it carries.
  //
  // So the probe records it (it executes) and the client fills in the values. Nothing
  // here is trust-sensitive: the shape only decides WHICH nets get records, and a wrong
  // one cannot make a bad run pass -- a record naming a net no proof presents is
  // [UNKNOWN] and a net with no record is [UNPINNED], and either fails the run.
  //
  // Same text format as the Lattigo runtime's (client_setup.go), so the two backends
  // are interchangeable behind one verifier.
  struct BoundaryNet {
    std::string stem;      // "x<op>:<slot>" or "v<op>"
    // WHICH of the client's own ciphertexts this is: an ARGUMENT it encrypted or a
    // RESULT it got back, by index -- deliberately not a ciphertext register.
    //
    // Registers are reused. On ToyMulcp the program's input and its result BOTH live
    // in register 0, so a shape naming a register and read after the run pins the
    // result under the input's net name, residues and all. The client has an argument
    // list and a result list; registers are a server-side detail.
    char kind = 'i';       // 'i' = program argument, 'o' = program result
    std::uint32_t idx = 0;
    std::size_t mod_count = 0; // limbs the net covers
    // The METADATA no board reads. Every proof is about RNS residues; CKKS decoding
    // computes Dec(ct)/scale, and the scale rides alongside the ciphertext. A server
    // can return honest residues with a substituted scale, pass every check, and move
    // every decoded value by that factor -- the client's own `v` expectation is built
    // from the ciphertext it was handed, so it agrees with itself.
    //
    // Recorded by the PROBE, not compared against the compiler's declared scale: the
    // declared value is nominal and the real one drifts, because rescale divides by
    // the actual prime rather than a clean power of two. Scale evolution is a function
    // of the schedule and the prime chain, not of the data, so the probe's value is
    // the honest one exactly.
    // Stored as LOG2, matching the Lattigo runtime's field exactly so the two backends
    // really do write one format (client_setup.go's boundaryNet).
    double scale_log2 = 0.0;
    int level = 0;
  };
  std::vector<BoundaryNet> boundary;

  // Ciphertexts this VM ENCRYPTED, by argument index, kept because the run overwrites
  // their registers. Client-side only.
  std::vector<seal::Ciphertext> client_args;

  // The program-result slot a register carries, per the header's res_dst table -- the
  // same mapping decrypt_result reads, so the client pins what it will decrypt.
  bool result_index_of(std::uint32_t reg, std::uint32_t &out) const {
    for (std::size_t i = 0; i < res_dst.size(); ++i)
      if (res_dst[i] == reg) { out = static_cast<std::uint32_t>(i); return true; }
    return false;
  }

  // The client's own ciphertext for a boundary net, or nullptr.
  const seal::Ciphertext *client_ciphertext(const BoundaryNet &n) const {
    if (n.kind == 'i') {
      if (n.idx < client_args.size() && client_args[n.idx].size() != 0)
        return &client_args[n.idx];
      return nullptr;
    }
    if (n.idx < res_dst.size()) {
      const std::uint64_t d = res_dst[n.idx];
      if (d < ciphers.size() && ciphers[d].size() != 0) return &ciphers[d];
    }
    return nullptr;
  }

  // The ciphertext REGISTER an op reads at a board slot, mirroring run()'s operand
  // switch. Kept beside it so a slot's value and its register cannot come from
  // different rules -- that would pin one ciphertext under another's net name.
  std::uint32_t op_operand_buf(std::uint32_t op, std::size_t slot) const {
    if (op >= ops.size()) return 0;
    const HEVMOperation &o = ops[op];
    switch (o.opcode) {
    case 1: case 2: case 3: case 4: return static_cast<std::uint32_t>(o.lhs);
    case 7: case 9: return static_cast<std::uint32_t>(o.lhs);
    case 6: case 8:
      return static_cast<std::uint32_t>(slot == 0 ? o.lhs : o.rhs);
    }
    return 0;
  }
  std::uint32_t op_dst_buf(std::uint32_t op) const {
    return op < ops.size() ? static_cast<std::uint32_t>(ops[op].dst) : 0;
  }

  static std::string boundary_path(const std::string &expect_path) {
    return expect_path + ".boundary";
  }

  // "<stem> <i|o><idx> <limb,...> <scale> <level>". Scale goes out at max_digits10 so
  // it round-trips a double exactly -- the client compares against it, and a re-rounded
  // value would reject every honest run.
  bool write_boundary_shape(const std::string &path) const {
    std::ofstream f(path, std::ios::out | std::ios::trunc);
    if (!f) return false;
    f << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto &n : boundary) {
      f << n.stem << " " << n.kind << n.idx << " ";
      for (std::size_t l = 0; l < n.mod_count; ++l)
        f << (l ? "," : "") << l;
      f << " " << n.scale_log2 << " " << n.level << "\n";
    }
    return static_cast<bool>(f);
  }

  bool read_boundary_shape(const std::string &path) {
    std::ifstream f(path);
    if (!f) return false;
    boundary.clear();
    std::string line;
    while (std::getline(f, line)) {
      if (line.find_first_not_of(" \t") == std::string::npos) continue;
      std::istringstream ls(line);
      BoundaryNet n;
      std::string who, limbs;
      if (!(ls >> n.stem >> who >> limbs >> n.scale_log2 >> n.level) || who.size() < 2 ||
          (who[0] != 'i' && who[0] != 'o')) {
        std::cerr << "[expect] malformed boundary line: " << line << "\n";
        return false;
      }
      n.kind = who[0];
      n.idx = static_cast<std::uint32_t>(std::stoul(who.substr(1)));
      // The limb list is contiguous 0..mc-1 by construction; its length is what the
      // net covers. Parsed as a list anyway so the file stays readable and stays the
      // same format the Lattigo side writes.
      n.mod_count = 1 + static_cast<std::size_t>(
                            std::count(limbs.begin(), limbs.end(), ','));
      boundary.push_back(std::move(n));
    }
    return true;
  }

  // A ciphertext's polys, [poly][limb][coeff] at `mc` limbs, written at `off`.
  // ct.data(p) is already [limb][coeff] at that ciphertext's OWN stride, and SEAL
  // drops limbs from the top, so the leading `mc` limbs are exactly the surviving
  // ones -- copying mc*N words from data(p) takes them. Mirrors the Lattigo
  // runtime's dumpCT so the two backends hand the shared boards identical bytes.
  void dumpCT(std::size_t off, std::size_t mc, const seal::Ciphertext &ct) {
    const std::size_t Npoly = ct.poly_modulus_degree();
    const std::size_t per_poly = mc * Npoly * sizeof(std::uint64_t);
    for (std::size_t p = 0; p < ct.size(); ++p)
      std::memcpy(trace_buf.data() + off + p * per_poly, ct.data(p), per_poly);
  }

  void negate(int16_t dst, int16_t src) {
    if (debug)
      std::cout << std::log2(ciphers[src].scale()) << std::endl;
    auto entries = sidecar.find_all(op_index);
    const seal::Ciphertext pre = entries.empty() ? seal::Ciphertext() : ciphers[src];
    evaluator->negate(ciphers[src], ciphers[dst]);
    if (entries.empty()) return;
    // No fork entry point needed: negate touches no key and no NTT, so the board
    // reads two plain [poly][limb][coeff] regions (layout_negate) that this
    // runtime can write itself.
    const std::size_t mc = ciphers[dst].coeff_modulus_size();
    const vfhe::TraceParams tp{ciphers[dst].poly_modulus_degree(), mc, 0};
    const auto L = vfhe::layout_negate(tp, ciphers[dst].size());
    const std::size_t need = std::max(entries[0]->trace_buffer_bytes, L.total_bytes);
    if (trace_buf.size() < need) trace_buf.resize(need);
    dumpCT(L.operand_byte_offset, mc, pre);
    dumpCT(L.result_byte_offset, mc, ciphers[dst]);
    emitOrStream(entries, static_cast<std::uint32_t>(mc), need, 0, "negate");
  }

  // mulcp / addcp share one board (layout_plainop): operand ct, the PLAINTEXT as a
  // single poly, then the result. The plaintext is the reason these have to be
  // traced at all -- it is a public input of the board that no proof pins, so an
  // untraced plainop is not merely unproved, it is the op a server would most like
  // to be unproved (SEAL left both untraced entirely, which is why no program with
  // a plaintext operand could ever reach ACCEPT on this backend).
  void tracePlainop(const seal::Ciphertext &a, const seal::Plaintext &pt,
                    const seal::Ciphertext &c,
                    const std::vector<const vfhe::TraceEntry *> &entries,
                    bool isMul) {
    // The op runs at the RESULT level, and the plaintext may carry fewer limbs
    // than the operand (it was encoded at its own compile-time level), so every
    // region is sized by the result's count -- same rule as the Lattigo runtime.
    const std::size_t mc = c.coeff_modulus_size();
    const std::size_t Npoly = c.poly_modulus_degree();
    const vfhe::TraceParams tp{Npoly, mc, 0};
    const auto L = vfhe::layout_plainop(tp, c.size());
    const std::size_t need = std::max(entries[0]->trace_buffer_bytes, L.total_bytes);
    if (trace_buf.size() < need) trace_buf.resize(need);
    dumpCT(L.operand_byte_offset, mc, a);
    std::memcpy(trace_buf.data() + L.plaintext_byte_offset, pt.data(),
                L.bytes_per_poly);
    dumpCT(L.result_byte_offset, mc, c);
    emitOrStream(entries, static_cast<std::uint32_t>(mc), need, 0,
                 isMul ? "pmul" : "padd");
  }
  void rescale(int16_t dst, int16_t src) {
    if (debug)
      std::cout << std::log2(ciphers[src].scale()) << std::endl;
    auto entries = sidecar.find_all(op_index);
    if (!entries.empty()) {
      const std::size_t needed = entries[0]->trace_buffer_bytes;
      if (trace_buf.size() < needed) trace_buf.resize(needed);
      // Capture the PRE-rescale source moduli BEFORE the call — rescale_traced
      // rescales in place (when dst aliases src), so reading afterwards yields
      // the already-shortened chain.
      std::vector<std::uint64_t> pre_mods;
      if (context_)
        if (auto cd = context_->get_context_data(ciphers[src].parms_id()))
          for (const auto &m : cd->parms().coeff_modulus())
            pre_mods.push_back(m.value());
      evaluator->rescale_traced(ciphers[src], ciphers[dst], trace_buf.data(),
                                trace_buf.size());
      // After rescale, dst has one fewer limb; mod_count is the surviving
      // limb count, matching the sidecar's per-surviving-limb entries.
      const std::uint32_t actual_mod_count =
          static_cast<std::uint32_t>(ciphers[dst].coeff_modulus_size());
      // The dropped prime q_last = the modulus in the pre-rescale chain but not
      // the post-rescale one. The sink needs it for the producing-side binding
      // proof (iNTT(dropped limb) ↔ divide-and-round advice) in F_{q_last};
      // without it the advice is unbound.
      std::uint64_t q_last = 0;
      if (context_) {
        std::vector<std::uint64_t> post_mods;
        if (auto cd = context_->get_context_data(ciphers[dst].parms_id()))
          for (const auto &m : cd->parms().coeff_modulus())
            post_mods.push_back(m.value());
        for (std::uint64_t v : pre_mods) {
          bool in_post = false;
          for (std::uint64_t d : post_mods)
            if (d == v) { in_post = true; break; }
          if (!in_post) q_last = v;
        }
      }
      emitOrStream(entries, actual_mod_count, needed, q_last, "rescale");
    } else {
      evaluator->rescale_to_next(ciphers[src], ciphers[dst]);
    }
  }
  // modswitch: for CKKS, SEAL's mod_switch_to_next dispatches to
  // mod_switch_drop_to_next -- a pure RNS truncation that copies the surviving
  // components and leaves them untouched (the scaling variant is rescale_to_next,
  // which is the separate `rescale` op below). That is exactly Lattigo's
  // DropLevel, so both backends feed the identical gen_board_modswitch.
  //
  // Trace = [operand][result] per vfhe::layout_modswitch, BOTH at the SURVIVING
  // limb count: a dropped limb has no downstream consumer and nothing about it is
  // provable. Manual dump (no patched-SEAL *_traced needed -- there are no engine
  // internals here, just the two ciphertexts), mirroring the rotate path above.
  void modswitch(int16_t dst, int16_t src, int16_t downFactor) {
    if (debug)
      std::cout << std::log2(ciphers[src].scale()) << std::endl;
    // downFactor <= 0 leaves dst unwritten; unchanged behaviour, and there is
    // nothing to trace because no drop happened.
    if (downFactor <= 0) return;
    auto entries = sidecar.find_all(op_index);
    // The DPS destination frequently IS the source register (the IR emits
    // `modswitchc(%x, %x)`), so the operand must be copied before the drop
    // overwrites it.
    seal::Ciphertext pre;
    if (!entries.empty()) pre = ciphers[src];

    evaluator->mod_switch_to_next(ciphers[src], ciphers[dst]);
    for (int i = 1; i < downFactor; i++) {
      evaluator->mod_switch_to_next_inplace(ciphers[dst]);
    }
    if (entries.empty()) return;

    const std::size_t needed = entries[0]->trace_buffer_bytes;
    const std::size_t mc =
        static_cast<std::size_t>(ciphers[dst].coeff_modulus_size());  // surviving
    const std::size_t Npoly = ciphers[dst].poly_modulus_degree();
    const std::size_t ctSize = ciphers[dst].size();
    const std::size_t limb_bytes = Npoly * sizeof(std::uint64_t);
    const std::size_t per_poly = mc * limb_bytes;      // trace stride, NOT pre's
    const std::size_t per_operand = ctSize * per_poly;
    const std::size_t buf_need = std::max(needed, 2 * per_operand);
    if (trace_buf.size() < buf_need) trace_buf.resize(buf_need);
    // Both regions are [poly][limb][coeff]. ct.data(p) is already [limb][coeff]
    // for poly p at that ciphertext's OWN limb stride, and SEAL drops from the
    // top, so the surviving limbs are the leading `mc` of the operand -- copying
    // per_poly bytes from data(p) takes exactly them.
    for (std::size_t p = 0; p < ctSize; ++p) {
      std::memcpy(trace_buf.data() + p * per_poly, pre.data(p), per_poly);
      std::memcpy(trace_buf.data() + per_operand + p * per_poly,
                  ciphers[dst].data(p), per_poly);
    }
    emitOrStream(entries, static_cast<std::uint32_t>(mc), buf_need, 0, "modswitch");
  }
  void upscale(int16_t dst, int16_t src, int16_t upFactor) {
    assert(0 && "This VM does not support native upscale op");
  }
  void addcc(int16_t dst, int16_t lhs, int16_t rhs) {
    if (debug)
      std::cout << std::log2(ciphers[lhs].scale())
                << std::log2(ciphers[rhs].scale()) << std::endl;
    ciphers[lhs].scale() = ciphers[rhs].scale();
    auto entries = sidecar.find_all(op_index);
    if (!entries.empty()) {
      const std::size_t needed = entries[0]->trace_buffer_bytes;
      if (trace_buf.size() < needed) trace_buf.resize(needed);
      evaluator->add_traced(ciphers[lhs], ciphers[rhs], ciphers[dst],
                            trace_buf.data(), trace_buf.size());
      const std::uint32_t actual_mod_count =
          static_cast<std::uint32_t>(ciphers[dst].coeff_modulus_size());
      emitOrStream(entries, actual_mod_count, needed, 0, "add");
    } else {
      evaluator->add(ciphers[lhs], ciphers[rhs], ciphers[dst]);
    }
  }
  void addcp(int16_t dst, int16_t lhs, int16_t rhs) {
    if (debug)
      std::cout << std::log2(ciphers[lhs].scale())
                << std::log2(plains[rhs].scale()) << std::endl;
    ciphers[lhs].scale() = plains[rhs].scale();
    auto entries = sidecar.find_all(op_index);
    const seal::Ciphertext pre = entries.empty() ? seal::Ciphertext() : ciphers[lhs];
    evaluator->add_plain(ciphers[lhs], plains[rhs], ciphers[dst]);
    if (!entries.empty())
      tracePlainop(pre, plains[rhs], ciphers[dst], entries, /*isMul=*/false);
  }
  void mulcc(int16_t dst, int16_t lhs, int16_t rhs) {
    if (debug)
      std::cout << std::log2(ciphers[lhs].scale())
                << std::log2(ciphers[rhs].scale()) << std::endl;
    auto entries = sidecar.find_all(op_index);
    if (!entries.empty()) {
      // If relin is also marked, the multiply + relinearize are captured into
      // ONE combined buffer ([layout_mul][layout_relin]) via multiply_relin_traced.
      bool has_relin = false;
      for (const auto *e : entries)
        if (e->op_kind == "relin") { has_relin = true; break; }
      const std::size_t needed = entries[0]->trace_buffer_bytes;
      if (trace_buf.size() < needed) trace_buf.resize(needed);
      if (has_relin) {
        evaluator->multiply_relin_traced(ciphers[lhs], ciphers[rhs], ciphers[dst],
                                         *relin_key, trace_buf.data(), trace_buf.size());
      } else {
        evaluator->mul_traced(ciphers[lhs], ciphers[rhs], ciphers[dst],
                              trace_buf.data(), trace_buf.size());
        evaluator->relinearize_inplace(ciphers[dst], *relin_key);
      }
      // Post-relin dst is size-2 at the base-limb count; mul entries read the
      // mul sub-region (offset 0), relin entries the relin sub-region.
      const std::uint32_t actual_mod_count =
          static_cast<std::uint32_t>(ciphers[dst].coeff_modulus_size());
      // Split the op's marks the way the Lattigo runtime does. A mulcc inside a
      // region is proved by the REGION board from its layout_mul prefix, while its
      // fused key-switch stays a per-op proof over the whole buffer -- so the two
      // sets of marks take different routes and read different regions.
      std::vector<const vfhe::TraceEntry *> member, rest;
      for (const auto *e : entries)
        (is_region_member(*e) ? member : rest).push_back(e);
      if (!member.empty()) {
        const vfhe::TraceParams mtp{ciphers[dst].poly_modulus_degree(),
                                    actual_mod_count, 0};
        accumulateRegion(*member[0], actual_mod_count,
                         vfhe::layout_mul(mtp, 2, 2).total_bytes);
      }
      const std::uint64_t P = special_prime();  // key-switch divides by P
      // The relin key row the traced evaluator used: RelinKeys::get_index of the
      // pre-relin degree, which for a size-3 product is row 0.
      expectKeySwitch(entries, static_cast<const seal::KSwitchKeys &>(*relin_key),
                      seal::RelinKeys::get_index(2), actual_mod_count, "relin");
      if (!rest.empty()) emitOrStream(rest, actual_mod_count, needed, P, "mul");
    } else {
      evaluator->multiply(ciphers[lhs], ciphers[rhs], ciphers[dst]);
      evaluator->relinearize_inplace(ciphers[dst], *relin_key);
    }
  }
  void mulcp(int16_t dst, int16_t lhs, int16_t rhs) {
    if (debug)
      std::cout << std::log2(ciphers[lhs].scale())
                << std::log2(plains[rhs].scale()) << std::endl;
    auto entries = sidecar.find_all(op_index);
    const seal::Ciphertext pre = entries.empty() ? seal::Ciphertext() : ciphers[lhs];
    evaluator->multiply_plain(ciphers[lhs], plains[rhs], ciphers[dst]);
    if (!entries.empty())
      tracePlainop(pre, plains[rhs], ciphers[dst], entries, /*isMul=*/true);
  }
  void bootstrap(int16_t dst, int64_t src, uint64_t targetLevel) {
    if (debug)
      std::cout << std::log2(ciphers[src].scale()) << std::endl;
    assert(0 && "This VM does not support bootstrap op");
    seal::Plaintext ptxt;
    std::vector<double> dats;
    decryptor->decrypt(ciphers[src], ptxt);
    encoder->decode(ptxt, dats);
    encode_internal(ptxt, dats, targetLevel, std::log2(ciphers[src].scale()));
    encryptor->encrypt(ptxt, ciphers[dst]);
  }

  void run() {
    int i = (header.hevm_header_size + config.config_body_length) / 8;
    int j = 0;
    op_index = 0;
    const auto bench_t0 = std::chrono::steady_clock::now();
    for (HEVMOperation &op : ops) {
      if (debug) {
        /* std::cout << std::oct << i++ << " " << std::dec << j++ << std::endl;
         */
        /* std::cout << op.opcode << " " << op.dst << " " << op.lhs << " " */
        /* << op.rhs << std::endl; */
        std::cout << std::endl;
        std::cout << std::oct << i++ << " " << std::dec << j++ << std::endl;
        std::cout << "opcode [" << op.opcode << "], dst [" << op.dst
                  << "], lhs [" << op.lhs << "], rhs [" << op.rhs << "]"
                  << std::endl;
      }
      // The op's ciphertext operands in BOARD SLOT order (slot k = MLIR operand
      // k+1, and EmitHEVM lowers those to lhs/rhs in order) and its plaintext one,
      // COPIED before the op runs: `dst` is frequently one of them. Only taken
      // when expectations are wanted -- it is a full ciphertext copy per operand.
      std::vector<seal::Ciphertext> keep;
      std::vector<const seal::Ciphertext *> ins;
      const seal::Plaintext *ptp = nullptr;
      if (expect.want()) {
        auto ct = [&](std::int16_t i) {
          keep.push_back(ciphers[i]);
        };
        switch (op.opcode) {
        case 1: case 2: case 3: case 4: ct(op.lhs); break;      // rot/neg/rescale/modswitch
        case 6: case 8: ct(op.lhs); ct(op.rhs); break;          // addcc / mulcc
        case 7: case 9:                                          // addcp / mulcp
          ct(op.lhs);
          if (static_cast<std::size_t>(op.rhs) < plains.size())
            ptp = &plains[op.rhs];
          break;
        default: break;
        }
        for (auto &c : keep) ins.push_back(&c);
      }
      switch (op.opcode) {
      case 0: { // Encode
        encode(op.dst, op.lhs, op.rhs >> 10, op.rhs & 0x3FF);
        break;
      }
      case 1: { // RotateC
        rotate(op.dst, op.lhs, op.rhs);
        break;
      }
      case 2: { // NegateC
        negate(op.dst, op.lhs);
        break;
      }
      case 3: { // RescaleC
        rescale(op.dst, op.lhs);
        break;
      }
      case 4: { // ModswtichC
        modswitch(op.dst, op.lhs, op.rhs);
        break;
      }
      case 5: { // UpscaleC
        upscale(op.dst, op.lhs, op.rhs);
        break;
      }
      case 6: { // AddCC
        addcc(op.dst, op.lhs, op.rhs);
        break;
      }
      case 7: { // AddCP
        addcp(op.dst, op.lhs, op.rhs);
        break;
      }
      case 8: { // MulCC
        mulcc(op.dst, op.lhs, op.rhs);
        break;
      }
      case 9: { // MulCP
        mulcp(op.dst, op.lhs, op.rhs);
        break;
      }
      case 10: { // Bootstrap
        bootstrap(op.dst, op.lhs, op.rhs);
        break;
      }
      default: {
        break;
      }
      }
      if (!ins.empty() || ptp)
        expectOpEndpoints(op_index, ins, ptp, ciphers[op.dst]);
      ++op_index;
    }
    // Streaming: block until every dispatched proof has finished on its GPU, then
    // report the aggregate verdict (the per-op PASS/FAIL lines stream during the run).
    if (sched) {
      const vfhe::ProofScheduler::Tally t = sched->finish();
      // Under the scheduler the per-proof observations live in the SCHEDULER (the
      // provers are separate processes and each sees only a subset), so the
      // inter-proof walk is its report, not the sink's.
      sched->chain_report(std::cout);
      std::cout << "[vFHE-sched] proved=" << t.proved << " failed=" << t.failed
                << " evicts=" << t.evicts << std::endl;
    } else if (pool) {
      const vfhe::ProverTally t = pool->wait();
      std::cout << "[vFHE-stream] passed=" << t.passed << " failed=" << t.failed
                << " retried=" << t.retried << " of " << t.submitted
                << " dispatched proofs" << std::endl;
    }
    // The endpoint expectations collected while the ops ran. Written here rather
    // than as each op finishes so the file is either complete or absent: a partial
    // manifest reports the missing nets as [UNPINNED], which reads like a gap in
    // the check rather than an interrupted run.
    for (const auto &f : regionFiles) std::remove(f.c_str());
    regionFiles.clear();
    // ONLY ON THE SETUP PROBE. A proving run must not author the file that judges it:
    // the values would come from the same process that produced the proofs, so every
    // net would be compared against the prover's own account of itself. `expect.path`
    // is empty for a proving run (loadHEVM), so this is belt-and-braces on top of that.
    if (probe_) expect.flush("SEAL client setup probe");
    // vFHE benchmark summary. proof_ns is accumulated inside the prover sink
    // (CRS gen + prove + verify); the rest of the run loop is the FHE work.
    const std::uint64_t total_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - bench_t0)
            .count());
    const std::uint64_t proof_ns = vfhe::LatticeZKSink::proof_ns();
    const std::uint64_t fhe_ns = total_ns > proof_ns ? total_ns - proof_ns : 0;
    const double s = 1e9;
    std::cout << "[vFHE-bench] fhe_op_time=" << (fhe_ns / s) << "s"
              << "  proof_time=" << (proof_ns / s) << "s"
              << " (crs_gen=" << (vfhe::LatticeZKSink::crs_gen_ns() / s) << "s)"
              << "  crs_keys=" << vfhe::LatticeZKSink::crs_count()
              << "  crs_mem=" << (vfhe::LatticeZKSink::crs_bytes() / 1e9) << " GB"
              << std::endl;
    // Inter-proof binding. Emitted HERE rather than from the sink destructor:
    // the ctypes driver never destroys the VM, so the destructor's copy never
    // ran and the check silently produced no output.
    // Only the INLINE sink owns a complete set of observations. Under the pool or
    // the scheduler the proofs ran in other processes, so the sink here has the
    // edges but none of the evidence -- its report would read "nothing checked"
    // and contradict the scheduler's, which is the authoritative one.
    if (!pool && !sched)
      if (auto *lz = dynamic_cast<vfhe::LatticeZKSink *>(sink))
        lz->chain_report(std::cout);
  }
};

extern "C" {
void *initFullVM(char *dir) {
  auto vm = new SEAL_HEVM();
  vm->loadSEAL(dir);
  return (void *)vm;
}
void *initClientVM(char *dir) {
  auto vm = new SEAL_HEVM();
  vm->loadClient(dir);
  return (void *)vm;
}
void *initServerVM(char *dir) {
  auto vm = new SEAL_HEVM();
  vm->loadServer(dir);
  return (void *)vm;
}

void create_context(char *dir) { SEAL_HEVM::create_context(dir); }

// The CLIENT half of the verifiable-FHE split. Mirrors the Lattigo runtime's exports
// of the same names (lib/Runtime/lattigo/main.go) so one driver serves both backends.
//
// clientSetup generates the evaluation keys THIS program needs, publishes them into
// the context dir for the server to switch under, and writes the setup-time
// expectation records (evaluation-key digests + plaintext constants) that
// vfhe_verify_tool pins the proofs against. clientPinIO adds the program's own
// boundary afterwards, from the ciphertexts the client encrypted and got back.
//
// Both run OUTSIDE the proving run: a file the prover wrote cannot pin the prover.
// Return 0 on success, -1 on error (diagnostics go to stderr).
int64_t clientSetup(char *dir, char *constant, char *vmfile, char *expectOut) {
  return SEAL_HEVM::client_setup(dir, constant, vmfile, expectOut) ? 0 : -1;
}

int64_t clientPinIO(void *vm, char *expectOut) {
  return static_cast<SEAL_HEVM *>(vm)->client_pin_io(expectOut) ? 0 : -1;
}

// Loader for server
void load(void *vm, char *constant, char *vmfile) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  hevm->loadConstants(constant);
  hevm->loadHEVM(vmfile);
}

// Loader for client
void loadClient(void *vm, void *is) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  std::istream &iss = *static_cast<std::istream *>(is);
  hevm->loadHeader(iss);
  hevm->resetResDst();
}

// encryption and decryption uses internal buffer id
void encrypt(void *vm, int64_t i, double *dat, int len) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  seal::Plaintext ptxt;
  std::vector<double> dats(dat, dat + len);
  hevm->encode_internal(ptxt, dats, hevm->arg_level[i], hevm->arg_scale[i]);
  hevm->encryptor->encrypt(ptxt, hevm->ciphers[i]);
  // KEPT for the client's boundary pinning. Registers are reused -- on ToyMulcp the
  // program's input and its result both live in register 0 -- so reading the register
  // after the run yields the RESULT where the input net expects the input.
  if (hevm->client_args.size() <= static_cast<std::size_t>(i))
    hevm->client_args.resize(static_cast<std::size_t>(i) + 1);
  hevm->client_args[i] = hevm->ciphers[i];
}
void decrypt(void *vm, int64_t i, double *dat) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  seal::Plaintext ptxt;
  hevm->decryptor->decrypt(hevm->ciphers[i], ptxt);
  std::vector<double> dats;
  hevm->encoder->decode(ptxt, dats);
  for (int i = 0; i < (1LL << (SEAL_HEVM::N - 1)); i++) {
    std::copy(dats.begin(), dats.end(), dat);
  }
}
// simple wrapper to elide getResIdx call
// use res_idx for i
void decrypt_result(void *vm, int64_t i, double *dat) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  decrypt(vm, hevm->res_dst[i], dat);
}

// We need this for communication code to access the proper buffer id
int64_t getResIdx(void *vm, int64_t i) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  return hevm->res_dst[i];
}

// use this to implement communication
void *getCtxt(void *vm, int64_t id) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  return &(hevm->ciphers[id]);
}

void preprocess(void *vm) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  hevm->preprocess();
}
void run(void *vm) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  hevm->run();
}
int64_t getArgLen(void *vm) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  return hevm->header.config_header.arg_length;
}
int64_t getResLen(void *vm) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  return hevm->header.config_header.res_length;
}
void setDebug(void *vm, bool enable) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  hevm->debug = enable;
}
void setToGPU(void *vm, bool ongpu) {
  assert(0 && "This Library does not support GPU Backend");
}
void printMem(void *vm) {
  auto hevm = static_cast<SEAL_HEVM *>(vm);
  /* std::cout << "MemUsage: 0.0GB (0.0%)\n"; */
  /* std::cout << "polyDegree: " << hevm->N << '\n'; */
  /* std::cout << "encodeOnline: " << 0 << "\n\n"; */
}
};
