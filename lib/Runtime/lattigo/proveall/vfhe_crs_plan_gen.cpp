// vfhe_crs_plan_gen — PLAN-driven, GPU-load-balancing CRS pre-generation.
//
// The sibling `vfhe_crs_gen` reads a per-op-INSTANCE trace manifest
// (ctos_proofs.manifest) and therefore needs a prior full capture: it spawns one
// child per proof instance, each of which reads a trace buffer, builds an R1CS +
// WITNESS, and only then generates the CRS — most of that work is thrown away
// (witness) or redundant (many instances share one CRS shape).
//
// This driver instead reads the compiler-emitted *.crs_plan.json — the DEDUP'd
// set of DISTINCT CRS keys a program needs (one entry per crs_id, already
// collapsed from the per-instance sidecar) — and generates each MISSING key with
// NO trace at all: the child (`vfhe_prove_tool <backend> --crs-only <mod_count>
// <topology_key>`) builds the R1CS from compile-time params alone (crs_only), so
// there is no capture, no trace I/O, and no witness. Net: for SobelFilter, 41
// jobs instead of 489, each pure constraint-build + generator.
//
// The keygen cost is heterogeneous, so jobs are scheduled LONGEST-FIRST (LPT) and
// admitted under a memory cap for the big-field keys, spread across all visible
// GPUs (one worker per GPU, work-stealing, each child pinned via
// CUDA_VISIBLE_DEVICES). Pure orchestrator: no libsnark/CUDA linkage, it only
// fork/execs the prover and reads the crs_plan JSON (header-only CrsPlan.h).
//
// usage: vfhe_crs_plan_gen <backend> <crs_plan.json> [<crs_plan.json> ...]
// env:   HECATE_CRS_PLAN_DIR  key output dir (REQUIRED; <dir>/<backend>/<id>.crs)
//        HECATE_PROVE_GPUS    GPU count override (else nvidia-smi -L, else 1)
//        HECATE_CRS_GPU       forwarded to children (GPU-accelerated keygen)
//        HECATE_CRS_MAX_BIG   max concurrent big-field keygens (default = gpus)
//        HECATE_PROVE_RETRY   per-job retries on transient failure (default 2)
//        HECATE              repo root (locates build/bin/vfhe_prove_tool)
//        HECATE_CRS_PLAN_ONLY=1  write the setup artifacts (pubconst, bootstrap plan,
//                            expanded sidecar) and stop before any keygen
// exit:  0 iff every planned+supported+missing key was generated.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vfhe/BackendKind.h"
#include "vfhe/CrsPlan.h"
#include "vfhe/PubConstGen.h"

namespace fs = std::filesystem;

namespace {

// The ops whose R1CS shape is fully determined by the crs_id alone (pure
// symbolic constraints plus catalog-/crs_id-derivable determinants, no trace) and
// are therefore crs_only-capable. add/mul/mulcp/addcp are pure symbolic;
// rescale/relin/rotate additionally bake a prime or the rotation offset, all now
// recoverable without a trace.
bool op_is_crs_only_capable(const std::string &op_kind) {
  return op_kind == "add" || op_kind == "mul" || op_kind == "mulcp" ||
         op_kind == "addcp" || op_kind == "negate" ||
         op_kind == "modswitch" ||
         // relin: P + digit chain + psi are catalog-derivable (no trace); the
         // Q-factor and P-factor are separate crs_ids in the plan (one circuit
         // each). rescale: q_last = active_q_chain_prime(mod_count), now in the
         // crs_id. rotate: the output-automorphism permutation is rebuilt from the
         // rotation offset baked into the topology_key/crs_id (compiler-emitted
         // determinant → pbgen::lattigo_rotate_index), so no trace is needed.
         // rescale_dropped: the producing-side board (GS_INTT + c_last binding) is a
         // pure function of the dropped prime's field (psi_inv derived, not traced),
         // keyed by that field — a synthetic RSDROP_LIMB_0_<slot> plan entry.
         op_kind == "relin" || op_kind == "rescale" || op_kind == "rotate" ||
         op_kind == "rescale_dropped";
}

// A single keygen job (one distinct crs_id).
struct Job {
  std::string crs_id;
  std::string op_kind;
  std::string field_slot;
  std::string topology_key;   // representative (topology_keys[0])
  std::uint32_t mod_count = 0;
  double est_cost = 1.0;      // for the longest-first schedule
  bool big = false;          // memory-heavy (admitted under HECATE_CRS_MAX_BIG)
};

// Heuristic keygen cost + memory class. R1CS size (⇒ CRS gen time and RAM) grows
// with the field bit-width and, for key-switch ops, the decomposition length
// mod_count. The 60-bit q0 field (P0_60 / Q0_60) is the CPU big-int path and is
// by far the heaviest. Symbolic ops on 28-bit fields are uniformly light. Exact
// numbers don't matter — only the ORDER (so the longest job starts first and no
// GPU idles at the tail) and the big/small split (for memory admission).
void classify(Job &j) {
  const bool big_field =
      j.field_slot.find("_60") != std::string::npos;  // 60-bit q0
  const bool ks = (j.op_kind == "relin" || j.op_kind == "rotate");
  double c = 1.0;
  if (ks) c *= 4.0 * (1.0 + j.mod_count);  // decomposition-length scaling
  if (j.op_kind == "rescale") c *= 3.0;
  if (big_field) c *= 40.0;                // big-int CPU path dominates
  j.est_cost = c;
  j.big = big_field || (ks && j.mod_count >= 6);
}

int gpu_count() {
  if (const char *e = std::getenv("HECATE_PROVE_GPUS")) {
    int n = std::atoi(e);
    if (n > 0) return n;
  }
  int n = 0;
  if (FILE *p = popen("nvidia-smi -L 2>/dev/null", "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, p))
      if (line[0] == 'G') ++n;
    pclose(p);
  }
  return n > 0 ? n : 1;
}

std::string shq(const std::string &s) {
  std::string out = "'";
  for (char c : s) out += (c == '\'') ? "'\\''" : std::string(1, c);
  out += "'";
  return out;
}

const char *env_or(const char *k, const char *dflt) {
  const char *e = std::getenv(k);
  return e ? e : dflt;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0]
              << " <backend> <crs_plan.json> [<crs_plan.json> ...]\n";
    return 2;
  }
  const std::string backend = argv[1];
  // Canonical backend namespace the CHILD writes keys under (ensure_crs uses
  // backend_name(), which capitalizes: seal->SEAL, lattigo->Lattigo). The
  // missing-check, meta read-back, and key paths must all use this exact string.
  const std::string backend_ns =
      vfhe::backend_name(vfhe::backend_from_string(backend));
  const char *plan_dir = std::getenv("HECATE_CRS_PLAN_DIR");
  if (!plan_dir) {
    std::cerr << "vfhe_crs_plan_gen: HECATE_CRS_PLAN_DIR must be set (key output "
                 "dir; keys land in <dir>/<backend>/<crs_id>.crs)\n";
    return 2;
  }
  const char *hecate = std::getenv("HECATE");
  const std::string tool =
      (fs::path(hecate ? hecate : ".") / "build" / "bin" / "vfhe_prove_tool")
          .string();
  if (!fs::exists(tool)) {
    std::cerr << "vfhe_crs_plan_gen: prover not found at " << tool
              << " (set $HECATE)\n";
    return 2;
  }

  // Regenerate the public-constants manifest FIRST. The lintrans and permaccum
  // boards bake their constants into the constraint system, so crs_only cannot
  // build those R1CS without the manifest at all — and a manifest recorded by an
  // earlier proving run is whatever that prover presented, which is precisely the
  // value we must not take on trust. Deriving it here, from the FHE parameters and
  // the published keys, is what makes those constants public.
  //
  // Opt-in on HECATE_PUBCONST_CTX (the context directory supplying parameters and
  // keys): backends with no generator, and setups that manage the manifest out of
  // band, keep working untouched. A generation FAILURE is fatal, though — silently
  // falling back to a stale manifest would bake stale constants into keys.
  if (const char *ctx = std::getenv("HECATE_PUBCONST_CTX")) {
    const char *pubconst_dir = std::getenv("HECATE_CRS_PUBCONST");
    if (!pubconst_dir) {
      std::cerr << "vfhe_crs_plan_gen: HECATE_PUBCONST_CTX is set but "
                   "HECATE_CRS_PUBCONST (the manifest root) is not\n";
      return 2;
    }
    if (vfhe::emit_public_constants(backend_ns, ctx, pubconst_dir) < 0) return 2;
  }

  // Merge every plan file, dedup by crs_id (a fleet of programs shares shapes).
  vfhe::CrsPlan merged;
  for (int i = 2; i < argc; ++i) {
    vfhe::CrsPlan p;
    if (!vfhe::read_crs_plan(argv[i], p)) {
      std::cerr << "vfhe_crs_plan_gen: cannot read plan " << argv[i] << "\n";
      return 2;
    }
    for (auto &e : p.entries)
      if (!merged.find_by_crs_id(e.crs_id)) merged.entries.push_back(e);
    merged.rebuild_index();
  }

  // Expand the bootstrap. A ckks.bootstrapc mark stands for a whole FAMILY of
  // boards the way ckks.mulcc stands for two — but its expansion falls out of the
  // bootstrapping parameter derivation, not the MLIR op, so the runtime
  // enumerates it and the keys are folded in here. Without this every bootstrap
  // board proves against a runtime FNV-cache key, is written with an `unplanned_`
  // crs_id, and is rejected as uncheckable by the verifier.
  if (const char *ctx = std::getenv("HECATE_PUBCONST_CTX")) {
    const std::string mpath =
        (fs::path(plan_dir) / (backend_ns + "_bootstrap_plan.manifest")).string();
    if (vfhe::emit_bootstrap_plan(backend_ns, ctx, mpath) < 0) return 2;
    const auto rows = vfhe::read_bootstrap_manifest(mpath);
    if (rows.empty()) {
      std::cerr << "vfhe_crs_plan_gen: bootstrap probe declared no proofs\n";
      return 2;
    }
    const std::size_t added = vfhe::merge_bootstrap_plan(rows, merged);
    std::cout << "vfhe_crs_plan_gen: +" << added << " distinct bootstrap keys from "
              << rows.size() << " declared proofs\n";

    // Expand the sidecar too, from the SAME rows. The plan says which keys to
    // generate; the sidecar says which (op, limb) each artifact must claim, and
    // `verify` needs both -- a key with no artifact is `missing`, an artifact with
    // no plan row is `undeclared`. Deriving them from one probe is what keeps them
    // consistent; two sources would eventually disagree and every disagreement is a
    // rejection.
    if (const char *sc = std::getenv("HECATE_SIDECAR")) {
      vfhe::SidecarPlan sidecar;
      if (!vfhe::read_sidecar(sc, sidecar)) {
        std::cerr << "vfhe_crs_plan_gen: cannot read sidecar " << sc << "\n";
        return 2;
      }
      // The probe's inter-proof edges. Entries alone say WHICH proofs exist; the
      // edges say which result feeds which operand -- without them every interior
      // hand-off in the bootstrap resolves as a program input and lands as an
      // endpoint nobody can pin.
      //
      // BEFORE the expansion, not after: the same file carries the family's own
      // entry/exit sub-proofs, and the expansion is what rewrites the compiler's
      // two edges onto them -- while the `bootstrap` marks naming the far side are
      // still in the sidecar. Its own edges are all between sub-ops, so they pass
      // through the rewrite untouched.
      vfhe::BootstrapBoundary boundary;
      const std::size_t ne =
          vfhe::merge_bootstrap_edges(mpath + ".edges", sidecar, &boundary);
      std::cout << "vfhe_crs_plan_gen: +" << ne
                << " bootstrap chain edge(s)\n";
      if (ne == 0)
        std::cerr << "vfhe_crs_plan_gen: WARNING no bootstrap chain edges -- its "
                     "hand-offs will not be checked verifier-side\n";
      const std::size_t n =
          vfhe::expand_bootstrap_sidecar(rows, sidecar, &boundary);
      if (n == 0) {
        std::cerr << "vfhe_crs_plan_gen: sidecar has no `bootstrap` mark to expand"
                     " -- was the program compiled with mark-bootstrap?\n";
        return 2;
      }
      if (boundary.has_entry && boundary.has_exit) {
        std::cout << "vfhe_crs_plan_gen: bootstrap boundary wired -- entry op "
                  << boundary.entry_op << " operand " << boundary.entry_operand
                  << ", exit op " << boundary.exit_op << "\n";
      } else {
        // The ciphertext going into the bootstrap and the one coming out are
        // server-side intermediates: no --expect record can ever pin them, so an
        // unwired boundary is not something the endpoint pass can recover from. It
        // is a REJECT at verify time, and saying so here is what makes that
        // diagnosable rather than a bare unpinned count.
        std::cerr << "vfhe_crs_plan_gen: WARNING bootstrap boundary NOT wired"
                     " (entry=" << boundary.has_entry
                  << " exit=" << boundary.has_exit
                  << ") -- the bootstrap's input/output will be unpinnable"
                     " endpoints and verify will REJECT\n";
      }
      const std::string out =
          (fs::path(plan_dir) / (backend_ns + "_sidecar_expanded.json")).string();
      if (!vfhe::write_sidecar(out, sidecar)) {
        std::cerr << "vfhe_crs_plan_gen: cannot write " << out << "\n";
        return 2;
      }
      std::cout << "vfhe_crs_plan_gen: +" << n
                << " bootstrap sidecar entries -> " << out << "\n";
    }
  }

  // HECATE_CRS_PLAN_ONLY: stop after the SETUP artifacts (public constants, the
  // bootstrap plan with its .edges/.expect, the expanded sidecar) and generate no
  // key. That is the gate's stage 3 on its own -- what a keyless composition check
  // (chain_stmt_check --sidecar) needs, and cheap enough to rerun after any wiring
  // change without touching a multi-terabyte key store.
  if (const char *po = std::getenv("HECATE_CRS_PLAN_ONLY"); po && *po && *po != '0') {
    std::cout << "vfhe_crs_plan_gen: HECATE_CRS_PLAN_ONLY -- setup artifacts written, "
                 "no key generated\n";
    return 0;
  }

  // Which distinct keys are still missing on disk for this backend.
  const auto missing = vfhe::crs_plan_missing(merged, plan_dir, backend_ns);
  std::vector<std::string> missing_set(missing.begin(), missing.end());
  auto is_missing = [&](const std::string &id) {
    for (auto &m : missing_set) if (m == id) return true;
    return false;
  };

  // Each child re-derives its key's file name from (topology_key, mod_count), and the
  // rung tag (__B<cap>__) in that name comes from HECATE_VFHE_MAINT_CAPS. Without it
  // a child names every key at the single top cap: the top rung's job wrote an
  // untagged key no proof loads, and the lower rungs' jobs found that file and
  // skipped (LeNet: 124 unused keys, 3.9 TB). The plan's crs_ids already carry the
  // compiler's caps, so recover them from there when the caller did not forward them.
  if (!std::getenv("HECATE_VFHE_MAINT_CAPS")) {
    std::vector<unsigned long> caps;
    for (const auto &e : merged.entries) {
      const auto b = e.crs_id.find("__B");
      if (b == std::string::npos) continue;
      char *end = nullptr;
      const unsigned long c = std::strtoul(e.crs_id.c_str() + b + 3, &end, 10);
      if (end && end != e.crs_id.c_str() + b + 3 && std::string(end).rfind("__", 0) == 0 &&
          std::find(caps.begin(), caps.end(), c) == caps.end())
        caps.push_back(c);
    }
    if (!caps.empty()) {
      std::sort(caps.begin(), caps.end());
      std::string spec;
      for (auto c : caps) spec += (spec.empty() ? "" : ",") + std::to_string(c);
      ::setenv("HECATE_VFHE_MAINT_CAPS", spec.c_str(), 1);
      std::cout << "[crs-plan-gen] HECATE_VFHE_MAINT_CAPS unset; using the plan's caps "
                << spec << "\n";
    }
  }

  // Build the work list: missing AND crs_only-capable. Report the rest.
  std::vector<Job> jobs;
  int present = 0, deferred = 0;
  for (const auto &e : merged.entries) {
    if (!is_missing(e.crs_id)) { ++present; continue; }
    if (!op_is_crs_only_capable(e.op_kind)) {
      ++deferred;
      std::cout << "[crs-plan-gen] DEFER " << e.crs_id << " (op=" << e.op_kind
                << " bakes a prime/offset not yet crs_only-derivable)\n";
      continue;
    }
    Job j;
    j.crs_id = e.crs_id;
    j.op_kind = e.op_kind;
    j.field_slot = e.field_slot;
    j.mod_count = e.mod_count;
    j.topology_key = e.topology_keys.empty() ? std::string() : e.topology_keys[0];
    if (j.topology_key.empty()) {
      std::cout << "[crs-plan-gen] SKIP " << e.crs_id
                << " (no representative topology_key in plan)\n";
      continue;
    }
    classify(j);
    jobs.push_back(std::move(j));
  }

  // Longest-processing-time-first: start the heaviest keys before the GPUs fill,
  // so the makespan isn't dominated by a big key that started last on an idle GPU.
  std::sort(jobs.begin(), jobs.end(),
            [](const Job &a, const Job &b) { return a.est_cost > b.est_cost; });

  const int gpus = gpu_count();
  // Cap OpenMP threads PER CHILD. The CRS/QAP setup (r1cs_to_qap_instance_map,
  // r1cs_lattice_snark.hpp: #pragma omp parallel for) is CPU-bound and NOT covered
  // by HECATE_CRS_GPU, and OpenMP defaults to ALL cores — so N children each spawn
  // ~cores threads → N×cores contending, the CPU thrashes (load ≫ cores) and the
  // children crawl through their CPU phase, leaving GPUs idle. cores/gpus keeps the
  // aggregate near one-thread-per-core: every child's CPU phase runs in parallel and
  // they reach the GPU phase together, so all GPUs light up. Override: HECATE_CRS_OMP.
  const unsigned hw = std::thread::hardware_concurrency();
  const int omp_threads =
      std::getenv("HECATE_CRS_OMP")
          ? std::max(1, std::atoi(std::getenv("HECATE_CRS_OMP")))
          : std::max(1, static_cast<int>(hw ? hw : 1u) / std::max(1, gpus));
  const int max_big = std::getenv("HECATE_CRS_MAX_BIG")
                          ? std::max(1, std::atoi(std::getenv("HECATE_CRS_MAX_BIG")))
                          : gpus;
  const int max_retry = std::getenv("HECATE_PROVE_RETRY")
                            ? std::atoi(std::getenv("HECATE_PROVE_RETRY"))
                            : 2;

  std::cout << "[crs-plan-gen] " << merged.entries.size() << " distinct CRS in plan, "
            << present << " present, " << deferred << " deferred, " << jobs.size()
            << " to generate across " << gpus << " GPU(s) (OMP_NUM_THREADS="
            << omp_threads << "/child); dir=" << plan_dir << "/" << backend_ns
            << "\n";
  if (jobs.empty()) {
    std::cout << "[crs-plan-gen] nothing to generate.\n";
    return 0;
  }

  // Memory-aware admission: at most max_big heavy keygens resident at once,
  // independent of GPU count (each big-field key can be tens of GB of host RAM).
  std::atomic<std::size_t> next{0};
  std::atomic<int> passed{0}, failed{0}, retried{0};
  std::mutex log_mtx, big_mtx;
  std::condition_variable big_cv;
  int big_running = 0;
  const auto t0 = std::chrono::steady_clock::now();

  const std::string logdir = (fs::path(plan_dir) / "crs_gen_logs").string();
  std::error_code ec;
  fs::create_directories(logdir, ec);

  auto worker = [&](int gpu) {
    for (;;) {
      const std::size_t idx = next.fetch_add(1);
      if (idx >= jobs.size()) return;
      const Job &job = jobs[idx];

      // Admission for heavy keys (RAII release even on early continue).
      bool admitted_big = false;
      if (job.big) {
        std::unique_lock<std::mutex> lk(big_mtx);
        big_cv.wait(lk, [&] { return big_running < max_big; });
        ++big_running;
        admitted_big = true;
      }
      struct BigRelease {
        bool active; int &running; std::mutex &m; std::condition_variable &cv;
        ~BigRelease() {
          if (!active) return;
          { std::lock_guard<std::mutex> lk(m); --running; }
          cv.notify_one();
        }
      } big_release{admitted_big, big_running, big_mtx, big_cv};

      const std::string logfile =
          (fs::path(logdir) / (job.crs_id + ".log")).string();
      std::string cmd =
          "CUDA_VISIBLE_DEVICES=" + std::to_string(gpu) +
          " OMP_NUM_THREADS=" + std::to_string(omp_threads) +
          " HECATE_CRS_GENONLY=1" +
          " HECATE_CRS_PLAN_DIR=" + shq(plan_dir) +
          " HECATE_CRS_BACKEND=" + shq(backend) +
          " HECATE_CRS_GPU=" + std::string(env_or("HECATE_CRS_GPU", "0")) +
          // GPU the generator's QAP instance-map phase too (the CPU-bound
          // r1cs_to_qap sparse eval), so each child stays GPU-busy end-to-end
          // instead of stalling the GPU during a long CPU QAP phase. Default on
          // when GPU keygen is on; override with HECATE_QAP_GEN_GPU.
          " HECATE_QAP_GEN_GPU=" +
          std::string(env_or("HECATE_QAP_GEN_GPU",
                             env_or("HECATE_CRS_GPU", "0"))) + " " +
          shq(tool) + " " + shq(backend) + " --crs-only " +
          std::to_string(job.mod_count) + " " + shq(job.topology_key) + " > " +
          shq(logfile) + " 2>&1";

      bool ok = false;
      for (int attempt = 0; attempt <= max_retry; ++attempt) {
        if (attempt > 0) {
          retried.fetch_add(1);
          std::this_thread::sleep_for(std::chrono::seconds(10 * attempt));
        }
        if (std::system(cmd.c_str()) == 0) { ok = true; break; }
      }
      // A child that exits 0 under a different crs_id than the plan's has not made
      // this key (see the caps recovery above): count it as a failure, not a pass.
      if (ok && !fs::exists(fs::path(plan_dir) / backend_ns / (job.crs_id + ".crs"))) {
        ok = false;
        std::lock_guard<std::mutex> lk(log_mtx);
        std::cout << "[crs-plan-gen] " << job.crs_id
                  << ": child wrote no key under this crs_id (name mismatch)\n";
      }
      (ok ? passed : failed).fetch_add(1);
      std::lock_guard<std::mutex> lk(log_mtx);
      std::cout << "[crs-plan-gen] gpu" << gpu << " ["
                << (passed.load() + failed.load()) << "/" << jobs.size() << "] "
                << (ok ? "CRS  " : "FAIL ") << job.crs_id
                << (ok ? "" : "  (see " + logfile + ")") << "\n";
    }
  };

  std::vector<std::thread> pool;
  for (int g = 0; g < gpus; ++g) pool.emplace_back(worker, g);
  for (auto &t : pool) t.join();

  // Write-back: fold the realized (fnv_cs, constraint_count) each child recorded
  // in <dir>/<backend>/<crs_id>.crs.meta into the merged plan, and emit it as
  // <first-plan>.gen.json (a completed manifest; never clobbers compiler output).
  for (auto &e : merged.entries) {
    const std::string meta =
        std::string(plan_dir) + "/" + backend_ns + "/" + e.crs_id + ".crs.meta";
    std::ifstream mi(meta);
    if (!mi) continue;
    std::string k, v;
    while (mi >> k >> v) {
      if (k == "fnv_cs") e.fnv_cs = std::strtoull(v.c_str(), nullptr, 10);
      else if (k == "constraints") e.constraint_count = std::strtoull(v.c_str(), nullptr, 10);
    }
  }
  const std::string out_plan = std::string(argv[2]) + ".gen.json";
  vfhe::write_crs_plan(out_plan, merged);

  const auto secs = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - t0).count();
  std::cout << "[crs-plan-gen] DONE generated=" << passed.load() << " failed="
            << failed.load() << " of " << jobs.size() << " (" << retried.load()
            << " retries, " << deferred << " deferred) in " << secs << "s; plan+meta -> "
            << out_plan << "\n";
  return failed.load() == 0 ? 0 : 1;
}
