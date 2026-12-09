// chain_stmt_check -- the COMPOSITION half of verification over a CHAIN_ONLY sweep.
//
//   chain_stmt_check <stmt_dir> <bootstrap_plan_manifest>
//                    [--sidecar <expanded_sidecar.json>] [--expect <file>]...
//                    [--pubconst <dir>] [--show <n>]
//
// <stmt_dir> holds the proof-less artifacts a CHAIN_ONLY sweep writes when
// HECATE_CHAIN_STMT_DIR is set (LatticeZKSink chain_only_statement): every board's
// statement and port map, no proof. <bootstrap_plan_manifest> is the setup probe's
// plan (Lattigo_bootstrap_plan.manifest) with its .edges file beside it.
//
// With --sidecar the plan is the EXPANDED sidecar `verify` takes (the program's own
// ops plus the bootstrap family, boundary edges rewritten across the band), so the
// program's statements compose with the bootstrap's exactly as they do at verify
// time; without it the plan is the bootstrap family alone, built from the manifest.
//
// It runs exactly the ChainVerifier walk `verify` runs -- the same plan binding
// (VerifierPlan: every statement must match a planned board, every planned board must
// be presented), the same output automorphisms (split combine and baby rotation,
// recomputed from the PLANNED Galois element), the same derived-constant recompute,
// the same declared-edge walk and cross-prime tie rule, and with --expect the same
// endpoint verdict (vfhe/EndpointPinning.h, shared with verify) -- but with NO SNARK:
// the statements are the prover's own, so this is a wiring check (do the declared
// edges and the port maps describe one dataflow the honest values satisfy, and is
// every endpoint one the client pins?), not a soundness verdict.
//
// Reported per FAMILY (the dump-buffer prefix: ctos_mu, ctos_md, ctos_lt, ...), so a
// wiring change can be judged on the hand-offs it touches.

#include "vfhe/ChainVerifier.h"
#include "vfhe/CrsPlan.h"
#include "vfhe/EndpointPinning.h"
#include "vfhe/ExpectFile.h"
#include "vfhe/ProofArtifact.h"
#include "vfhe/PubConstGen.h"
#include "vfhe/PublicConstants.h"
#include "vfhe/VerifierPlan.h"

#include <dirent.h>

#include <fstream>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> list_vfp(const std::string &dir) {
  std::vector<std::string> out;
  DIR *d = ::opendir(dir.c_str());
  if (!d) return out;
  while (dirent *e = ::readdir(d)) {
    const std::string n = e->d_name;
    if (n.size() > 4 && n.compare(n.size() - 4, 4, ".vfp") == 0)
      out.push_back(dir + "/" + n);
  }
  ::closedir(d);
  return out;
}

// buffer index -> dump-buffer name, in manifest (sub-op) order.
std::vector<std::string> buffer_names(const std::string &manifest) {
  std::vector<std::string> names;
  std::map<std::string, std::size_t> seen;
  std::ifstream in(manifest);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string name, b, mc, ax, limb, topo;
    if (!(ls >> name >> b >> mc >> ax >> limb >> topo)) continue;
    if (seen.emplace(name, names.size()).second) names.push_back(name);
  }
  return names;
}

std::string family_of(std::uint32_t op, const std::vector<std::string> &names) {
  if (op < vfhe::kBootstrapSubOpBase) return "program";
  const std::size_t i = op - vfhe::kBootstrapSubOpBase;
  if (i >= names.size()) return "?";
  const std::string &n = names[i];
  const std::size_t u = n.rfind('_');
  return u == std::string::npos ? n : n.substr(0, u);
}

std::string family_of_net(const std::string &net, const std::vector<std::string> &names) {
  // "x<op>:..", "v<op>.", "k<op>:", "g:..", "s<op>:", "w<op>.", "t<op>."
  if (net.size() < 2 || net[0] == 'g') return "global";
  const std::uint32_t op =
      static_cast<std::uint32_t>(std::strtoul(net.c_str() + 1, nullptr, 10));
  return family_of(op, names);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: chain_stmt_check <stmt_dir> <bootstrap_plan_manifest> "
                 "[--sidecar <expanded.json>] [--expect <file>]... [--pubconst <dir>] "
                 "[--show <n>]\n";
    return 2;
  }
  const std::string dir = argv[1], manifest = argv[2];
  std::string sidecar_path, pubconst_dir;
  std::vector<std::string> expect_paths;
  int maxshow = 25;
  if (const char *e = std::getenv("CHAIN_STMT_SHOW")) maxshow = std::atoi(e);
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--sidecar" && i + 1 < argc) { sidecar_path = argv[++i]; continue; }
    if (a == "--expect" && i + 1 < argc) { expect_paths.push_back(argv[++i]); continue; }
    if (a == "--pubconst" && i + 1 < argc) { pubconst_dir = argv[++i]; continue; }
    if (a == "--show" && i + 1 < argc) { maxshow = std::atoi(argv[++i]); continue; }
    std::cerr << "chain_stmt_check: unrecognised argument " << a << "\n";
    return 2;
  }
  const auto rows = vfhe::read_bootstrap_manifest(manifest);
  const auto names = buffer_names(manifest);
  vfhe::SidecarPlan plan;
  std::size_t nedges = 0;
  if (!sidecar_path.empty()) {
    if (!vfhe::read_sidecar(sidecar_path, plan) || plan.entries.empty()) {
      std::cerr << "chain_stmt_check: cannot read sidecar " << sidecar_path << "\n";
      return 2;
    }
    nedges = plan.chain_edges.size();
  } else {
    for (const auto &r : rows) {
      vfhe::TraceEntry te{};
      te.op_index = vfhe::bootstrap_sub_op(r.buffer);
      te.limb_index = r.limb;
      te.topology_key = r.topology_key;
      te.op_kind = vfhe::crs_op_kind_from_topology_key(r.topology_key);
      te.mod_count = r.mod_count;
      plan.entries.push_back(te);
    }
    vfhe::BootstrapBoundary boundary;
    nedges = vfhe::merge_bootstrap_edges(manifest + ".edges", plan, &boundary);
  }
  plan.rebuild_index();

  vfhe::ChainVerifier cv;
  cv.load_plan(plan);
  vfhe::verifier::VerifierPlan vp = vfhe::verifier::build_verifier_plan(plan);
  vfhe::verifier::DerivedConstants dc;
  dc.dropped_prime = vp.dropped_prime;
  dc.special_prime = vfhe::verifier::build_special_primes(plan);
  for (const auto &msg : vp.inconsistencies) std::cerr << "  [PLAN] " << msg << "\n";

  std::size_t files = 0, bad_files = 0, perm_ports = 0, undeclared = 0,
              relabelled = 0, perm_bad = 0, const_bad = 0;
  std::map<std::string, std::vector<std::uint64_t>> perm_cache;
  for (const auto &path : list_vfp(dir)) {
    vfhe::ProofMeta m;
    std::vector<std::uint64_t> lohi;
    if (!vfhe::read_proof_artifact(path, m, &lohi, nullptr)) {
      ++bad_files;
      continue;
    }
    // v3 artifacts carry no port array; the sweep writes the board's own map
    // beside each statement (LatticeZKSink chain_only_statement).
    {
      std::ifstream pf(path + ".ports");
      if (pf) m.ports = vfhe::connect_deserialize(pf);
    }
    if (!m.ports.valid) {
      ++bad_files;
      continue;
    }
    ++files;
    // THE PLAN BINDING verify applies: the statement must be a planned board, under
    // the planned key, field and mod_count, and each board is satisfied once.
    const vfhe::verifier::MatchResult mr = vfhe::verifier::match_artifact(vp, m);
    if (mr.kind != vfhe::verifier::MatchKind::Ok) {
      if (mr.kind == vfhe::verifier::MatchKind::Undeclared) {
        if (undeclared++ < 10)
          std::cerr << "  [UNDECLARED] " << path << "\n";
      } else if (relabelled++ < 10) {
        std::cerr << "  [RELABELLED] " << path << " want " << mr.want << " got "
                  << mr.got << "\n";
      }
      continue;
    }
    mr.board->observed = true;
    const std::string planned_topo = mr.board->topology;
    if (!vfhe::verifier::check_derived_constants(m, lohi, dc, std::cerr)) ++const_bad;
    const std::uint32_t owner =
        m.region_id >= 0 ? static_cast<std::uint32_t>(m.region_id) : m.op_index;
    for (const auto &p : m.ports.ports) {
      if (p.offset + p.length > m.statement_size) continue;
      // The rotated output ports (split combine `out`, baby rotation `qp`) are
      // placed through the automorphism recomputed from the PLANNED Galois element,
      // exactly as verify places them.
      const std::vector<std::uint64_t> *perm = nullptr;
      std::uint64_t gal = 0;
      if (p.dir == vfhe::PortDir::Out &&
          vfhe::verifier::port_is_rotated(planned_topo, p.name, gal)) {
        const std::string ck = std::to_string(p.length) + "/" + std::to_string(gal);
        auto it = perm_cache.find(ck);
        if (it == perm_cache.end())
          it = perm_cache
                   .emplace(ck, vfhe::verifier::lattigo_automorphism_ntt_index(
                                    p.length, gal))
                   .first;
        if (it->second.empty() || !vfhe::verifier::is_permutation_of_n(it->second)) {
          ++perm_bad;
          continue;
        }
        if (!pubconst_dir.empty()) {
          // Same cross-check verify makes against the public-constants store.
          const vfhe::MpShapeTokens tok = vfhe::mp_tokens_from_topology_key(planned_topo);
          vfhe::PubConstEntry e;
          const std::string pkey =
              vfhe::pubconst_shape_key("mpksidx", tok.L, tok.nP, tok.k, tok.variant());
          bool ok = vfhe::pubconst_read(pubconst_dir, m.backend, pkey, e) &&
                    e.kind == vfhe::PubConstKind::MpRotIdx && e.N == p.length &&
                    e.data.size() == p.length;
          for (std::size_t i = 0; ok && i < p.length; ++i)
            ok = e.data[i] % p.length == it->second[i];
          if (!ok) {
            ++perm_bad;
            continue;
          }
        }
        perm = &it->second;
        ++perm_ports;
      }
      vfhe::PortValues vals;
      vals.reserve(p.length * 2);
      for (std::size_t i = 0; i < p.length; ++i) {
        const std::size_t src = perm ? static_cast<std::size_t>((*perm)[i]) : i;
        vals.push_back(lohi[2 * (p.offset + src)]);
        vals.push_back(lohi[2 * (p.offset + src) + 1]);
      }
      cv.observe(owner, m.limb_index, p.name, p.dir, std::move(vals), p.cls,
                 m.mod_count, m.region_id, m.part, m.p_int);
    }
  }
  std::size_t missing = 0;
  std::map<std::string, std::size_t> missing_by;
  for (const auto &kv : vp.boards)
    for (const auto &b : kv.second)
      if (!b.observed) {
        ++missing;
        ++missing_by[family_of(b.op_index, names) + " " +
                     vfhe::crs_op_kind_from_topology_key(b.topology)];
      }
  std::cout << "[stmt-check] " << files << " statement(s) read (" << bad_files
            << " unreadable), " << plan.entries.size() << " planned row(s), "
            << vp.count() << " planned board(s), " << nedges
            << " declared edge(s), " << perm_ports << " rotated out port(s)\n";
  std::cout << "[stmt-check] plan binding: undeclared=" << undeclared
            << " relabelled=" << relabelled << " missing=" << missing
            << " plan_inconsistent=" << vp.inconsistencies.size()
            << " automorphism_bad=" << perm_bad << "\n";
  for (const auto &kv : missing_by)
    std::cout << "    missing " << kv.second << "  " << kv.first << "\n";
  std::cout << "[stmt-check] derived constants: recomputed=" << dc.checked
            << " MISMATCHED=" << dc.mismatch << " underivable=" << dc.underived
            << "\n";

  const auto r = cv.check();
  vfhe::chain_print(std::cout, r, cv.observation_count());

  // ---- per-family breakdown ------------------------------------------------
  std::map<std::string, std::size_t> fail_by;
  for (const auto &f : r.failures)
    ++fail_by[family_of(f.producer_op, names) + " -> " +
              family_of(f.consumer_op, names) + " : " +
              f.reason.substr(0, f.reason.find(" [")) ];
  std::cout << "[stmt-check] conflicts by family (producer -> consumer : reason):\n";
  for (const auto &kv : fail_by)
    std::cout << "    " << kv.second << "  " << kv.first << "\n";

  std::map<std::string, std::size_t> untied;
  for (std::uint32_t op : r.shared_untied_ops) ++untied[family_of(op, names)];
  std::cout << "[stmt-check] ops with a shared net NOT tied across two fields, by family:\n";
  for (const auto &kv : untied) std::cout << "    " << kv.second << "  " << kv.first << "\n";

  // Declared-edge walk, per family pair: matched / mismatched / unobserved / skipped.
  struct Tally {
    std::size_t matched = 0, mismatched = 0, unobserved = 0, unplanned = 0, discarded = 0;
  };
  std::map<std::string, Tally> edges_by;
  int unobs_shown = 0, unplanned_shown = 0;
  for (const auto &e : plan.chain_edges) {
    auto &t = edges_by[family_of(e.producer_op_index, names) + " -> " +
                       family_of(e.consumer_op_index, names) + " (operand " +
                       std::to_string(e.consumer_operand) + ", comp " +
                       std::to_string(e.producer_component) +
                       (e.consumer_component >= 0
                            ? "->" + std::to_string(e.consumer_component)
                            : std::string()) +
                       (e.producer_role.empty() ? std::string() : " " + e.producer_role) +
                       ")"];
    const std::uint32_t limbs = e.limb_count ? e.limb_count : 1u;
    for (std::uint32_t l = 0; l < limbs; ++l) {
      // The verifier's own disposition (ChainVerifier::limb_disposition).
      const auto disp = cv.limb_disposition(e, l);
      if (disp == vfhe::ChainVerifier::LimbDisposition::Discarded) {
        ++t.discarded;
        continue;
      }
      if (disp == vfhe::ChainVerifier::LimbDisposition::Unplanned) {
        ++t.unplanned;
        if (unplanned_shown++ < maxshow)
          std::cout << "[stmt-check] UNPLANNED edge-limb " << e.producer_op_index << "("
                    << family_of(e.producer_op_index, names) << ") -> "
                    << e.consumer_op_index << "(" << family_of(e.consumer_op_index, names)
                    << ") operand " << e.consumer_operand << " limb " << l << "\n";
        continue;
      }
      // The verdict's own test (ChainVerifier::edge_limb), so this table sums to
      // the [chain] line above.
      const auto st = cv.edge_limb(e, l);
      if (!st.observed) {
        ++t.unobserved;
        if (unobs_shown++ < maxshow)
          std::cout << "[stmt-check] UNOBSERVED edge " << e.producer_op_index << "("
                    << family_of(e.producer_op_index, names) << ") -> "
                    << e.consumer_op_index << "(" << family_of(e.consumer_op_index, names)
                    << ") operand " << e.consumer_operand << " comp "
                    << e.producer_component << "->" << e.consumer_component << " "
                    << (e.producer_role.empty() ? "-" : e.producer_role) << " limb " << l
                    << "\n";
      } else if (st.ok) ++t.matched;
      else ++t.mismatched;
    }
  }
  std::cout << "[stmt-check] declared edges by family (edge-limbs: matched / MISMATCHED / "
               "unobserved / unplanned / discarded-by-modswitch):\n";
  for (const auto &kv : edges_by)
    std::cout << "    " << kv.second.matched << " / " << kv.second.mismatched << " / "
              << kv.second.unobserved << " / " << kv.second.unplanned << " / "
              << kv.second.discarded << "   " << kv.first << "\n";

  // Dangling endpoints by family and kind.
  const auto eps = cv.endpoints();
  std::map<std::string, std::size_t> dangling;
  for (const auto &ep : eps)
    ++dangling[std::string(ep.kind == vfhe::ChainVerifier::EndpointKind::Input
                               ? "input  "
                               : ep.kind == vfhe::ChainVerifier::EndpointKind::Output
                                     ? "output "
                                     : "const  ") +
               family_of_net(ep.net, names)];
  std::cout << "[stmt-check] endpoints by kind and family:\n";
  for (const auto &kv : dangling)
    std::cout << "    " << kv.second << "  " << kv.first << "\n";

  int shown = 0;
  for (const auto &f : r.failures) {
    if (shown++ >= maxshow) break;
    std::cout << "[stmt-check] BROKEN " << f.net << " op" << f.producer_op << "("
              << family_of(f.producer_op, names) << ") -> op" << f.consumer_op << "("
              << family_of(f.consumer_op, names) << ") limb " << f.limb << ": "
              << f.reason << "\n";
  }

  // ---- endpoints against the client's expectation file(s) ------------------
  bool endpoints_ok = true;
  if (!expect_paths.empty()) {
    std::map<std::string, vfhe::Expectation> expect;
    std::string label;
    for (const auto &ep : expect_paths) {
      std::map<std::string, vfhe::Expectation> one;
      if (!vfhe::load_expectations_binary(ep, one)) {
        std::cerr << "chain_stmt_check: cannot read expectation file " << ep << "\n";
        return 2;
      }
      for (auto &kv : one) {
        auto it = expect.find(kv.first);
        if (it != expect.end() && it->second.vals != kv.second.vals) {
          std::cerr << "chain_stmt_check: net " << kv.first
                    << " has DIFFERENT records in two expectation files\n";
          return 2;
        }
        expect.emplace(kv.first, std::move(kv.second));
      }
      label += (label.empty() ? "" : "+") + ep;
    }
    std::cout << "[stmt-check] endpoint verdict against " << expect.size()
              << " expectation record(s):\n";
    std::ostringstream detail;
    const auto pr = vfhe::verifier::pin_endpoints(
        cv, eps, expect, dc.recomputed_nets, vfhe::verifier::build_region_internal(plan),
        vfhe::verifier::build_consumed_limbs(plan), detail, label,
        static_cast<std::size_t>(maxshow < 0 ? 0 : maxshow));
    vfhe::verifier::print_endpoint_report(std::cout, pr);
    // Every remaining gap by family, so it names its owner.
    std::map<std::string, std::size_t> by;
    for (const auto &n : pr.unpinned_nets) ++by["UNPINNED " + family_of_net(n, names)];
    for (const auto &n : pr.mismatched_nets) ++by["MISMATCH " + family_of_net(n, names)];
    for (const auto &n : pr.unknown_nets) ++by["UNKNOWN  " + family_of_net(n, names)];
    for (const auto &kv : by) std::cout << "    " << kv.second << "  " << kv.first << "\n";
    std::cout << detail.str();
    endpoints_ok = pr.ok();
  }
  // An unplanned edge-limb is a hand-off nobody was asked to look at; this check
  // does not call a run clean while any remain (the modswitch-discarded limbs are
  // counted apart: no board reads them by construction).
  const bool ok = r.ok() && r.unobserved == 0 && r.unplanned_limb == 0 &&
                  undeclared == 0 && relabelled == 0 &&
                  missing == 0 && perm_bad == 0 && const_bad == 0 && endpoints_ok;
  std::cout << "[stmt-check] VERDICT " << (ok ? "CLEAN" : "NOT CLEAN") << "\n";
  return ok ? 0 : 1;
}
