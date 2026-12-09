// Public-constants generation and the bootstrap plan probe, called from the CRS drivers.

#ifndef VFHE_PUBCONST_GEN_H
#define VFHE_PUBCONST_GEN_H

#include <dlfcn.h>

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "vfhe/CrsPlan.h"

namespace vfhe {

inline std::string backend_runtime_so(const std::string &backend_ns) {
  if (const char *ov = std::getenv("HECATE_RUNTIME_SO")) return ov;
  const char *hecate = std::getenv("HECATE");
  const std::string root = std::string(hecate ? hecate : ".") + "/build/lib";
  std::string upper = backend_ns;
  for (char &c : upper) c = static_cast<char>(std::toupper((unsigned char)c));
  const std::string names[] = {"lib" + upper + "_HEVM.so",
                               "lib" + backend_ns + "_HEVM.so"};
  const std::string dirs[] = {root, root + "/Runtime"};
  for (const auto &d : dirs)
    for (const auto &n : names) {
      const std::string p = d + "/" + n;
      if (std::ifstream(p)) return p;
    }
  return root + "/lib" + upper + "_HEVM.so";
}

inline std::int64_t emit_public_constants(const std::string &backend_ns,
                                          const std::string &ctx_dir,
                                          const std::string &out_dir) {
  const std::string so = backend_runtime_so(backend_ns);
  void *h = ::dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::cerr << "[pubconst] no runtime library at " << so << " (" << ::dlerror()
              << ") -- public constants NOT regenerated\n";
    return -1;
  }
  using emit_fn = std::int64_t (*)(const char *, const char *);
  auto sym = ::dlsym(h, "emitPublicConstants");
  if (!sym) {
    std::cerr << "[pubconst] " << so
              << " exports no emitPublicConstants -- public constants NOT "
                 "regenerated\n";
    ::dlclose(h);
    return -1;
  }
  emit_fn emit = reinterpret_cast<emit_fn>(reinterpret_cast<std::uintptr_t>(sym));
  const std::int64_t n = emit(ctx_dir.c_str(), out_dir.c_str());
  if (n < 0) {
    std::cerr << "[pubconst] generation FAILED for backend " << backend_ns << "\n";
  } else {
    std::cerr << "[pubconst] " << n << " manifest entries written to " << out_dir
              << "/" << backend_ns << "\n";
  }
  return n;
}

inline std::int64_t emit_bootstrap_plan(const std::string &backend_ns,
                                        const std::string &ctx_dir,
                                        const std::string &out_path) {
  const std::string so = backend_runtime_so(backend_ns);
  void *h = ::dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::cerr << "[bootstrap-plan] no runtime library at " << so << " ("
              << ::dlerror() << ")\n";
    return -1;
  }
  auto sym = ::dlsym(h, "emitBootstrapPlan");
  if (!sym) {
    std::cerr << "[bootstrap-plan] " << so << " exports no emitBootstrapPlan\n";
    return -1;
  }
  using emit_fn = std::int64_t (*)(const char *, const char *);
  auto emit = reinterpret_cast<emit_fn>(reinterpret_cast<std::uintptr_t>(sym));
  const std::int64_t n = emit(ctx_dir.c_str(), out_path.c_str());
  if (n < 0) {
    std::cerr << "[bootstrap-plan] probe FAILED\n";
    return n;
  }
  std::cerr << "[bootstrap-plan] probe declares " << n << " proofs -> " << out_path
            << "\n";
  if (std::ifstream(out_path + ".expect"))
    std::cerr << "[bootstrap-plan] endpoint expectations -> " << out_path
              << ".expect  (pass to vfhe_verify_tool --expect)\n";
  return n;
}

struct BootstrapProofRow {
  std::uint32_t limb = 0;
  std::uint32_t mod_count = 0;
  std::size_t buffer = 0;
  std::string topology_key;
};

inline std::vector<BootstrapProofRow> read_bootstrap_manifest(
    const std::string &path) {
  std::vector<BootstrapProofRow> rows;
  std::ifstream in(path);
  if (!in) {
    std::cerr << "[bootstrap-plan] cannot read " << path << "\n";
    return rows;
  }
  std::string line;
  std::unordered_map<std::string, std::size_t> buf_index;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string name;
    std::uint64_t bytes = 0, mod_count = 0, aux = 0;
    if (!(ls >> name >> bytes >> mod_count >> aux)) continue;
    std::string limb_s, topo;
    std::vector<BootstrapProofRow> line_rows;
    while (ls >> limb_s >> topo) {
      BootstrapProofRow r;
      r.limb = static_cast<std::uint32_t>(std::strtoul(limb_s.c_str(), nullptr, 10));
      r.mod_count = static_cast<std::uint32_t>(mod_count);
      r.topology_key = topo;
      line_rows.push_back(std::move(r));
    }
    if (line_rows.empty()) continue;
    const auto it = buf_index.emplace(name, buf_index.size()).first;
    for (auto &r : line_rows) {
      r.buffer = it->second;
      rows.push_back(std::move(r));
    }
  }
  return rows;
}

inline std::size_t merge_bootstrap_plan(const std::vector<BootstrapProofRow> &rows,
                                        CrsPlan &plan) {
  std::size_t added = 0;
  plan.rebuild_index();
  for (const auto &r : rows) {
    const std::string id = crs_id_from_topology_key(r.topology_key, r.mod_count);
    if (id.empty()) {
      std::cerr << "[bootstrap-plan] no crs_id for " << r.topology_key
                << " -- it would prove as an unplanned op\n";
      continue;
    }
    if (CrsEntry *e = plan.find_by_crs_id(id)) {
      bool present = false;
      for (const auto &k : e->topology_keys)
        if (k == r.topology_key) { present = true; break; }
      if (!present) e->topology_keys.push_back(r.topology_key);
      continue;
    }
    CrsEntry e;
    e.crs_id = id;
    e.op_kind = crs_op_kind_from_topology_key(r.topology_key);
    e.field_slot = crs_field_slot_from_topology_key(r.topology_key);
    e.mod_count = r.mod_count;
    e.topology_keys.push_back(r.topology_key);
    plan.entries.push_back(std::move(e));
    plan.rebuild_index();
    ++added;
  }
  return added;
}

struct BootstrapBoundary {
  bool has_entry = false, has_exit = false;
  std::uint32_t entry_op = 0, entry_operand = 0, entry_limbs = 0;
  std::uint32_t exit_op = 0, exit_limbs = 0;
};

inline std::size_t merge_bootstrap_edges(const std::string &path,
                                         SidecarPlan &sidecar,
                                         BootstrapBoundary *boundary = nullptr) {
  std::ifstream in(path);
  if (!in) return 0;
  std::size_t added = 0;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string head;
    if (!(ls >> head)) continue;
    if (head == "entry" || head == "exit") {
      if (!boundary) continue;
      if (head == "entry") {
        BootstrapBoundary b = *boundary;
        if (ls >> b.entry_op >> b.entry_operand >> b.entry_limbs) {
          b.has_entry = true;
          *boundary = b;
        }
      } else {
        BootstrapBoundary b = *boundary;
        if (ls >> b.exit_op >> b.exit_limbs) {
          b.has_exit = true;
          *boundary = b;
        }
      }
      continue;
    }
    ChainEdge e{};
    e.producer_op_index =
        static_cast<std::uint32_t>(std::strtoul(head.c_str(), nullptr, 10));
    if (!(ls >> e.consumer_op_index >> e.consumer_operand >> e.limb_count))
      continue;
    // Optional fifth field: which component of the producer this operand carries.
    // Absent -- every .edges file written before it -- leaves the -1 default, i.e.
    // the ordinary component-wise rule. Read with a fresh int so a malformed tail
    // cannot corrupt an otherwise good edge.
    if (int pc = -1; ls >> pc) {
      e.producer_component = pc;
      // Optional sixth and seventh fields: the consumer component this edge binds
      // (-1 = all) and the producer's port role ("-" = its ordinary `out`).
      if (int cc = -1; ls >> cc) {
        e.consumer_component = cc;
        if (std::string role; ls >> role && role != "-") e.producer_role = role;
      }
    }
    sidecar.chain_edges.push_back(e);
    ++added;
  }
  return added;
}

inline std::size_t expand_bootstrap_sidecar(
    const std::vector<BootstrapProofRow> &rows, SidecarPlan &sidecar,
    const BootstrapBoundary *boundary = nullptr) {
  std::vector<std::uint32_t> boot_ops;
  for (const auto &te : sidecar.entries)
    if (te.op_kind == "bootstrap") boot_ops.push_back(te.op_index);
  if (boot_ops.empty()) return 0;

  if (boundary) {
    const std::set<std::uint32_t> boot(boot_ops.begin(), boot_ops.end());
    std::vector<ChainEdge> kept_edges;
    kept_edges.reserve(sidecar.chain_edges.size());
    for (ChainEdge e : sidecar.chain_edges) {
      const bool cons_boot = boot.count(e.consumer_op_index) != 0;
      const bool prod_boot = boot.count(e.producer_op_index) != 0;
      if (cons_boot) {
        if (!boundary->has_entry) continue;
        e.consumer_op_index = boundary->entry_op;
        e.consumer_operand = boundary->entry_operand;
        if (boundary->entry_limbs && boundary->entry_limbs < e.limb_count)
          e.limb_count = boundary->entry_limbs;
      }
      if (prod_boot) {
        if (!boundary->has_exit) continue;
        e.producer_op_index = boundary->exit_op;
        if (boundary->exit_limbs && boundary->exit_limbs < e.limb_count)
          e.limb_count = boundary->exit_limbs;
      }
      kept_edges.push_back(e);
    }
    sidecar.chain_edges = std::move(kept_edges);
  }

  std::vector<TraceEntry> kept;
  kept.reserve(sidecar.entries.size() + boot_ops.size() * rows.size());
  for (auto &te : sidecar.entries)
    if (te.op_kind != "bootstrap") kept.push_back(te);

  std::size_t added = 0;
  for (std::uint32_t op : boot_ops) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto &r = rows[i];
      TraceEntry te;
      te.op_index = bootstrap_sub_op(r.buffer);
      te.region_id = static_cast<int>(op);
      te.region_member_index = static_cast<int>(r.buffer);
      te.limb_index = r.limb;
      te.op_kind = crs_op_kind_from_topology_key(r.topology_key);
      te.topology_key = r.topology_key;
      te.trace_buffer_bytes = 0;
      te.mod_count = r.mod_count;
      kept.push_back(std::move(te));
      ++added;
    }
  }
  sidecar.entries = std::move(kept);
  return added;
}

}

#endif
