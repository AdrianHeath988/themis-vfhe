// Compile-time partition of the CKKS op-DAG into the paper's layered subcircuits
// C0(M1(C1(M2(...(CL))))) (Atapoor §3.1): each C_k a maximal region of POINTWISE
// gates, each M_k a wire-mixing MAINTENANCE boundary. Pointwise gates compose freely
// within a (prime, level) box and only maintenance ops mix wires across primes, so
// maintenance ops are exactly the region boundaries.
//
// ckks.mulcc is the one DUAL op: it joins the region feeding it, but its result is
// post-(fused-)relin -- already across an M boundary -- so it does NOT propagate
// connectivity and opens a fresh region.
//
// A region is a connected component of the pointwise subgraph (union-find over
// pointwise-producer edges only). Regions come out ordered by smallest member
// op_index and renumbered, so the partition is deterministic. At proof time a region
// expands to one box per prime (Fig. 2), exactly as a per-op mark expands to one
// topology_key per limb.
//
// op_is_region_member_kind takes a SIDECAR op_kind, not an MLIR name, and the
// difference matters at plan level: a mulcc inside a region is proved BY the region
// board, while its fused key-switch is proved separately per factor as an ordinary
// per-op proof -- yet inherits the mulcc's region assignment on its marks, so anything
// keying on that assignment alone misfiles the relin.
//
// layer_depth is best-effort.

#ifndef VFHE_LAYER_PARTITION_H
#define VFHE_LAYER_PARTITION_H

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vfhe {

enum class OpRole {
  Pointwise,
  Tensor,
  Boundary,
  NonMember,
};

inline OpRole classify_op(const std::string &op_name) {
  if (op_name == "ckks.addcc" || op_name == "ckks.addcp" ||
      op_name == "ckks.mulcp" || op_name == "ckks.negatec" ||
      op_name == "ckks.upscalec" || op_name == "ckks.copyc")
    return OpRole::Pointwise;
  if (op_name == "ckks.mulcc")
    return OpRole::Tensor;
  if (op_name == "ckks.rotatec" || op_name == "ckks.rescalec" ||
      op_name == "ckks.modswitchc" || op_name == "ckks.bootstrapc")
    return OpRole::Boundary;
  return OpRole::NonMember;
}

inline bool op_is_region_member_kind(const std::string &k) {
  return k == "add" || k == "mul" || k == "mulcp" || k == "addcp" ||
         k == "negate";
}

inline bool op_role_is_member(OpRole r) {
  return r == OpRole::Pointwise || r == OpRole::Tensor;
}

struct OpNode {
  std::uint32_t op_index = 0;
  OpRole role = OpRole::NonMember;
  std::uint32_t mod_count = 0;
  std::vector<std::uint32_t> ct_producer_ops;
  std::uint32_t num_ct_operands = 0;
  bool is_returned = false;
};

struct Region {
  std::uint32_t region_id = 0;
  std::uint32_t layer_depth = 0;
  std::uint32_t mod_count = 0;
  std::vector<std::uint32_t> members;
  std::vector<std::int64_t> input_src_ops;
  std::vector<std::uint32_t> output_ops;
};

namespace detail {
struct DSU {
  std::vector<std::uint32_t> parent;
  explicit DSU(std::size_t n) : parent(n) {
    for (std::size_t i = 0; i < n; ++i) parent[i] = static_cast<std::uint32_t>(i);
  }
  std::uint32_t find(std::uint32_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  }
  void unite(std::uint32_t a, std::uint32_t b) {
    a = find(a);
    b = find(b);
    if (a != b) parent[a] = b;
  }
};
}

inline std::vector<Region> build_regions(const std::vector<OpNode> &nodes) {
  std::vector<Region> out;
  const std::size_t n = nodes.size();
  if (n == 0) return out;

  std::unordered_map<std::uint32_t, std::uint32_t> pos;
  pos.reserve(n * 2);
  for (std::uint32_t i = 0; i < n; ++i) pos[nodes[i].op_index] = i;

  auto role_of = [&](std::uint32_t op_index, OpRole &r) -> bool {
    auto it = pos.find(op_index);
    if (it == pos.end()) return false;
    r = nodes[it->second].role;
    return true;
  };

  detail::DSU dsu(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    if (!op_role_is_member(nodes[i].role)) continue;
    for (std::uint32_t p : nodes[i].ct_producer_ops) {
      OpRole pr;
      if (!role_of(p, pr)) continue;
      if (pr == OpRole::Pointwise) dsu.unite(i, pos[p]);
    }
  }

  std::vector<std::vector<std::uint32_t>> consumers(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    for (std::uint32_t p : nodes[i].ct_producer_ops) {
      auto it = pos.find(p);
      if (it != pos.end()) consumers[it->second].push_back(i);
    }
  }

  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> by_root;
  for (std::uint32_t i = 0; i < n; ++i)
    if (op_role_is_member(nodes[i].role)) by_root[dsu.find(i)].push_back(i);

  auto root_of = [&](std::uint32_t node_pos) { return dsu.find(node_pos); };

  for (auto &kv : by_root) {
    const std::uint32_t root = kv.first;
    auto &mem_pos = kv.second;

    Region reg;
    reg.mod_count = 0;
    for (std::uint32_t mp : mem_pos) {
      reg.members.push_back(nodes[mp].op_index);
      if (nodes[mp].mod_count) reg.mod_count = nodes[mp].mod_count;
    }

    std::vector<std::int64_t> inputs;
    auto push_uniq = [&](std::int64_t v) {
      for (std::int64_t e : inputs)
        if (e == v) return;
      inputs.push_back(v);
    };
    for (std::uint32_t mp : mem_pos) {
      std::uint32_t external =
          nodes[mp].num_ct_operands >
                  static_cast<std::uint32_t>(nodes[mp].ct_producer_ops.size())
              ? nodes[mp].num_ct_operands -
                    static_cast<std::uint32_t>(nodes[mp].ct_producer_ops.size())
              : 0;
      if (external) push_uniq(-1);
      for (std::uint32_t p : nodes[mp].ct_producer_ops) {
        auto it = pos.find(p);
        bool same_region_pointwise =
            it != pos.end() && nodes[it->second].role == OpRole::Pointwise &&
            root_of(it->second) == root;
        if (!same_region_pointwise) push_uniq(static_cast<std::int64_t>(p));
      }
    }
    reg.input_src_ops = std::move(inputs);

    for (std::uint32_t mp : mem_pos) {
      bool leaves = nodes[mp].is_returned;
      if (!leaves) {
        for (std::uint32_t c : consumers[mp]) {
          bool same_region_member =
              op_role_is_member(nodes[c].role) && root_of(c) == root;
          if (!same_region_member) {
            leaves = true;
            break;
          }
        }
      }
      if (leaves) reg.output_ops.push_back(nodes[mp].op_index);
    }

    out.push_back(std::move(reg));
  }

  auto min_member = [](const Region &r) {
    std::uint32_t m = UINT32_MAX;
    for (std::uint32_t x : r.members) m = x < m ? x : m;
    return m;
  };
  std::sort(out.begin(), out.end(), [&](const Region &a, const Region &b) {
    return min_member(a) < min_member(b);
  });

  std::unordered_map<std::uint32_t, std::uint32_t> producer_to_region;
  for (std::uint32_t rid = 0; rid < out.size(); ++rid) {
    out[rid].region_id = rid;
    for (std::uint32_t m : out[rid].members) producer_to_region[m] = rid;
  }
  auto node_at = [&](std::uint32_t op_index) -> const OpNode * {
    auto it = pos.find(op_index);
    return it == pos.end() ? nullptr : &nodes[it->second];
  };
  for (std::uint32_t rid = 0; rid < out.size(); ++rid) {
    std::uint32_t depth = 0;
    for (std::int64_t src : out[rid].input_src_ops) {
      if (src < 0) continue;
      const OpNode *bnode = node_at(static_cast<std::uint32_t>(src));
      std::uint32_t feeder_depth = 0;
      if (bnode) {
        for (std::uint32_t bp : bnode->ct_producer_ops) {
          auto fit = producer_to_region.find(bp);
          if (fit != producer_to_region.end() && fit->second < rid)
            feeder_depth = std::max(feeder_depth, out[fit->second].layer_depth + 1);
        }
      }
      depth = std::max(depth, feeder_depth);
    }
    out[rid].layer_depth = depth;
  }

  return out;
}

}

#endif
