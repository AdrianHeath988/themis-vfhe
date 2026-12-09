
#ifndef VFHE_SIDECAR_PLAN_H
#define VFHE_SIDECAR_PLAN_H

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "vfhe/LayerPartition.h"

namespace vfhe {

struct TraceEntry {
  std::uint32_t op_index;
  std::uint32_t limb_index;
  std::string op_kind;
  std::string topology_key;
  std::uint64_t trace_buffer_bytes;
  std::uint32_t mod_count = 0;
  std::int64_t next_reuse = -1;
  std::int64_t region_id = -1;
  std::string region_crs_id;
  std::int32_t region_member_index = -1;
  std::int32_t region_member_count = 0;
  std::string region_group_spec;
  std::int32_t region_board_members = 0;
  std::int32_t region_seg_offset = 0;
  std::string region_member_src;
  std::uint32_t maint_cap = 0;
  std::string maint_crs_id;
};

struct ChainEdge {
  std::uint32_t producer_op_index;
  std::uint32_t consumer_op_index;
  std::uint32_t consumer_operand;
  std::uint32_t limb_count;
  // WHICH COMPONENT OF THE PRODUCER this operand carries. -1 means "the same
  // component index the consumer's port names", which is every edge that existed
  // before this field and every ordinary op: an operand is a WHOLE ciphertext, so
  // `in0.k` matching `out.k` is right.
  //
  // A key-switch is not that shape. It consumes ONE component of its producer --
  // c1 for a rotation, c2 for a relin, and component 0 when the producer is a
  // mod-down -- so the component is a fact about THIS hand-off, not about either
  // board. It cannot live in the port name: the port map is per-key, and one
  // multi-P key-switch key serves dispatches whose producers differ (measured:
  // at L=7, seven fed by a mod-down's comp 0 and three by a rescale's comp 1).
  // Same reason a level-dependent port name cannot live in the map either.
  std::int32_t producer_component = -1;
  // WHICH COMPONENT OF THE CONSUMER this edge binds. -1 = every component the
  // consumer's port names (the whole-ciphertext hand-off above). A value can be
  // ASSEMBLED from two producers -- ModUp's output is (c0 + ks0, ks1): its c0 comes
  // from an add and its c1 from a key-switch -- and a key-switch's additive input is
  // (c0, 0), whose second component is a structural zero no proof produces. One edge
  // per consumer component lets each come from where it actually comes from, and
  // leaves a component NO edge names as an unbound input (`x<op>:<slot>.<c>`), which
  // is then an endpoint the client must pin (a structural zero is pinned as zero).
  std::int32_t consumer_component = -1;
  // WHICH OUTPUT PORT FAMILY of the producer carries the value. Empty = its `out`
  // ports (net `v<op>`). "t" = its `t` ports (net `t<op>`): the degree-2 tensor a
  // MUL board publishes for the relinearization that consumes it. "qp" = its `qp`
  // ports (net `w<op>`): the LAZY QP-basis key-switch value a BSGS rotation hands
  // the inner sum / giant-step accumulate, which is a different quantity from the
  // same key-switch's Q-basis `out` and must not share a net with it.
  std::string producer_role;
};

struct SidecarPlan {
  std::vector<TraceEntry> entries;
  std::vector<ChainEdge> chain_edges;
  std::vector<Region> regions;
  std::unordered_map<std::uint32_t, std::vector<std::size_t>> by_op_index;

  void rebuild_index() {
    by_op_index.clear();
    for (std::size_t i = 0; i < entries.size(); ++i) {
      by_op_index[entries[i].op_index].push_back(i);
    }
  }
  std::vector<const TraceEntry *> find_all(std::uint32_t op_index) const {
    std::vector<const TraceEntry *> out;
    auto it = by_op_index.find(op_index);
    if (it == by_op_index.end()) return out;
    out.reserve(it->second.size());
    for (auto idx : it->second) out.push_back(&entries[idx]);
    return out;
  }
};

inline std::string escape_json(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c;
    }
  }
  return out;
}

inline bool write_sidecar(const std::string &path, const SidecarPlan &plan) {
  std::ofstream of(path);
  if (!of) return false;
  of << "{\n  \"entries\": [\n";
  for (std::size_t i = 0; i < plan.entries.size(); ++i) {
    const auto &e = plan.entries[i];
    of << "    {\"op_index\": " << e.op_index
       << ", \"limb_index\": " << e.limb_index
       << ", \"op_kind\": \"" << escape_json(e.op_kind)
       << "\", \"topology_key\": \"" << escape_json(e.topology_key)
       << "\", \"trace_buffer_bytes\": " << e.trace_buffer_bytes
       << ", \"mod_count\": " << e.mod_count
       << ", \"next_reuse\": " << e.next_reuse
       << ", \"rgn_id\": " << e.region_id
       << ", \"rgn_crs_id\": \"" << escape_json(e.region_crs_id)
       << "\", \"rgn_mi\": " << e.region_member_index
       << ", \"rgn_mc\": " << e.region_member_count
       << ", \"rgn_src\": \"" << escape_json(e.region_member_src) << "\""
       << ", \"rgn_gspec\": \"" << escape_json(e.region_group_spec) << "\""
       << ", \"rgn_bm\": " << e.region_board_members
       << ", \"rgn_off\": " << e.region_seg_offset
       << ", \"mnt_cap\": " << e.maint_cap
       << ", \"mnt_crs_id\": \"" << escape_json(e.maint_crs_id) << "\"}";
    if (i + 1 < plan.entries.size()) of << ",";
    of << "\n";
  }
  of << "  ],\n  \"chain_edges\": [\n";
  for (std::size_t i = 0; i < plan.chain_edges.size(); ++i) {
    const auto &c = plan.chain_edges[i];
    of << "    {\"producer_op_index\": " << c.producer_op_index
       << ", \"consumer_op_index\": " << c.consumer_op_index
       << ", \"consumer_operand\": " << c.consumer_operand
       << ", \"limb_count\": " << c.limb_count
       << ", \"producer_component\": " << c.producer_component
       << ", \"consumer_component\": " << c.consumer_component
       << ", \"producer_role\": \"" << escape_json(c.producer_role) << "\"}";
    if (i + 1 < plan.chain_edges.size()) of << ",";
    of << "\n";
  }
  of << "  ],\n  \"regions\": [\n";
  auto write_u32_array = [&](const std::vector<std::uint32_t> &v) {
    of << "[";
    for (std::size_t j = 0; j < v.size(); ++j) {
      of << v[j];
      if (j + 1 < v.size()) of << ", ";
    }
    of << "]";
  };
  auto write_i64_array = [&](const std::vector<std::int64_t> &v) {
    of << "[";
    for (std::size_t j = 0; j < v.size(); ++j) {
      of << v[j];
      if (j + 1 < v.size()) of << ", ";
    }
    of << "]";
  };
  for (std::size_t i = 0; i < plan.regions.size(); ++i) {
    const auto &r = plan.regions[i];
    of << "    {\"region_id\": " << r.region_id
       << ", \"layer_depth\": " << r.layer_depth
       << ", \"mod_count\": " << r.mod_count << ", \"members\": ";
    write_u32_array(r.members);
    of << ", \"input_src_ops\": ";
    write_i64_array(r.input_src_ops);
    of << ", \"output_ops\": ";
    write_u32_array(r.output_ops);
    of << "}";
    if (i + 1 < plan.regions.size()) of << ",";
    of << "\n";
  }
  of << "  ]\n}\n";
  return static_cast<bool>(of);
}

inline bool read_sidecar(const std::string &path, SidecarPlan &plan) {
  std::ifstream in(path);
  if (!in) return false;
  std::stringstream ss;
  ss << in.rdbuf();
  std::string s = ss.str();
  plan.entries.clear();
  std::size_t pos = 0;
  while ((pos = s.find('{', pos)) != std::string::npos) {
    std::size_t end = s.find('}', pos);
    if (end == std::string::npos) break;
    std::string obj = s.substr(pos, end - pos);
    pos = end + 1;
    if (obj.find("producer_op_index") != std::string::npos) continue;
    if (obj.find("region_id") != std::string::npos) continue;
    if (obj.find("op_index") == std::string::npos) continue;
    TraceEntry e{};
    auto get_uint = [&](const char *k, std::uint64_t &out) {
      auto p = obj.find(k);
      if (p == std::string::npos) return false;
      p = obj.find(':', p);
      if (p == std::string::npos) return false;
      ++p;
      out = std::strtoull(obj.c_str() + p, nullptr, 10);
      return true;
    };
    auto get_str = [&](const char *k, std::string &out) {
      auto p = obj.find(k);
      if (p == std::string::npos) return false;
      p = obj.find(':', p);
      if (p == std::string::npos) return false;
      p = obj.find('"', p);
      if (p == std::string::npos) return false;
      auto q = obj.find('"', p + 1);
      if (q == std::string::npos) return false;
      out = obj.substr(p + 1, q - p - 1);
      return true;
    };
    std::uint64_t tmp = 0;
    if (!get_uint("op_index", tmp)) continue;
    e.op_index = static_cast<std::uint32_t>(tmp);
    if (!get_uint("limb_index", tmp)) continue;
    e.limb_index = static_cast<std::uint32_t>(tmp);
    if (!get_str("op_kind", e.op_kind)) continue;
    if (!get_str("topology_key", e.topology_key)) continue;
    if (!get_uint("trace_buffer_bytes", e.trace_buffer_bytes)) continue;
    std::uint64_t mc = 0;
    if (get_uint("mod_count", mc)) e.mod_count = static_cast<std::uint32_t>(mc);
    {
      auto p = obj.find("next_reuse");
      if (p != std::string::npos && (p = obj.find(':', p)) != std::string::npos)
        e.next_reuse = std::strtoll(obj.c_str() + p + 1, nullptr, 10);
    }
    auto get_i64 = [&](const char *k, std::int64_t &out) {
      std::size_t p = obj.find(std::string("\"") + k + "\"");
      if (p == std::string::npos) return false;
      p = obj.find(':', p);
      if (p == std::string::npos) return false;
      out = std::strtoll(obj.c_str() + p + 1, nullptr, 10);
      return true;
    };
    get_i64("rgn_id", e.region_id);
    get_str("rgn_crs_id", e.region_crs_id);
    std::int64_t rmi = -1;
    if (get_i64("rgn_mi", rmi))
      e.region_member_index = static_cast<std::int32_t>(rmi);
    std::uint64_t rmc = 0;
    if (get_uint("rgn_mc", rmc))
      e.region_member_count = static_cast<std::int32_t>(rmc);
    get_str("rgn_src", e.region_member_src);
    get_str("rgn_gspec", e.region_group_spec);
    std::uint64_t rbm = 0;
    if (get_uint("rgn_bm", rbm))
      e.region_board_members = static_cast<std::int32_t>(rbm);
    if (e.region_board_members <= 0)
      e.region_board_members = e.region_member_count;
    std::uint64_t roff = 0;
    if (get_uint("rgn_off", roff))
      e.region_seg_offset = static_cast<std::int32_t>(roff);
    std::uint64_t mcap = 0;
    if (get_uint("mnt_cap", mcap)) e.maint_cap = static_cast<std::uint32_t>(mcap);
    get_str("mnt_crs_id", e.maint_crs_id);
    plan.entries.push_back(std::move(e));
  }
  plan.chain_edges.clear();
  std::size_t cpos = 0;
  while ((cpos = s.find("\"producer_op_index\"", cpos)) != std::string::npos) {
    std::size_t beg = s.rfind('{', cpos);
    std::size_t end = s.find('}', cpos);
    if (beg == std::string::npos || end == std::string::npos) break;
    std::string obj = s.substr(beg, end - beg + 1);
    cpos = end + 1;
    auto get_uint = [&](const char *k, std::uint64_t &out) {
      auto p = obj.find(k);
      if (p == std::string::npos) return false;
      p = obj.find(':', p);
      if (p == std::string::npos) return false;
      out = std::strtoull(obj.c_str() + p + 1, nullptr, 10);
      return true;
    };
    ChainEdge c{};
    std::uint64_t tmp = 0;
    if (!get_uint("producer_op_index", tmp)) continue;
    c.producer_op_index = static_cast<std::uint32_t>(tmp);
    if (!get_uint("consumer_op_index", tmp)) continue;
    c.consumer_op_index = static_cast<std::uint32_t>(tmp);
    if (get_uint("consumer_operand", tmp))
      c.consumer_operand = static_cast<std::uint32_t>(tmp);
    if (get_uint("limb_count", tmp))
      c.limb_count = static_cast<std::uint32_t>(tmp);
    // Signed, and ABSENT MEANS -1: a sidecar written before this field carries
    // ordinary whole-ciphertext edges, which is exactly what -1 selects. Read with
    // strtoll rather than get_uint so the negative sentinel survives the round trip.
    if (auto p = obj.find("producer_component"); p != std::string::npos) {
      p = obj.find(':', p);
      if (p != std::string::npos)
        c.producer_component =
            static_cast<std::int32_t>(std::strtoll(obj.c_str() + p + 1, nullptr, 10));
    }
    if (auto p = obj.find("consumer_component"); p != std::string::npos) {
      p = obj.find(':', p);
      if (p != std::string::npos)
        c.consumer_component =
            static_cast<std::int32_t>(std::strtoll(obj.c_str() + p + 1, nullptr, 10));
    }
    if (auto p = obj.find("\"producer_role\""); p != std::string::npos) {
      p = obj.find(':', p);
      const std::size_t q1 = p == std::string::npos ? p : obj.find('"', p);
      const std::size_t q2 = q1 == std::string::npos ? q1 : obj.find('"', q1 + 1);
      if (q2 != std::string::npos) c.producer_role = obj.substr(q1 + 1, q2 - q1 - 1);
    }
    plan.chain_edges.push_back(c);
  }
  plan.regions.clear();
  std::size_t rpos = 0;
  while ((rpos = s.find("\"region_id\"", rpos)) != std::string::npos) {
    std::size_t beg = s.rfind('{', rpos);
    std::size_t end = s.find('}', rpos);
    if (beg == std::string::npos || end == std::string::npos) break;
    std::string obj = s.substr(beg, end - beg + 1);
    rpos = end + 1;
    auto get_uint = [&](const char *k, std::uint64_t &out) {
      auto p = obj.find(k);
      if (p == std::string::npos) return false;
      p = obj.find(':', p);
      if (p == std::string::npos) return false;
      out = std::strtoull(obj.c_str() + p + 1, nullptr, 10);
      return true;
    };
    auto get_i64_array = [&](const char *k, std::vector<std::int64_t> &out) {
      out.clear();
      auto p = obj.find(k);
      if (p == std::string::npos) return;
      auto lb = obj.find('[', p);
      auto rb = obj.find(']', lb == std::string::npos ? p : lb);
      if (lb == std::string::npos || rb == std::string::npos) return;
      const char *cur = obj.c_str() + lb + 1;
      const char *stop = obj.c_str() + rb;
      while (cur < stop) {
        while (cur < stop && (*cur == ' ' || *cur == ',')) ++cur;
        if (cur >= stop || (*cur != '-' && (*cur < '0' || *cur > '9'))) break;
        char *nxt = nullptr;
        long long v = std::strtoll(cur, &nxt, 10);
        if (nxt == cur) break;
        out.push_back(static_cast<std::int64_t>(v));
        cur = nxt;
      }
    };
    Region r{};
    std::uint64_t tmp = 0;
    if (!get_uint("region_id", tmp)) continue;
    r.region_id = static_cast<std::uint32_t>(tmp);
    if (get_uint("layer_depth", tmp)) r.layer_depth = static_cast<std::uint32_t>(tmp);
    if (get_uint("mod_count", tmp)) r.mod_count = static_cast<std::uint32_t>(tmp);
    std::vector<std::int64_t> tmp_arr;
    get_i64_array("members", tmp_arr);
    for (std::int64_t v : tmp_arr)
      r.members.push_back(static_cast<std::uint32_t>(v));
    get_i64_array("input_src_ops", r.input_src_ops);
    get_i64_array("output_ops", tmp_arr);
    for (std::int64_t v : tmp_arr)
      r.output_ops.push_back(static_cast<std::uint32_t>(v));
    plan.regions.push_back(std::move(r));
  }
  plan.rebuild_index();
  return true;
}

}

#endif
