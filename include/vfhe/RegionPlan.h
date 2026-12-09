// Output of the vFHE region-builder pass: the pointwise op-DAG partitioned into
// maximal regions (Atapoor §3.1 C_k), distinct region SHAPES ranked by reuse and
// admitted as dedicated keys, with anything not admitted folded into one universal
// superset board whose unused paths are zero-fed. T
#ifndef VFHE_REGION_PLAN_H
#define VFHE_REGION_PLAN_H

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace vfhe {

struct RegionKey {
  std::string crs_id;
  std::string kind;
  std::vector<std::string> member_op_kinds;
  std::uint32_t multiplicity = 0;
  std::uint32_t num_shapes = 1;
  std::uint32_t num_members = 0;
  std::uint32_t mod_count = 0;
  bool q0_big = false;
  std::uint64_t total_constraints = 0;
  std::uint64_t predicted_bytes = 0;
};

struct RegionAssignment {
  std::uint32_t op_index = 0;
  std::string crs_id;
};

struct RegionPlan {
  std::uint64_t admitted_footprint_bytes = 0;
  std::uint32_t num_regions = 0;
  std::uint32_t num_distinct_shapes = 0;
  std::uint32_t num_admitted_shapes = 0;
  std::uint32_t num_ops_region = 0;
  std::uint32_t num_ops_universal = 0;
  std::uint32_t group_count = 0;
  std::uint64_t group_waste_bytes = 0;
  std::uint64_t group_resident_bytes = 0;
  std::uint64_t group_resident_bytes_ungrouped = 0;
  double group_theta = 0.0;
  std::string group_reason;
  std::vector<RegionKey> keys;
  std::vector<RegionAssignment> assignments;
};

inline void write_region_plan(const std::string &path, const RegionPlan &p) {
  std::ofstream o(path);
  if (!o) return;
  auto arr_str = [&](const std::vector<std::string> &v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (i) s += ", ";
      s += "\"" + v[i] + "\"";
    }
    return s + "]";
  };
  o << "{\n";
  o << "  \"gadget_version\": 1,\n";
  o << "  \"admitted_footprint_bytes\": " << p.admitted_footprint_bytes << ",\n";
  o << "  \"num_regions\": " << p.num_regions << ",\n";
  o << "  \"num_distinct_shapes\": " << p.num_distinct_shapes << ",\n";
  o << "  \"num_admitted_shapes\": " << p.num_admitted_shapes << ",\n";
  o << "  \"num_ops_region\": " << p.num_ops_region << ",\n";
  o << "  \"num_ops_universal\": " << p.num_ops_universal << ",\n";
  o << "  \"group_count\": " << p.group_count << ",\n";
  o << "  \"group_waste_bytes\": " << p.group_waste_bytes << ",\n";
  o << "  \"group_resident_bytes\": " << p.group_resident_bytes << ",\n";
  o << "  \"group_resident_bytes_ungrouped\": "
    << p.group_resident_bytes_ungrouped << ",\n";
  o << "  \"group_theta\": " << p.group_theta << ",\n";
  o << "  \"group_reason\": \"" << p.group_reason << "\",\n";
  o << "  \"keys\": [\n";
  for (std::size_t i = 0; i < p.keys.size(); ++i) {
    const RegionKey &k = p.keys[i];
    o << "    {\n";
    o << "      \"crs_id\": \"" << k.crs_id << "\",\n";
    o << "      \"kind\": \"" << k.kind << "\",\n";
    o << "      \"member_op_kinds\": " << arr_str(k.member_op_kinds) << ",\n";
    o << "      \"multiplicity\": " << k.multiplicity << ",\n";
    o << "      \"num_shapes\": " << k.num_shapes << ",\n";
    o << "      \"num_members\": " << k.num_members << ",\n";
    o << "      \"mod_count\": " << k.mod_count << ",\n";
    o << "      \"q0_big\": " << (k.q0_big ? "true" : "false") << ",\n";
    o << "      \"total_constraints\": " << k.total_constraints << ",\n";
    o << "      \"predicted_bytes\": " << k.predicted_bytes << "\n";
    o << "    }" << (i + 1 < p.keys.size() ? "," : "") << "\n";
  }
  o << "  ],\n";
  o << "  \"assignments\": [\n";
  for (std::size_t i = 0; i < p.assignments.size(); ++i) {
    o << "    {\"op_index\": " << p.assignments[i].op_index << ", \"crs_id\": \""
      << p.assignments[i].crs_id << "\"}"
      << (i + 1 < p.assignments.size() ? "," : "") << "\n";
  }
  o << "  ]\n";
  o << "}\n";
}

}

#endif
