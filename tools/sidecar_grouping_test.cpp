// sidecar_grouping_test — the SHAPE-GROUPING fields' round trip through the sidecar.
//
// BuildVFHERegions may fold several region shapes onto one concatenated CRS board.
// Three facts then have to reach the prover, and none of them can be reconstructed
// at the far end: the WHOLE board (rgn_gspec -- the traces a runtime accumulates
// cover one segment only), how long it is (rgn_bm) and where this instance sits
// (rgn_off). This pins that they survive write -> read, and -- just as important --
// that a sidecar written BEFORE grouping existed still reads as a sane ungrouped
// board rather than a malformed one.
#include "vfhe/SidecarPlan.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

static int failures = 0;
static void check(bool ok, const char *what) {
  std::printf("[%s]  %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++failures;
}

int main(int argc, char **argv) {
  const std::string dir = argc > 1 ? argv[1] : ".";
  const std::string path = dir + "/sidecar_grouping_test.json";

  // Two shapes sharing one 4-member board: shape A at offset 0, shape B at offset 2.
  // This is the compiler's actual output for the two orderings of a mulcp/addcp
  // pair (tests/mlir/vFHE/Transform/BuildVFHERegionsGrouping.mlir).
  const std::string kSpec = "mulcp-addcp:0-addcp-mulcp:2";
  {
    vfhe::SidecarPlan plan;
    for (int i = 0; i < 4; ++i) {
      vfhe::TraceEntry e{};
      e.op_index = static_cast<std::uint32_t>(10 + i);
      e.op_kind = (i % 2 == 0) ? "mulcp" : "addcp";
      e.topology_key = "PMUL_LIMB_0_Q14_28";
      e.mod_count = 5;
      e.region_id = i < 2 ? 0 : 1;             // two region INSTANCES
      e.region_crs_id = "region_deadbeefcafe";  // ...sharing ONE key
      e.region_member_index = i;                // ABSOLUTE board position
      e.region_member_count = 2;                // REAL members of this instance
      e.region_member_src = (i == 1) ? "0" : (i == 3 ? "2" : "");
      e.region_group_spec = kSpec;
      e.region_board_members = 4;
      e.region_seg_offset = i < 2 ? 0 : 2;
      plan.entries.push_back(std::move(e));
    }
    check(vfhe::write_sidecar(path, plan), "grouped sidecar writes");

    vfhe::SidecarPlan back;
    check(vfhe::read_sidecar(path, back), "grouped sidecar reads back");
    check(back.entries.size() == 4, "all four entries survive");

    bool spec_ok = true, geom_ok = true, src_ok = true;
    for (std::size_t i = 0; i < back.entries.size() && i < 4; ++i) {
      const auto &e = back.entries[i];
      spec_ok &= e.region_group_spec == kSpec;
      geom_ok &= e.region_board_members == 4 && e.region_member_count == 2 &&
                 e.region_member_index == static_cast<std::int32_t>(i) &&
                 e.region_seg_offset == (i < 2 ? 0 : 2);
      src_ok &= e.region_member_src ==
                std::string(i == 1 ? "0" : (i == 3 ? "2" : ""));
    }
    check(spec_ok, "the whole board (_K_ token) survives on EVERY member");
    check(geom_ok, "absolute member index, board size and segment offset survive");
    check(src_ok,
          "segment B's internal source stays ABSOLUTE (\"2\", not rebased to 0)");

    // The board string is what the crs_id hashes, so it must be reproducible
    // byte-for-byte -- an escaped or truncated round trip would name another key.
    check(back.entries[3].region_group_spec.size() == kSpec.size(),
          "no escaping or truncation: the _K_ token is byte-identical");
  }

  // A PRE-GROUPING sidecar has none of the three keys. It must read as an ungrouped
  // board -- this region, starting at 0 -- because that is what it is. Reading
  // board_members as 0 would make the prover size a zero-length board and drop
  // every proof on the floor.
  {
    vfhe::SidecarPlan plan;
    vfhe::TraceEntry e{};
    e.op_index = 7;
    e.op_kind = "add";
    e.topology_key = "ADD_LIMB_0_Q14_28";
    e.mod_count = 3;
    e.region_id = 2;
    e.region_crs_id = "region_legacy00000000";
    e.region_member_index = 1;
    e.region_member_count = 3;
    e.region_member_src = "0";
    plan.entries.push_back(std::move(e));
    const std::string lpath = dir + "/sidecar_grouping_legacy.json";
    check(vfhe::write_sidecar(lpath, plan), "legacy-shaped sidecar writes");

    // Strip the grouping keys, exactly as a sidecar emitted before this feature.
    std::string s;
    { std::ifstream in(lpath); s.assign(std::istreambuf_iterator<char>(in),
                                        std::istreambuf_iterator<char>()); }
    for (const char *k : {"\"rgn_gspec\": \"\", ", "\"rgn_bm\": 0, ",
                          "\"rgn_off\": 0, "}) {
      const std::size_t p = s.find(k);
      if (p != std::string::npos) s.erase(p, std::strlen(k));
    }
    check(s.find("rgn_gspec") == std::string::npos &&
              s.find("rgn_bm") == std::string::npos &&
              s.find("rgn_off") == std::string::npos,
          "  (grouping keys stripped to simulate a pre-grouping sidecar)");
    { std::ofstream out(lpath); out << s; }

    vfhe::SidecarPlan back;
    check(vfhe::read_sidecar(lpath, back) && back.entries.size() == 1,
          "pre-grouping sidecar still parses");
    const auto &b = back.entries[0];
    check(b.region_board_members == b.region_member_count,
          "legacy fallback: board_members defaults to the region's own length");
    check(b.region_seg_offset == 0, "legacy fallback: segment offset is 0");
    check(b.region_group_spec.empty(),
          "legacy fallback: no group spec -- the consumer rebuilds it from members");
    check(b.region_member_index == 1 && b.region_member_src == "0",
          "legacy fallback: the pre-existing region fields are untouched");
  }

  std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
