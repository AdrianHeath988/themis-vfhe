// Isolated unit test for pbgen::gen_board_region's intra-region wire aliasing.
//
// A region board concatenates its members' sub-boards. Historically each member got
// FRESH variables, so a producer's result and its consumer's operand were two
// independent public inputs with no constraint between them: the board proved "these
// k ops are each individually valid", not "these k ops compose". Declaring the
// intra-region source map makes the consumer's operand BE the producer's result
// variables, so composition holds structurally.
//
// What this checks:
//   1. Aliasing removes exactly ctSize*N variables (and the same count of statement
//      entries) per internal edge, and leaves the constraint count untouched — hence
//      the LPCP query length (4 + N_w + N_g - n) is unchanged and the CRS does not
//      grow.
//   2. The aliased board is satisfied by an honest witness in which the consumer's
//      operand is NEVER written from its own trace (the producer's fill defines it).
//   3. The un-aliased board admits a witness where a member's output and the next
//      member's input DISAGREE; the aliased board cannot even express that.
//   4. An edge-free source map reproduces the historical board exactly (same
//      variable / constraint / input counts), so existing region CRS keys stay valid.
//   5. The topology-key round trip: parse_region_spec recovers the member kinds and
//      the source map from the "_K_" token the compiler emits.

#include "vfhe/ChainVerifier.h"
#include "vfhe/ConnectSpec.h"
#include "vfhe/TraceLayout.h"
#include "vfhe/protoboard_generator_Lattigo.h"
#include "vfhe/protoboard_generator_SEAL.h"

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using Fp = Fp_b28_template_pp<LWE::B28FpParamsBase12>;
using FieldT = libff::Fr<Fp>;
using vfhe::pbgen::RegionMember;
using vfhe::pbgen::RegionSrcMap;

namespace {

int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

struct Counts {
  std::size_t vars, inputs, constraints;
};

template <typename Board>
Counts counts_of(const libsnark::protoboard<FieldT> &pb) {
  return {pb.num_variables(), pb.num_inputs(),
          pb.num_constraints()};
}

// The running example: addcp -> negate -> add -> mulcp -> mul, i.e. the compiler's
// "addcp-negate:0-add:1.x-mulcp:2-mul:3.3". `negate` is in the chain deliberately:
// before it had a board it was a region member with no sub-board, so the wire
// running THROUGH it could not be aliased and the chain broke there.
const std::vector<RegionMember> kMembers = {
    RegionMember::Addcp, RegionMember::Negate, RegionMember::Add,
    RegionMember::Mulcp, RegionMember::Mul};
const RegionSrcMap kEdges = {{-1}, {0}, {1, -1}, {2}, {3, 3}};
const RegionSrcMap kNoEdges = {};

// Fill a board honestly from per-member "traces". `flow` is the region's TRUE
// dataflow, independent of whether the board aliases it: an honest runtime always
// writes the producer's result into the consumer's operand, whichever board it is
// filling. What differs is the write itself — on an aliased board the operand's
// variables were already set by the producer, so we skip it (board.subs[j].src[s]
// >= 0), which is the whole point of aliasing.
template <typename FieldT_>
void fill_honest(libsnark::protoboard<FieldT_> &pb,
                 vfhe::pbgen::RegionBoard<FieldT_> &board, std::size_t N,
                 std::size_t ctSize, std::mt19937_64 &rng,
                 const RegionSrcMap &flow) {
  const std::size_t ctv = ctSize * N;
  auto rnd = [&]() { return FieldT_(static_cast<unsigned long>(rng() % 1000 + 1)); };
  std::vector<std::vector<FieldT_>> result(board.subs.size());

  for (std::size_t j = 0; j < board.subs.size(); ++j) {
    auto &s = board.subs[j];
    auto flow_src = [&](std::size_t slot) -> int {
      return j < flow.size() && slot < flow[j].size() ? flow[j][slot] : -1;
    };
    // Operand values follow the true dataflow: the producer's recorded result when
    // the wire is internal, fresh randomness when it enters from outside.
    auto operand = [&](int src) {
      if (src >= 0) return result[static_cast<std::size_t>(src)];
      std::vector<FieldT_> v(ctv);
      for (auto &x : v) x = rnd();
      return v;
    };
    const std::vector<FieldT_> a = operand(flow_src(0));
    const std::vector<FieldT_> b =
        (s.kind == RegionMember::Add || s.kind == RegionMember::Mul)
            ? operand(flow_src(1))
            : std::vector<FieldT_>();

    if (s.kind == RegionMember::Mul) {
      if (s.src[0] < 0)
        for (std::size_t i = 0; i < N; ++i) {
          pb.val(s.v[0][i]) = a[i];
          pb.val(s.v[1][i]) = a[N + i];
        }
      if (s.src[1] < 0)
        for (std::size_t i = 0; i < N; ++i) {
          pb.val(s.v[2][i]) = b[i];
          pb.val(s.v[3][i]) = b[N + i];
        }
      for (std::size_t i = 0; i < N; ++i) {
        pb.val(s.v[4][i]) = pb.val(s.v[0][i]) * pb.val(s.v[2][i]);
        pb.val(s.v[7][i]) = pb.val(s.v[0][i]) * pb.val(s.v[3][i]);
        pb.val(s.v[8][i]) = pb.val(s.v[1][i]) * pb.val(s.v[2][i]);
        pb.val(s.v[5][i]) = pb.val(s.v[7][i]) + pb.val(s.v[8][i]);
        pb.val(s.v[6][i]) = pb.val(s.v[1][i]) * pb.val(s.v[3][i]);
      }
      result[j].assign(ctv, FieldT_::zero());  // degree 2: never an internal source
      continue;
    }

    if (s.src[0] < 0)
      for (std::size_t i = 0; i < ctv; ++i) pb.val(s.v[0][i]) = a[i];
    std::vector<FieldT_> c(ctv);
    if (s.kind == RegionMember::Negate) {
      for (std::size_t i = 0; i < ctv; ++i) c[i] = -pb.val(s.v[0][i]);
    } else if (s.kind == RegionMember::Add) {
      if (s.src[1] < 0)
        for (std::size_t i = 0; i < ctv; ++i) pb.val(s.v[1][i]) = b[i];
      for (std::size_t i = 0; i < ctv; ++i)
        c[i] = pb.val(s.v[0][i]) + pb.val(s.v[1][i]);
    } else if (s.kind == RegionMember::Mulcp) {
      for (std::size_t i = 0; i < N; ++i) pb.val(s.v[1][i]) = rnd();
      for (std::size_t p = 0; p < ctSize; ++p)
        for (std::size_t i = 0; i < N; ++i)
          c[p * N + i] = pb.val(s.v[0][p * N + i]) * pb.val(s.v[1][i]);
    } else {  // Addcp: plaintext into poly 0 only
      for (std::size_t i = 0; i < N; ++i) pb.val(s.v[1][i]) = rnd();
      for (std::size_t i = 0; i < N; ++i)
        c[i] = pb.val(s.v[0][i]) + pb.val(s.v[1][i]);
      for (std::size_t p = 1; p < ctSize; ++p)
        for (std::size_t i = 0; i < N; ++i)
          c[p * N + i] = pb.val(s.v[0][p * N + i]);
    }
    for (std::size_t i = 0; i < ctv; ++i) pb.val(s.v[2][i]) = c[i];
    result[j] = std::move(c);
  }
}

}  // namespace

int main() {
  Fp::init_public_params();
  const std::size_t N = 8, ctSize = 2, ctv = ctSize * N;
  std::mt19937_64 rng(20260803);

  // ---- 1 & 4. Shape accounting: aliased vs edge-free. --------------------
  libsnark::protoboard<FieldT> pb_plain, pb_alias;
  auto bd_plain =
      vfhe::pbgen::gen_board_region<FieldT>(pb_plain, N, ctSize, kMembers, kNoEdges);
  auto bd_alias =
      vfhe::pbgen::gen_board_region<FieldT>(pb_alias, N, ctSize, kMembers, kEdges);
  const Counts cp = counts_of<decltype(bd_plain)>(pb_plain);
  const Counts ca = counts_of<decltype(bd_alias)>(pb_alias);

  std::cout << "edge-free : vars=" << cp.vars << " inputs=" << cp.inputs
            << " constraints=" << cp.constraints << "\n";
  std::cout << "aliased   : vars=" << ca.vars << " inputs=" << ca.inputs
            << " constraints=" << ca.constraints << "\n";

  // 5 internal edges are declared (1->0, 2->1, 3->2, 4->3 twice); each removes one
  // full ciphertext operand (ctSize*N variables) from BOTH witness and statement.
  const std::size_t kEdgeCount = 5;
  check(cp.vars - ca.vars == kEdgeCount * ctv,
        "aliasing removes ctSize*N variables per internal edge");
  check(cp.inputs - ca.inputs == kEdgeCount * ctv,
        "aliasing removes the same count from the public statement");
  check(cp.constraints == ca.constraints,
        "constraint count unchanged (no equality constraints added)");
  check((cp.vars - cp.inputs) == (ca.vars - ca.inputs),
        "N_w - n unchanged => LPCP query length (and CRS size) unchanged");

  {  // An empty source map must reproduce the historical board bit for bit.
    libsnark::protoboard<FieldT> pb_legacy;
    vfhe::pbgen::gen_board_region<FieldT>(pb_legacy, N, ctSize, kMembers);
    const Counts cl = counts_of<decltype(bd_plain)>(pb_legacy);
    check(cl.vars == cp.vars && cl.inputs == cp.inputs &&
              cl.constraints == cp.constraints,
          "default (absent) source map == explicit all-external map");
  }

  // ---- 2. The aliased board is satisfied by an honest witness. ------------
  fill_honest(pb_alias, bd_alias, N, ctSize, rng, kEdges);
  check(pb_alias.is_satisfied(), "aliased board satisfied by honest witness");

  fill_honest(pb_plain, bd_plain, N, ctSize, rng, kEdges);
  check(pb_plain.is_satisfied(), "edge-free board satisfied by honest witness");

  // ---- 3. The gap the aliasing closes. -----------------------------------
  // On the EDGE-FREE board, corrupt member 1's operand-0 (which is supposed to be
  // member 0's result) and repair member 1's own output so its sub-board still
  // checks. Every member remains internally valid, so the whole board verifies even
  // though the ops no longer compose.
  {
    auto &prod = bd_plain.subs[0];  // addcp, result in v[2]
    auto &cons = bd_plain.subs[1];  // negate, operand 0 in v[0]
    const bool agreed_before =
        pb_plain.val(cons.v[0][0]) == pb_plain.val(prod.v[2][0]);
    for (std::size_t i = 0; i < ctv; ++i) {
      pb_plain.val(cons.v[0][i]) = pb_plain.val(cons.v[0][i]) + FieldT::one();
      pb_plain.val(cons.v[2][i]) = pb_plain.val(cons.v[2][i]) - FieldT::one();
    }
    check(agreed_before, "edge-free board: operand agreed with producer (honest)");
    check(pb_plain.is_satisfied(),
          "edge-free board STILL verifies after breaking the producer->consumer "
          "hand-off (the unsoundness aliasing removes)");
    check(pb_plain.val(cons.v[0][0]) != pb_plain.val(prod.v[2][0]),
          "...and the two values genuinely disagree");
  }
  // On the ALIASED board the same attack is not representable: the consumer's
  // operand and the producer's result are the same variable index.
  check(bd_alias.subs[1].v[0][0].index == bd_alias.subs[0].v[2][0].index,
        "aliased board: consumer operand IS the producer result variable");
  check(bd_alias.subs[4].v[0][0].index == bd_alias.subs[3].v[2][0].index &&
            bd_alias.subs[4].v[1][0].index == bd_alias.subs[3].v[2][N].index,
        "aliased board: tensor operand pair maps onto the producer's two polys");
  check(bd_alias.subs[1].v[0][0].index == bd_alias.subs[0].v[2][0].index &&
            bd_alias.subs[2].v[0][0].index == bd_alias.subs[1].v[2][0].index,
        "aliased board: the chain runs THROUGH negate (in and out both aliased)");

  // A tensor result is degree 2 and must never be aliased into a degree-1 operand.
  {
    libsnark::protoboard<FieldT> pb_bad;
    const std::vector<RegionMember> mem = {RegionMember::Mul, RegionMember::Add};
    auto bd_bad = vfhe::pbgen::gen_board_region<FieldT>(pb_bad, N, ctSize, mem,
                                                        RegionSrcMap{{-1, -1}, {0, -1}});
    check(bd_bad.subs[1].src[0] == -1,
          "a Mul producer is rejected as an internal source (degree-2 result)");
  }
  // Forward / self references are rejected too.
  {
    libsnark::protoboard<FieldT> pb_fwd;
    const std::vector<RegionMember> mem = {RegionMember::Add, RegionMember::Add};
    auto bd_fwd = vfhe::pbgen::gen_board_region<FieldT>(pb_fwd, N, ctSize, mem,
                                                        RegionSrcMap{{1, -1}, {1, -1}});
    check(bd_fwd.subs[0].src[0] == -1 && bd_fwd.subs[1].src[0] == -1,
          "forward and self references are rejected");
  }

  // ---- 5. Topology-key round trip. ---------------------------------------
  {
    const std::string topo =
        "REGION_7d57f9b1_K_addcp-negate:0-add:1.x-mulcp:2-mul:3.3_LIMB_3_Q17_28";
    const vfhe::pbgen::RegionSpec spec = vfhe::pbgen::parse_region_spec(topo);
    check(spec.members == kMembers, "parse_region_spec recovers member kinds");
    // A bare kind carries no ':' payload, so its row is empty; gen_board_region
    // reads a missing slot as external, same as an explicit -1.
    check(spec.srcs == RegionSrcMap({{}, {0}, {1, -1}, {2}, {3, 3}}),
          "parse_region_spec recovers the intra-region source map");
    const vfhe::pbgen::RegionSpec legacy = vfhe::pbgen::parse_region_spec(
        "REGION_deadbeef_K_addcp-negate-add-mulcp-mul_LIMB_0_Q14_28");
    bool all_ext = true;
    for (const auto &row : legacy.srcs)
      for (int s : row) all_ext &= (s < 0);
    check(legacy.members == kMembers && all_ext,
          "a legacy (no ':') key parses to an all-external map");
  }

  // ---- 6. The standalone modswitch board. ---------------------------------
  // Not a region member (a modswitch changes the limb COUNT, and a region key is
  // built per prime slot at one mod_count), so it is checked on its own.
  {
    libsnark::protoboard<FieldT> pb_ms;
    auto ms = vfhe::pbgen::seal::gen_board_modswitch<FieldT>(pb_ms, N, ctSize);
    check(pb_ms.num_variables() == 2 * ctv &&
              pb_ms.num_inputs() == 2 * ctv &&
              pb_ms.num_constraints() == ctv,
          "modswitch board: 2*ctSize*N vars, all public, one constraint per column");

    // Honest: the surviving limb is carried through untouched.
    for (std::size_t i = 0; i < ctv; ++i) {
      const FieldT v(static_cast<unsigned long>(rng() % 1000 + 1));
      pb_ms.val(ms.a[i]) = v;
      pb_ms.val(ms.c[i]) = v;
    }
    check(pb_ms.is_satisfied(), "modswitch board satisfied when a surviving limb is unchanged");

    // A server that alters a surviving limb across the drop must be rejected.
    pb_ms.val(ms.c[0]) = pb_ms.val(ms.c[0]) + FieldT::one();
    check(!pb_ms.is_satisfied(), "modswitch board REJECTS an altered surviving limb");

    // Both backends must build the identical R1CS (the op is backend-invariant).
    libsnark::protoboard<FieldT> pb_lat;
    vfhe::pbgen::lattigo::gen_board_modswitch<FieldT>(pb_lat, N, ctSize);
    check(pb_lat.num_variables() == pb_ms.num_variables() &&
              pb_lat.num_constraints() == pb_ms.num_constraints() &&
              pb_lat.num_inputs() ==
                  pb_ms.num_inputs(),
          "modswitch board identical across the SEAL and Lattigo generators");
  }

  // ---- 7. Modswitch trace-layout agreement. -------------------------------
  // The SEAL backend dumps this trace by hand (SEAL_HEVM::modswitch memcpys
  // ct.data(p)), so the operand's SOURCE stride is its own pre-drop limb count
  // while the DESTINATION stride is the trace's surviving-limb count. Mixing the
  // two is the obvious way to get this wrong and it would fail silently on poly 1
  // only. Reproduce both the dump and the prover's read and check they agree.
  {
    const std::size_t Nring = 4, ctS = 2, mc_in = 5, mc_out = 3;
    // Fake ciphertexts, [limb][coeff] per poly exactly as SEAL's ct.data(p).
    auto mk = [&](std::size_t limbs, std::uint64_t tag) {
      std::vector<std::vector<std::uint64_t>> polys(ctS);
      for (std::size_t p = 0; p < ctS; ++p) {
        polys[p].resize(limbs * Nring);
        for (std::size_t l = 0; l < limbs; ++l)
          for (std::size_t k = 0; k < Nring; ++k)
            polys[p][l * Nring + k] = tag + p * 1000 + l * 10 + k;
      }
      return polys;
    };
    const auto pre = mk(mc_in, 100000);        // operand: 5 limbs
    const auto post = mk(mc_out, 100000);      // result: leading 3 limbs, same values

    const ::vfhe::TraceParams tp{Nring, mc_out, 0};
    const ::vfhe::ModswitchTraceLayout L = ::vfhe::layout_modswitch(tp, ctS);
    std::vector<std::uint64_t> buf(L.total_bytes / sizeof(std::uint64_t), 0);
    // The dump, byte-for-byte as SEAL_HEVM::modswitch performs it.
    const std::size_t per_poly = mc_out * Nring;
    for (std::size_t p = 0; p < ctS; ++p) {
      std::copy(pre[p].begin(), pre[p].begin() + per_poly,
                buf.begin() + p * per_poly);
      std::copy(post[p].begin(), post[p].begin() + per_poly,
                buf.begin() + (L.result_byte_offset / sizeof(std::uint64_t)) +
                    p * per_poly);
    }
    // The read, exactly as prove_modswitch computes it.
    const std::size_t bpp_words = Nring * mc_out;
    bool okA = true, okC = true;
    for (std::size_t limb = 0; limb < mc_out; ++limb) {
      const std::size_t limb_off = limb * Nring;
      for (std::size_t p = 0; p < ctS; ++p) {
        const std::uint64_t *a =
            buf.data() + L.operand_byte_offset / sizeof(std::uint64_t) +
            p * bpp_words + limb_off;
        const std::uint64_t *c =
            buf.data() + L.result_byte_offset / sizeof(std::uint64_t) +
            p * bpp_words + limb_off;
        for (std::size_t k = 0; k < Nring; ++k) {
          okA &= (a[k] == pre[p][limb * Nring + k]);
          okC &= (c[k] == post[p][limb * Nring + k]);
        }
      }
    }
    check(okA, "modswitch trace: prover reads back the operand's SURVIVING limbs");
    check(okC, "modswitch trace: prover reads back the result's limbs");
    check(L.total_bytes == 2 * ctS * mc_out * Nring * sizeof(std::uint64_t),
          "modswitch trace sized at the surviving limb count, not the pre-drop one");
  }

  // ---- 8. add_connect: inter-proof connection ports. ----------------------
  {
    using vfhe::PortDir;
    // Per-op board: in/out are already public; add_connect names the slices.
    // Ports are PER POLYNOMIAL COMPONENT ("in0.1"), which is the only granularity
    // every board can express -- see the add_connect header comment.
    libsnark::protoboard<FieldT> pb_add;
    auto ab = vfhe::pbgen::seal::gen_board_add<FieldT>(pb_add, N, ctSize);
    const vfhe::ConnectSpec sa = vfhe::pbgen::add_connect<FieldT>(pb_add, ab, N);
    check(sa.valid && sa.count(PortDir::In) == 2 * ctSize &&
              sa.count(PortDir::Out) == ctSize,
          "add_connect(add): one in/out port per poly component");
    check(sa.find("in0.0")->offset == 0 && sa.find("in0.0")->length == N &&
              sa.find("in0.1")->offset == N &&
              sa.find("in1.0")->offset == ctv &&
              sa.find("out.0")->offset == 2 * ctv,
          "add_connect(add): component ports match the a|b|c statement layout");

    // Every port must address real statement entries, and the value read through
    // a port must be the value the board holds -- that is the whole contract.
    for (std::size_t i = 0; i < ctv; ++i) {
      pb_add.val(ab.a[i]) = FieldT(static_cast<unsigned long>(i + 1));
      pb_add.val(ab.b[i]) = FieldT(static_cast<unsigned long>(1000 + i));
      pb_add.val(ab.c[i]) = pb_add.val(ab.a[i]) + pb_add.val(ab.b[i]);
    }
    const auto stmt = pb_add.primary_input();
    bool reads_ok = true;
    for (std::size_t p = 0; p < ctSize; ++p) {
      const vfhe::ConnectPort &po = *sa.find("out." + std::to_string(p));
      reads_ok &= po.offset + po.length <= stmt.size() && po.length == N;
      for (std::size_t i = 0; reads_ok && i < po.length; ++i)
        reads_ok &= (stmt[po.offset + i] == pb_add.val(ab.c[p * N + i]));
    }
    check(reads_ok, "add_connect(add): out ports read back the result polys");

    // mul: operands are degree 1, the RESULT is degree 2 (3 polys) and is named
    // "t" -- the intra-op net the fused relin board's input ports also carry.
    libsnark::protoboard<FieldT> pb_mul;
    auto mb = vfhe::pbgen::seal::gen_board_mul<FieldT>(pb_mul, N);
    const vfhe::ConnectSpec sm = vfhe::pbgen::add_connect<FieldT>(pb_mul, mb, N);
    check(sm.valid && sm.count(PortDir::Out) == 3 && sm.find("out.0") == nullptr &&
              sm.find("t.0")->length == N && sm.find("t.2")->length == N,
          "add_connect(mul): result is t.0..t.2 (pre-relin), never named out");
    check(sm.find("t.2")->offset + sm.find("t.2")->length <= sm.primary_input_size,
          "add_connect(mul): tensor ports stay inside the statement (t01/t10 are witness)");

    // modswitch: the M_k boundary where one region's output meets the next input.
    libsnark::protoboard<FieldT> pb_ms;
    auto msb = vfhe::pbgen::seal::gen_board_modswitch<FieldT>(pb_ms, N, ctSize);
    const vfhe::ConnectSpec sms = vfhe::pbgen::add_connect<FieldT>(pb_ms, msb, N);
    check(sms.valid && sms.count(PortDir::In) == ctSize &&
              sms.count(PortDir::Out) == ctSize,
          "add_connect(modswitch): boundary op exposes in0 + out per component");

    // Region: only the EXTERNAL boundary is a port. kEdges declares 5 internal
    // wires, so those operands are aliased and must NOT appear as inputs.
    libsnark::protoboard<FieldT> pb_rg;
    auto rb = vfhe::pbgen::gen_board_region<FieldT>(pb_rg, N, ctSize, kMembers, kEdges);
    const vfhe::ConnectSpec sr = vfhe::pbgen::add_connect<FieldT>(pb_rg, rb, N);
    libsnark::protoboard<FieldT> pb_rg0;
    auto rb0 = vfhe::pbgen::gen_board_region<FieldT>(pb_rg0, N, ctSize, kMembers, kNoEdges);
    const vfhe::ConnectSpec sr0 = vfhe::pbgen::add_connect<FieldT>(pb_rg0, rb0, N);
    check(sr.valid && sr0.valid, "add_connect(region): both variants derive a valid map");
    // 5 aliased wires, each ctSize component ports wide (a Mul operand pair is
    // also 2 arrays), so 10 in-ports disappear.
    check(sr0.count(PortDir::In) - sr.count(PortDir::In) == 5 * ctSize,
          "add_connect(region): the 5 aliased wires are NOT boundary in-ports");
    check(sr.find("m1.in0.0") == nullptr && sr.find("m0.in0.0") != nullptr,
          "add_connect(region): the aliased member's operand port is the one dropped");
    // 4 pointwise members at ctSize polys + the Mul member's degree-2 tensor.
    check(sr.count(PortDir::Out) == 4 * ctSize + 3 &&
              sr.find("m4.t.2") != nullptr && sr.find("m4.out.0") == nullptr,
          "add_connect(region): one out port per member poly, mul's result is t");

    // The layout hash is what binds a key to its port map.
    check(sa.layout_fnv != 0 && sm.layout_fnv != 0 && sa.layout_fnv != sm.layout_fnv,
          "connect layout_fnv is set and distinguishes different boards");
    check(sr.layout_fnv != sr0.layout_fnv,
          "connect layout_fnv distinguishes aliased from edge-free regions");

    // rescale (dropped side): the operand at the dropped limb is the only same-field
    // BOUNDARY; the bit decompositions and the coefficient-form output are advice,
    // ported so the statement is fully accounted for but not chainable by value.
    libsnark::protoboard<FieldT> pb_rd;
    auto rdb = vfhe::pbgen::seal::gen_board_rescale_dropped<FieldT>(
        pb_rd, N, ctSize, FieldT::one(), 4, 13);
    const vfhe::ConnectSpec srd = vfhe::pbgen::add_connect<FieldT>(pb_rd, rdb, N);
    std::size_t rd_boundary_in = 0;
    for (const auto &p : srd.ports)
      if (p.cls == vfhe::PortClass::Boundary && p.dir == PortDir::In)
        ++rd_boundary_in;
    check(srd.valid && rd_boundary_in == ctSize &&
              srd.count(PortDir::Out) == 0,
          "add_connect(rescale_dropped): the dropped limb's operand is bound");
    check(srd.total,
          "add_connect(rescale_dropped): every public wire is accounted for");
    check(srd.count(vfhe::PortClass::Advice) > 0 &&
              srd.count(vfhe::PortClass::Boundary) == ctSize,
          "add_connect(rescale_dropped): the bit regions are declared ADVICE");

    // Serialization is what lands in the CRS .meta.
    const std::string ser = vfhe::connect_serialize(sa);
    check(ser.find("port in0.0 in 0 ") != std::string::npos &&
              ser.find("ports_n 6") != std::string::npos &&
              ser.find("ports_fnv ") != std::string::npos,
          "connect_serialize emits port lines + count + fnv for the .meta");
  }

  // ---- 9. ChainVerifier: net resolution and agreement. --------------------
  {
    using vfhe::PortDir;
    // op7 --(operand 0)--> op8, binding 2 limbs. This is the shape EmitHEVM
    // emits into SidecarPlan::chain_edges from the MLIR def-use graph.
    // consumer_operand is the MLIR operand index: 1 == first data operand == in0.
    std::vector<vfhe::ChainEdge> edges = {{7, 8, 1, 2}};

    // Port CONTENTS, as (lo, hi) pairs per field element -- what ChainVerifier
    // now compares. No digest: the verifier holds the statements, so there is
    // nothing to compress and nothing for an adversary to collide.
    const vfhe::PortValues dA = {11, 0, 22, 0, 33, 0};
    const vfhe::PortValues dB = {11, 0, 22, 0, 34, 0};  // one element differs
    const vfhe::PortValues dNarrow = {11, 0, 22, 0};    // a shorter port

    {  // honest: producer.out == consumer.in0 on both limbs
      vfhe::ChainVerifier cv; cv.load_edges(edges);
      for (std::uint32_t l = 0; l < 2; ++l) {
        cv.observe(7, l, "out.0", PortDir::Out, dA);
        cv.observe(8, l, "in0.0", PortDir::In, dA);
      }
      const auto r = cv.check();
      check(r.ok() && r.checked == 2 && r.matched == 2 && r.unobserved == 0,
            "ChainVerifier: honest hand-off verifies on every bound limb");
      check(r.nets == 2 && r.bound == 2 && r.agreed == 2 && r.dangling == 0,
            "ChainVerifier: the two ports of a limb collapse onto ONE net");
    }
    {  // a server that feeds the consumer something else must be caught
      vfhe::ChainVerifier cv; cv.load_edges(edges);
      cv.observe(7, 0, "out.0", PortDir::Out, dA); cv.observe(8, 0, "in0.0", PortDir::In, dA);
      cv.observe(7, 1, "out.0", PortDir::Out, dA); cv.observe(8, 1, "in0.0", PortDir::In, dB);
      const auto r = cv.check();
      check(!r.ok() && r.mismatched == 1 && r.matched == 1 && r.conflicted == 1,
            "ChainVerifier: a substituted intermediate is REJECTED");
      check(r.failures.size() == 1 && r.failures[0].producer_op == 7 &&
                r.failures[0].consumer_op == 8 && r.failures[0].limb == 1,
            "ChainVerifier: the failure names the exact net and limb");
    }
    {  // silence must not read as success
      vfhe::ChainVerifier cv; cv.load_edges(edges);
      cv.observe(7, 0, "out.0", PortDir::Out, dA);   // consumer never proved
      const auto r = cv.check();
      check(r.checked == 0 && r.unobserved == 2 && r.matched == 0 &&
                r.dangling == 1 && r.agreed == 0,
            "ChainVerifier: an unproved end is UNOBSERVED/dangling, not passing");
    }
    {  // a width change is a mismatch in its own right
      vfhe::ChainVerifier cv; cv.load_edges({{1, 2, 1, 1}});
      cv.observe(1, 0, "out.0", PortDir::Out, dA);
      cv.observe(2, 0, "in0.0", PortDir::In, dNarrow);
      const auto r = cv.check();
      // A PREFIX, not an equality: the reason now carries a verdict suffix saying
      // whether the two members differ in some dispatch axis (a naming bug) or
      // agree on all of them (a real disagreement). Pinning the whole string would
      // make every future diagnostic improvement a test failure, and the thing
      // under test here is the width finding, not the wording after it.
      check(!r.ok() && r.failures[0].reason.rfind("port width differs", 0) == 0,
            "ChainVerifier: differing port widths are rejected");
      // ...and these two share every axis, so the verdict must not blame naming.
      check(r.failures[0].reason.find("same dispatch coordinate") !=
                std::string::npos,
            "ChainVerifier: a same-coordinate conflict is not reported as a "
            "naming bug");
    }

    {  // ...and the other verdict: two members that differ in a SHARING AXIS.
      //
      // This is the shape every key-sharing optimisation produces -- one blueprint
      // key serving several levels, one grouped board serving several shapes -- and
      // it is a NAMING defect (the net name failed to encode an axis its key is
      // shared along), not a server substituting a value. The two used to print
      // identically, which is why the §3c batching bug had to be diagnosed by hand.
      vfhe::ChainVerifier cv; cv.load_edges({{1, 2, 1, 1}});
      cv.observe(1, 0, "out.0", PortDir::Out, dA, vfhe::PortClass::Boundary,
                 /*mod_count=*/5);
      cv.observe(2, 0, "in0.0", PortDir::In, dB, vfhe::PortClass::Boundary,
                 /*mod_count=*/1);
      const auto r = cv.check();
      check(!r.ok() && r.failures.size() == 1 &&
                r.failures[0].reason.find("mod_count 5 vs 1") != std::string::npos,
            "ChainVerifier: a conflict names the axis its members differ on");
      check(r.failures[0].reason.find("NAMING bug") != std::string::npos,
            "ChainVerifier: a cross-axis conflict is called a naming bug, not a "
            "substitution");
    }
    {  // operand slot is part of the net: in1 must not satisfy an in0 edge
      vfhe::ChainVerifier cv; cv.load_edges({{3, 4, 2, 1}});  // MLIR op 2 == in1
      cv.observe(3, 0, "out.0", PortDir::Out, dA);
      cv.observe(4, 0, "in0.0", PortDir::In, dA);   // wrong slot -> an external-input net
      const auto r = cv.check();
      check(r.unobserved == 1 && r.checked == 0 && r.dangling == 2,
            "ChainVerifier: an edge on MLIR operand 2 is not satisfied by in0");
    }
    {  // THE FUSED MULCC CASE. The tensor product between the mul board and the
       // key-switch board has no SSA name, so no ChainEdge can describe it -- but
       // both boards run under the mulcc's op_index and both name the port "t".
       // Only the DIRECTION tells the two ends apart; without it in the key the
       // second observation would overwrite the first and the net would collapse.
      vfhe::ChainVerifier cv; cv.load_edges(edges);
      for (std::uint32_t c = 0; c < 3; ++c) {
        const std::string p = "t." + std::to_string(c);
        cv.observe(7, 0, p, PortDir::Out, dA);   // multiply board result
        cv.observe(7, 0, p, PortDir::In, dA);    // key-switch board input
      }
      const auto r = cv.check();
      check(r.nets == 3 && r.bound == 3 && r.agreed == 3 && r.dangling == 0,
            "ChainVerifier: fused mul -> relin binds with no declared edge at all");
      check(r.edges == 2 && r.unobserved == 2,
            "ChainVerifier: an intra-op net does not satisfy a declared edge");
    }
    {  // ...and a key-switch fed a tensor the multiply did not produce is caught.
      vfhe::ChainVerifier cv; cv.load_edges(edges);
      cv.observe(7, 0, "t.0", PortDir::Out, dA);
      cv.observe(7, 0, "t.0", PortDir::In, dB);
      const auto r = cv.check();
      check(!r.ok() && r.conflicted == 1,
            "ChainVerifier: a substituted tensor product is REJECTED");
    }
    {  // Re-proving ONE end must never look like a hand-off.
      vfhe::ChainVerifier cv; cv.load_edges(edges);
      cv.observe(7, 0, "t.0", PortDir::Out, dA);
      cv.observe(7, 0, "t.0", PortDir::Out, dA);
      const auto r = cv.check();
      check(r.bound == 0 && r.dangling == 1,
            "ChainVerifier: re-proving one port does not fake a bound net");
    }
    {  // FAN-OUT: one producer feeding two consumers is ONE net of three ports,
       // which the pairwise model needed two separate edges to express.
      vfhe::ChainVerifier cv;
      cv.load_edges({{1, 2, 1, 1}, {1, 3, 1, 1}});
      cv.observe(1, 0, "out.0", PortDir::Out, dA);
      cv.observe(2, 0, "in0.0", PortDir::In, dA);
      cv.observe(3, 0, "in0.0", PortDir::In, dA);
      const auto r = cv.check();
      check(r.nets == 1 && r.bound == 1 && r.agreed == 1 && r.matched == 2,
            "ChainVerifier: fan-out is one net, and satisfies both declared edges");
      // The SAME port coming back with different contents -- a server changing its
      // story on a retry. It must not be silently dropped as a duplicate, nor
      // silently overwrite the reference.
      cv.observe(3, 0, "in0.0", PortDir::In, dB);
      const auto r2 = cv.check();
      check(!r2.ok(), "ChainVerifier: a re-proved port that changed is REJECTED");
      check(r2.nets == 1 && r2.bound == 1,
            "ChainVerifier: a repeat does not inflate the net's member count");
    }
    {  // ENDPOINTS. The nets nothing else constrains are the program's own edges,
       // and they are what must be pinned to the client's ciphertexts. An `in`
       // port with no indexed producer reads from outside; an `out` port nothing
       // consumes is a result.
      vfhe::ChainVerifier cv;
      cv.load_edges({{1, 2, 1, 1}});          // op1 -> op2.in0
      cv.observe(1, 0, "in0.0", PortDir::In, dA);   // op1's operand: program INPUT
      cv.observe(1, 0, "out.0", PortDir::Out, dB);  // interior: consumed by op2
      cv.observe(2, 0, "in0.0", PortDir::In, dB);
      cv.observe(2, 0, "out.0", PortDir::Out, dA);  // program OUTPUT
      const auto r = cv.check();
      check(r.inputs == 1 && r.outputs == 1 && r.dangling == 2 && r.bound == 1,
            "ChainVerifier: dangling nets split into program inputs and outputs");
      const auto eps = cv.endpoints();
      check(eps.size() == 2, "ChainVerifier: endpoints() reports both edges");
      const vfhe::ChainVerifier::Endpoint *in = nullptr, *out = nullptr;
      for (const auto &e : eps) (e.is_input() ? in : out) = &e;
      check(in && out, "ChainVerifier: endpoints are classified by direction");
      check(in && in->op == 1 && in->operand == 1 && in->vals && *in->vals == dA,
            "ChainVerifier: an input endpoint carries its op, operand and VALUES");
      check(out && out->op == 2 && out->vals && *out->vals == dA,
            "ChainVerifier: an output endpoint carries the value to compare");
    }
    {  // PROGRAM CONSTANTS. A mulcp/addcp plaintext is a public input but is NOT
       // baked into the key -- one CRS serves every value -- so no proof says
       // which constant was used. It can never be bound by agreement with another
       // port, only pinned from outside against what the program declares.
      using EK = vfhe::ChainVerifier::EndpointKind;
      vfhe::ChainVerifier cv;
      cv.load_edges({{1, 2, 1, 1}});
      cv.observe(2, 0, "pt", PortDir::In, dB);      // the plaintext operand
      cv.observe(1, 0, "out.0", PortDir::Out, dA);
      cv.observe(2, 0, "in0.0", PortDir::In, dA);
      const auto r = cv.check();
      check(r.constants == 1 && r.inputs == 0,
            "ChainVerifier: a plaintext port counts as a CONSTANT, not an input");
      const auto eps = cv.endpoints();
      const vfhe::ChainVerifier::Endpoint *k = nullptr;
      for (const auto &e : eps)
        if (e.kind == EK::Constant) k = &e;
      check(k && k->op == 2 && k->vals && *k->vals == dB,
            "ChainVerifier: the constant endpoint carries the plaintext VALUE");
      check(r.bound == 1 && r.ok(),
            "ChainVerifier: a constant never conflicts -- it is unbound, not wrong");
    }
    {  // "advice" must never be a shrug: connect_finalize requires a justification
       // on Advice and forbids one anywhere else, so an unexplained Advice claim
       // cannot be made silently, and the note is hashed into layout_fnv so it
       // cannot be edited away later either.
      auto spec_with = [&](vfhe::PortClass cls, const std::string &why) {
        vfhe::ConnectSpec cs;
        vfhe::ConnectPort p;
        p.name = "x"; p.dir = PortDir::In; p.offset = 0; p.length = 4;
        p.cls = cls; p.pinned_by = why;
        cs.ports.push_back(p);
        vfhe::connect_finalize(cs, 4);
        return cs;
      };
      check(!spec_with(vfhe::PortClass::Advice, "").valid,
            "connect_finalize: Advice without a justification is INVALID");
      check(spec_with(vfhe::PortClass::Advice, "pinned by X").valid,
            "connect_finalize: Advice with a justification is accepted");
      check(!spec_with(vfhe::PortClass::Boundary, "pinned by X").valid,
            "connect_finalize: only Advice may carry a justification");
      check(spec_with(vfhe::PortClass::Shared, "").valid &&
                spec_with(vfhe::PortClass::Constant, "").valid,
            "connect_finalize: Shared/Constant need no justification");
      // The justification is part of the layout identity.
      check(spec_with(vfhe::PortClass::Advice, "reason A").layout_fnv !=
                spec_with(vfhe::PortClass::Advice, "reason B").layout_fnv,
            "connect layout_fnv covers the Advice justification");
    }
    {  // THE MAP MUST SURVIVE .meta AND BE RE-DERIVED, NOT BELIEVED.
       //
       // The verifier takes the port map from the key's .meta, because taking it
       // from the proof and "authenticating" it against a stored ports_fnv
       // authenticates a NUMBER, not the ports: nothing recomputed the fnv over
       // the map actually shipped, so any map keeping the honest tiling carried
       // the honest number. Relabelling one port `advice` is then enough to make
       // ChainVerifier skip it, since Advice is excluded from the net check.
       //
       // So: the round trip must be exact (or the real keys stop parsing), and a
       // .meta whose recorded fnv disagrees with its own port lines must be
       // INVALID rather than merely noted.
      vfhe::ConnectSpec cs;
      auto add = [&](const char *n, PortDir d, std::size_t off, std::size_t len,
                     vfhe::PortClass c, const char *why) {
        vfhe::ConnectPort p;
        p.name = n; p.dir = d; p.offset = off; p.length = len;
        p.cls = c; p.pinned_by = why;
        cs.ports.push_back(p);
      };
      add("in0.0", PortDir::In, 0, 4, vfhe::PortClass::Boundary, "");
      add("out.0", PortDir::Out, 4, 4, vfhe::PortClass::Boundary, "");
      // A justification with spaces and punctuation -- the real ones look like
      // this, and the reason is the whole rest of the line.
      add("prod.0", PortDir::In, 8, 4, vfhe::PortClass::Advice,
          "mubind.1 shared bits pin the digit across factors");
      add("mubind.1.bits.0", PortDir::In, 12, 4, vfhe::PortClass::Shared, "");
      vfhe::connect_finalize(cs, 16);
      check(cs.valid && cs.total, "meta round trip: source spec is valid+total");

      const std::string text = vfhe::connect_serialize(cs);
      {
        std::istringstream is(text);
        const auto back = vfhe::connect_deserialize(is);
        check(back.valid, "meta round trip: parses back valid");
        check(back.layout_fnv == cs.layout_fnv,
              "meta round trip: RE-DERIVED layout_fnv matches the original");
        check(back.ports.size() == cs.ports.size() && back.total == cs.total,
              "meta round trip: port count and totality preserved");
        bool reason_ok = false;
        for (const auto &p : back.ports)
          if (p.name == "prod.0")
            reason_ok = p.cls == vfhe::PortClass::Advice &&
                        p.pinned_by ==
                            "mubind.1 shared bits pin the digit across factors";
        check(reason_ok, "meta round trip: Advice justification survives verbatim");
      }
      {  // A tampered class with the honest fnv left in place.
        std::string bad = text;
        const std::size_t at = bad.find("port out.0 out 4 4 boundary");
        check(at != std::string::npos, "meta tamper: found the line to edit");
        bad.replace(at, std::strlen("port out.0 out 4 4 boundary"),
                    "port out.0 out 4 4 advice pinned by nothing");
        std::istringstream is(bad);
        const auto back = vfhe::connect_deserialize(is);
        check(!back.valid,
              "meta tamper: reclassified port with the old ports_fnv is REJECTED");
      }
      {  // An unknown class must not decode as Boundary.
        std::string bad = text;
        const std::size_t at = bad.find("boundary");
        bad.replace(at, std::strlen("boundary"), "bounadry");
        std::istringstream is(bad);
        check(!vfhe::connect_deserialize(is).valid,
              "meta tamper: an unknown port class is REJECTED, not defaulted");
      }
    }
    {  // CROSS-PRIME BINDING. A maintenance op is proved once per prime, and the
       // ciphertext residues differ per prime by construction -- so net agreement,
       // which is same-field, can never tie the family together. What CAN is the
       // shared bit decomposition: bits are 0/1 in every field. A Shared port's net
       // therefore drops the limb, so every sibling proof lands on it.
      using EK = vfhe::ChainVerifier::EndpointKind;
      const vfhe::PortValues bitsA = {1, 0, 0, 0, 1, 0};
      const vfhe::PortValues bitsB = {1, 0, 1, 0, 1, 0};  // one bit differs
      {
        vfhe::ChainVerifier cv;
        // Three sibling limbs of op 5 plus the producing-side proof, all restating
        // the same integer's bits in four different prime fields.
        for (std::uint32_t l = 0; l < 4; ++l)
          cv.observe(5, l, "bind0.bits.0", PortDir::In, bitsA,
                     vfhe::PortClass::Shared);
        const auto r = cv.check();
        check(r.shared == 1 && r.shared_bound == 1 && r.shared_agreed == 1,
              "ChainVerifier: sibling limbs' shared bits form ONE cross-prime net");
        check(r.ok() && r.dangling == 0,
              "ChainVerifier: an agreed cross-prime tie is not dangling");
      }
      {
        vfhe::ChainVerifier cv;
        cv.observe(5, 0, "bind0.bits.0", PortDir::In, bitsA,
                   vfhe::PortClass::Shared);
        cv.observe(5, 1, "bind0.bits.0", PortDir::In, bitsB,
                   vfhe::PortClass::Shared);
        const auto r = cv.check();
        check(!r.ok() && r.conflicted == 1 && r.shared_agreed == 0,
              "ChainVerifier: a limb restating DIFFERENT bits is REJECTED");
      }
      {  // the tie that never happened: only one proof carries the value
        vfhe::ChainVerifier cv;
        cv.observe(5, 0, "bind0.bits.0", PortDir::In, bitsA,
                   vfhe::PortClass::Shared);
        const auto r = cv.check();
        check(r.shared == 1 && r.shared_bound == 0,
              "ChainVerifier: a shared value only one proof restates is untied");
        std::size_t eps = 0;
        for (const auto &e : cv.endpoints())
          if (e.kind == EK::Constant) ++eps;
        check(eps == 0 && cv.endpoints().empty(),
              "ChainVerifier: an untied shared value is NOT a pinnable endpoint");
      }
      {  // a Shared port keeps its own net per value, like constants
        vfhe::ChainVerifier cv;
        cv.observe(5, 0, "bind0.bits.0", PortDir::In, bitsA,
                   vfhe::PortClass::Shared);
        cv.observe(5, 0, "bind0.bits.1", PortDir::In, bitsB,
                   vfhe::PortClass::Shared);
        check(cv.check().ok() && cv.check().shared == 2,
              "ChainVerifier: two shared values of one op are two nets");
      }
    }
    {  // Each constant of one op needs its OWN net. A rescale exposes both the
       // dropped prime and the scaling multiplier; sharing a net would compare
       // them against each other and conflict on a perfectly honest run.
      using EK = vfhe::ChainVerifier::EndpointKind;
      vfhe::ChainVerifier cv;
      cv.observe(9, 0, "qlast", PortDir::In, dA);
      cv.observe(9, 0, "invq", PortDir::In, dB);   // different value, same op+limb
      const auto r = cv.check();
      check(r.ok() && r.constants == 2 && r.conflicted == 0,
            "ChainVerifier: two constants of one op are two nets, not a conflict");
      std::size_t n = 0;
      for (const auto &e : cv.endpoints())
        if (e.kind == EK::Constant) ++n;
      check(n == 2, "ChainVerifier: both rescale constants are pinnable endpoints");
    }
    {  // REGION MEMBER RESOLUTION. A region proof is dispatched under the region
       // id, so "m<j>." must be mapped back to member j's own op_index before its
       // operands can be looked up in the edge list.
      vfhe::SidecarPlan plan;
      plan.chain_edges = {{7, 8, 1, 1}};
      vfhe::TraceEntry e0{}; e0.op_index = 7; e0.region_id = 4;
      e0.region_member_index = 0;
      vfhe::TraceEntry e1{}; e1.op_index = 8; e1.region_id = 4;
      e1.region_member_index = 1;
      plan.entries = {e0, e1};

      vfhe::ChainVerifier cv; cv.load_plan(plan);
      // Region 4's board: member 0 produces, member 1 consumes it externally.
      cv.observe(4, 0, "m0.out.0", PortDir::Out, dA);
      cv.observe(4, 0, "m1.in0.0", PortDir::In, dA);
      const auto r = cv.check();
      check(r.nets == 1 && r.agreed == 1 && r.matched == 1 && r.unobserved == 0,
            "ChainVerifier: region board positions resolve to their member ops");

      vfhe::ChainVerifier bad; bad.load_edges(plan.chain_edges);  // no region map
      bad.observe(4, 0, "m0.out.0", PortDir::Out, dA);
      check(bad.check().unresolved == 1,
            "ChainVerifier: an unmappable region port is UNRESOLVED, not guessed");
    }
    {  // PRODUCER COMPONENT ON THE EDGE. Most consumers take a WHOLE ciphertext,
       // so component indices match across the hand-off and the -1 sentinel keeps
       // that rule. A key-switch takes ONE component of its producer -- c1 for a
       // rotation, c2 for a relin, comp 0 from a mod-down -- and which one is a
       // fact about the hand-off, not about either board, so it cannot live in the
       // port name: the port map is per-key and one key serves dispatches whose
       // producers differ.
      {  // default: unchanged. in0.1 still binds to the producer's out.1.
        vfhe::SidecarPlan plan;
        plan.chain_edges = {{3, 4, 1, 1}};  // producer_component defaults to -1
        vfhe::ChainVerifier cv; cv.load_plan(plan);
        cv.observe(3, 0, "out.1", PortDir::Out, dA);
        cv.observe(4, 0, "in0.1", PortDir::In, dA);
        const auto r = cv.check();
        check(r.nets == 1 && r.agreed == 1 && r.matched == 1 && r.unobserved == 0,
              "ChainEdge: absent producer_component keeps component-wise matching");
      }
      {  // declared: the consumer's in1.0 reads the producer's COMPONENT 2.
        vfhe::SidecarPlan plan;
        vfhe::ChainEdge e{}; e.producer_op_index = 3; e.consumer_op_index = 4;
        e.consumer_operand = 2; e.limb_count = 1; e.producer_component = 2;
        plan.chain_edges = {e};
        vfhe::ChainVerifier cv; cv.load_plan(plan);
        cv.observe(3, 0, "out.2", PortDir::Out, dA);
        cv.observe(4, 0, "in1.0", PortDir::In, dA);
        const auto r = cv.check();
        check(r.nets == 1 && r.agreed == 1 && r.matched == 1 && r.unobserved == 0,
              "ChainEdge: producer_component routes in1.0 onto the producer's out.2");
      }
      {  // and it is a real constraint, not a relabelling: the SAME ports with the
         // component left at the default land on different nets and never meet.
        vfhe::SidecarPlan plan;
        plan.chain_edges = {{3, 4, 2, 1}};  // producer_component = -1
        vfhe::ChainVerifier cv; cv.load_plan(plan);
        cv.observe(3, 0, "out.2", PortDir::Out, dA);
        cv.observe(4, 0, "in1.0", PortDir::In, dA);
        const auto r = cv.check();
        check(r.unobserved == 1,
              "ChainEdge: without producer_component the cross-component hand-off "
              "is UNOBSERVED, not silently matched");
      }
    }
    { vfhe::ChainVerifier cv;
      check(cv.empty() && cv.check().edges == 0,
            "ChainVerifier: no declared edges => nothing claimed"); }
  }

  // ---- 10. GROUPED region keys: one board, several shapes. ----------------
  //
  // The region-builder may fold several distinct shapes onto ONE board to pay the
  // per-key FIXED overhead once (vfhe::region_group_choose). The board is the
  // shapes' boards concatenated; an instance of one shape fills its own segment and
  // ZERO-FILLS the others. Nothing in gen_board_region knows about this -- a group
  // board is just a longer member list whose source map happens to have no edges
  // crossing the segment boundary -- which is exactly the property worth pinning,
  // because it is what keeps the statement wireable.
  //
  // The running pair is the two orderings that canonicalization cannot merge:
  //   shape A = addcp -> add        tokens "addcp-add:0"     at offset 0
  //   shape B = add   -> addcp      tokens "add-addcp:2"     at offset 2
  // giving the group "addcp-add:0-add-addcp:2". Note B's internal source is 2, not
  // 0: the compiler shifts each segment's sources onto ABSOLUTE board positions,
  // which is what parse_region_spec reads back.
  {
    using vfhe::PortDir;
    const std::vector<RegionMember> kGroup = {
        RegionMember::Addcp, RegionMember::Add,     // segment A: offset 0, len 2
        RegionMember::Add,   RegionMember::Addcp};  // segment B: offset 2, len 2
    const RegionSrcMap kGroupEdges = {{-1}, {0, -1}, {-1, -1}, {2}};

    libsnark::protoboard<FieldT> pb_g;
    auto gb = vfhe::pbgen::gen_board_region<FieldT>(pb_g, N, ctSize, kGroup,
                                                    kGroupEdges);

    // (a) Each segment's aliasing survives, and NOTHING crosses the boundary.
    check(gb.subs[1].v[0][0].index == gb.subs[0].v[2][0].index,
          "group board: segment A's internal wire is still aliased");
    check(gb.subs[3].v[0][0].index == gb.subs[2].v[2][0].index,
          "group board: segment B's internal wire is still aliased");
    check(gb.subs[2].src[0] == -1 && gb.subs[2].src[1] == -1,
          "group board: segment B's head takes NOTHING from segment A");

    // (b) The concatenation is exactly additive: grouping must not perturb either
    // shape's own R1CS, or the pre-baked single-shape key would not match.
    libsnark::protoboard<FieldT> pb_a, pb_b;
    auto ba = vfhe::pbgen::gen_board_region<FieldT>(
        pb_a, N, ctSize, {RegionMember::Addcp, RegionMember::Add}, {{-1}, {0, -1}});
    auto bb = vfhe::pbgen::gen_board_region<FieldT>(
        pb_b, N, ctSize, {RegionMember::Add, RegionMember::Addcp}, {{-1, -1}, {0}});
    check(pb_g.num_constraints() == pb_a.num_constraints() + pb_b.num_constraints(),
          "group board: constraints are exactly the sum of its shapes'");
    (void)ba; (void)bb;

    // (c) THE PADDING IS SOUND. Fill one segment honestly, leave the other at zero,
    // and the whole board is satisfied -- 0=0+0 and 0*pt=0 hold on the dead
    // segment's own constraints. Both directions, since either shape may be the
    // live one on any given proof.
    std::mt19937_64 rng(20260807);
    auto live_only = [&](std::size_t seg_lo, std::size_t seg_len) {
      libsnark::protoboard<FieldT> pb;
      auto board = vfhe::pbgen::gen_board_region<FieldT>(pb, N, ctSize, kGroup,
                                                         kGroupEdges);
      for (std::size_t i = 0; i < pb.num_variables(); ++i)
        pb.val(libsnark::pb_variable<FieldT>(i + 1)) = FieldT::zero();
      // Honest fill of just this segment, using its own sub-board views.
      const std::size_t ctv = ctSize * N;
      auto rnd = [&]() {
        return FieldT(static_cast<unsigned long>(rng() % 1000 + 1));
      };
      std::vector<FieldT> carry;
      for (std::size_t j = seg_lo; j < seg_lo + seg_len; ++j) {
        auto &s = board.subs[j];
        if (s.src[0] < 0)
          for (std::size_t i = 0; i < ctv; ++i) pb.val(s.v[0][i]) = rnd();
        std::vector<FieldT> c(ctv);
        if (s.kind == RegionMember::Add) {
          if (s.src[1] < 0)
            for (std::size_t i = 0; i < ctv; ++i) pb.val(s.v[1][i]) = rnd();
          for (std::size_t i = 0; i < ctv; ++i)
            c[i] = pb.val(s.v[0][i]) + pb.val(s.v[1][i]);
        } else {  // Addcp: poly 0 adds the plaintext, higher polys pass through
          for (std::size_t i = 0; i < N; ++i) pb.val(s.v[1][i]) = rnd();
          for (std::size_t i = 0; i < N; ++i)
            c[i] = pb.val(s.v[0][i]) + pb.val(s.v[1][i]);
          for (std::size_t pp = 1; pp < ctSize; ++pp)
            for (std::size_t i = 0; i < N; ++i)
              c[pp * N + i] = pb.val(s.v[0][pp * N + i]);
        }
        for (std::size_t i = 0; i < ctv; ++i) pb.val(s.v[2][i]) = c[i];
        carry = c;
      }
      return pb.is_satisfied();
    };
    check(live_only(0, 2), "group board: segment A live, segment B zero-filled -> SATISFIED");
    check(live_only(2, 2), "group board: segment B live, segment A zero-filled -> SATISFIED");

    // (d) Padding does not weaken the live segment: its aliasing still makes an
    // inconsistent hand-off inexpressible, exactly as on an ungrouped board.
    check(gb.subs[1].v[0][0].index == gb.subs[0].v[2][0].index &&
              gb.subs[1].v[0][ctSize * N - 1].index ==
                  gb.subs[0].v[2][ctSize * N - 1].index,
          "group board: the live segment's hand-off is ONE variable, not two");

    // (e) The port map is still derivable, and still drops exactly the aliased
    // operands -- one per segment. Ports are named by ABSOLUTE board position.
    const vfhe::ConnectSpec sg = vfhe::pbgen::add_connect<FieldT>(pb_g, gb, N);
    check(sg.valid, "add_connect(group): the grouped board derives a valid map");
    check(sg.find("m0.in0.0") != nullptr && sg.find("m2.in0.0") != nullptr,
          "add_connect(group): each segment's head keeps its external in-ports");
    check(sg.find("m1.in0.0") == nullptr && sg.find("m3.in0.0") == nullptr,
          "add_connect(group): each segment's aliased operand is NOT a boundary");
    check(sg.count(PortDir::Out) == 4 * ctSize,
          "add_connect(group): every board member still exposes its result");

    // (f) The group is a DIFFERENT key from either shape alone -- the layout hash
    // must say so, or a grouped proof could be verified against an ungrouped key.
    const vfhe::ConnectSpec sga = vfhe::pbgen::add_connect<FieldT>(pb_a, ba, N);
    check(sg.layout_fnv != sga.layout_fnv,
          "add_connect(group): the grouped layout hashes differently from its shape");

    // (g) Topology-key round trip with absolute offsets: what the compiler hashes
    // into the crs_id is what the prover rebuilds.
    const std::string gtopo =
        "REGION_deadbeef_K_addcp-add:0-add-addcp:2_LIMB_2_Q16_28";
    const vfhe::pbgen::RegionSpec gs = vfhe::pbgen::parse_region_spec(gtopo);
    check(gs.members == kGroup, "group topology key: member kinds round-trip");
    check(gs.srcs == RegionSrcMap({{}, {0}, {}, {2}}),
          "group topology key: segment B's source stays ABSOLUTE (2, not 0)");

    // (h) THE NET MODEL. A grouped region is dispatched under its region id, and
    // only its OWN segment's members have ops. ChainVerifier indexes board position
    // -> op_index, so the padding positions must resolve to nothing -- never to a
    // neighbouring op, which would bind a real value to a zero the prover invented.
    {
      vfhe::SidecarPlan plan;
      plan.chain_edges = {{40, 41, 1, 1}};
      // Region 9 is an instance of shape B, so it occupies board positions 2..3.
      vfhe::TraceEntry e0{}; e0.op_index = 40; e0.region_id = 9;
      e0.region_member_index = 2;
      vfhe::TraceEntry e1{}; e1.op_index = 41; e1.region_id = 9;
      e1.region_member_index = 3; e1.region_member_src = "2";
      e0.region_board_members = e1.region_board_members = 4;
      e0.region_seg_offset = e1.region_seg_offset = 2;
      plan.entries = {e0, e1};

      vfhe::ChainVerifier cv; cv.load_plan(plan);
      const vfhe::PortValues v = {7, 0, 9, 0};
      cv.observe(9, 0, "m2.out.0", PortDir::Out, v);   // live: maps to op 40
      cv.observe(9, 0, "m3.out.0", PortDir::Out, v);   // live: maps to op 41
      cv.observe(9, 0, "m0.out.0", PortDir::Out, {0, 0, 0, 0});  // PADDING
      cv.observe(9, 0, "m1.out.0", PortDir::Out, {0, 0, 0, 0});  // PADDING
      const auto r = cv.check();
      check(r.padding == 2 && r.unresolved == 0,
            "net model: padding ports are counted as PADDING, not unresolved");
      check(r.ok(),
            "net model: padding does not break the live segment's chain");
      // A port past the end of the declared board is NOT padding -- that is a board
      // the compiler never planned, and it must still register as a real failure to
      // resolve or the padding bucket would become a place for anomalies to hide.
      {
        vfhe::ChainVerifier cv2; cv2.load_plan(plan);
        cv2.observe(9, 0, "m9.out.0", PortDir::Out, {0, 0, 0, 0});
        const auto r2 = cv2.check();
        check(r2.unresolved == 1 && r2.padding == 0,
              "net model: a port BEYOND the board is unresolved, not padding");
      }
      // The live hand-off m2 -> m3 is ALIASED on the board, so it is bound
      // structurally and must be reported as such rather than as unobserved.
      check(r.aliased >= 1,
            "net model: the grouped region's internal wire is still ALIASED");
    }
  }

  std::cout << (g_fail ? "\nFAILED" : "\nPASSED") << " (" << g_fail
            << " failure(s))\n";
  return g_fail ? 1 : 0;
}
