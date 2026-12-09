// verifier_binding_test -- the independent verifier's binding rules, without the
// SNARK stack. Each case is a way an artifact set could verify proof-by-proof and
// still not be the computation that was planned; each must be refused.
//
//   1. PLAN BINDING (VerifierPlan.h). Artifacts are matched to the sidecar by
//      (op|region, artifact limb, part) and must carry the planned crs_id, field and
//      mod_count. A proof under another key of the same kind, in another prime's
//      field, at another limb, or at another level is RELABELLED/UNDECLARED; the
//      key-switch P-factor and the rescale drop board are planned boards of their
//      own, so omitting either is MISSING; the drop board lives in the DROPPED
//      prime's field, read off the sidecar's own limb->slot table (the index
//      arithmetic it replaces names a nonexistent slot on a hybrid q0 chain).
//   2. GALOIS INDEX MAP. The split key-switch's output automorphism is recomputed
//      exactly as Lattigo's ring.AutomorphismNTTIndex (expected values below were
//      produced by that Go function), and is a permutation.
//   3. OUTPUT BINDING. ChainVerifier::net finds a net several proofs share, so a
//      client record for a consumed program result can be checked against it.
//   5. CROSS-PRIME TIES. A shared net restated only within ONE field is untied.
//   6. CANONICAL STATEMENTS. lo >= p or hi != 0 is refused.
//   7. PUBCONST WRITE-ONCE. An existing entry is compared, never overwritten.

#include "vfhe/ChainVerifier.h"
#include "vfhe/EndpointPinning.h"
#include "vfhe/PubConstGen.h"
#include "vfhe/PublicConstants.h"
#include "vfhe/VerifierPlan.h"

#include <cstdio>
#include <sstream>
#include <map>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unistd.h>

namespace {

int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

using vfhe::verifier::MatchKind;

vfhe::TraceEntry te(std::uint32_t op, std::uint32_t limb, const std::string &kind,
                    const std::string &tk, std::uint32_t mc) {
  vfhe::TraceEntry e{};
  e.op_index = op;
  e.limb_index = limb;
  e.op_kind = kind;
  e.topology_key = tk;
  e.mod_count = mc;
  return e;
}

// A hybrid chain like ToyBoot's: Q0_60 under Q14_28, Q15_28, Q16_28.
vfhe::SidecarPlan hybrid_plan() {
  vfhe::SidecarPlan p;
  // op 1: relin at mod_count 3 -- three Q factors, one over-emitted mark at limb 3,
  // and the P-factor mark (limb_index 0, LIMB_<mod_count> in its key).
  p.entries.push_back(te(1, 0, "relin", "RELIN_LIMB_0_Q0_60", 3));
  p.entries.push_back(te(1, 1, "relin", "RELIN_LIMB_1_Q14_28", 3));
  p.entries.push_back(te(1, 2, "relin", "RELIN_LIMB_2_Q15_28", 3));
  p.entries.push_back(te(1, 3, "relin", "RELIN_LIMB_3_Q16_28", 3));  // over-emitted
  p.entries.push_back(te(1, 0, "relin", "RELIN_LIMB_3_P1_61", 3));
  // op 6: rescale to mod_count 2 -- drops limb 2, i.e. Q15_28.
  p.entries.push_back(te(6, 0, "rescale", "RESCALE_U31_LIMB_0_Q0_60", 2));
  p.entries.push_back(te(6, 1, "rescale", "RESCALE_U31_LIMB_1_Q14_28", 2));
  // op 4: a mulcp proved by region 1's board.
  for (std::uint32_t l = 0; l < 2; ++l) {
    auto e = te(4, l, "mulcp", l ? "PMUL_LIMB_1_Q14_28" : "PMUL_LIMB_0_Q0_60", 2);
    e.region_id = 1;
    e.region_crs_id = "region_abc";
    e.region_member_index = 0;
    e.region_member_count = 1;
    p.entries.push_back(e);
  }
  // op 9: an addcp on the universal key.
  {
    auto e = te(9, 0, "addcp", "PADD_LIMB_0_Q0_60", 1);
    e.region_id = 2;
    e.region_crs_id = "universal";
    p.entries.push_back(e);
  }
  // A bootstrap sub-op: the split key-switch combine for Galois element 5, and its
  // X<P range closer, both at one (op, limb) -- two boards, one coordinate.
  const std::uint32_t sub = vfhe::bootstrap_sub_op(7);
  p.entries.push_back(te(sub, 1, "mpks_combine", "MPKSC_L2_P2_C2_G5_LIMB_1_Q14_28", 2));
  p.entries.push_back(te(sub, 3, "mpks_range_x", "MPRANGEX_L2_P2_LIMB_3_Q0_60", 2));
  p.rebuild_index();
  return p;
}

vfhe::ProofMeta art(bool region, std::uint32_t id, std::uint32_t limb,
                    const std::string &crs, const std::string &slot,
                    std::uint32_t mc, const std::string &part = "") {
  vfhe::ProofMeta m;
  m.region_id = region ? static_cast<std::int32_t>(id) : -1;
  m.op_index = id;
  m.limb_index = limb;
  m.crs_id = crs;
  m.p_int = vfhe::catalog_prime_for_slot(slot);
  m.mod_count = mc;
  m.part = part;
  return m;
}

MatchKind take(vfhe::verifier::VerifierPlan &vp, const vfhe::ProofMeta &m) {
  auto r = vfhe::verifier::match_artifact(vp, m);
  if (r.kind == MatchKind::Ok) r.board->observed = true;
  return r.kind;
}

std::size_t missing(const vfhe::verifier::VerifierPlan &vp) {
  std::size_t n = 0;
  for (const auto &kv : vp.boards)
    for (const auto &b : kv.second) n += b.observed ? 0 : 1;
  return n;
}

void test_plan_binding() {
  std::cout << "plan binding\n";
  const auto sc = hybrid_plan();
  auto vp = vfhe::verifier::build_verifier_plan(sc);
  check(vp.inconsistencies.empty(), "hybrid sidecar is self-consistent");
  // 3 relin Q + 1 P + 2 rescale + 1 drop + 2 region + 1 universal + 2 bootstrap.
  check(vp.count() == 12, "12 planned boards (got " + std::to_string(vp.count()) + ")");

  // The drop board's field is the DROPPED prime, Q15_28, not the "Q2_60" the
  // limb-0-index + mod_count arithmetic names on this chain.
  check(vp.dropped_prime.count(6) &&
            vp.dropped_prime.at(6) == vfhe::catalog_prime_for_slot("Q15_28"),
        "dropped prime of op 6 is Q15_28 (hybrid chain)");

  const std::string rq0 = vfhe::crs_id_from_topology_key("RELIN_LIMB_0_Q0_60", 3);
  const std::string rq1 = vfhe::crs_id_from_topology_key("RELIN_LIMB_1_Q14_28", 3);
  const std::string rq2 = vfhe::crs_id_from_topology_key("RELIN_LIMB_2_Q15_28", 3);
  const std::string rp = vfhe::crs_id_from_topology_key("RELIN_LIMB_3_P1_61", 3);
  const std::string rs0 = vfhe::crs_id_from_topology_key("RESCALE_U31_LIMB_0_Q0_60", 2);
  const std::string rs1 = vfhe::crs_id_from_topology_key("RESCALE_U31_LIMB_1_Q14_28", 2);
  const std::string drop = vfhe::make_crs_id("rescale_dropped", "Q15_28", 0, 1);

  // --- negatives first, against a fresh plan, so nothing is pre-observed ---
  check(take(vp, art(false, 1, 1, rq2, "Q15_28", 3)) == MatchKind::Relabelled,
        "relin limb 1 under limb 2's key/field -> RELABELLED");
  check(take(vp, art(false, 1, 1, rq1, "Q15_28", 3)) == MatchKind::Relabelled,
        "relin limb 1 under its own key but ANOTHER field -> RELABELLED");
  check(take(vp, art(false, 1, 1, rq1, "Q14_28", 2)) == MatchKind::Relabelled,
        "relin limb 1 at a different mod_count -> RELABELLED");
  check(take(vp, art(false, 1, 3, vfhe::crs_id_from_topology_key(
                                        "RELIN_LIMB_3_Q16_28", 3),
                     "Q16_28", 3)) == MatchKind::Relabelled,
        "over-emitted limb 3 (a Q factor where the P factor sits) -> RELABELLED");
  check(take(vp, art(false, 1, 4, rq1, "Q14_28", 3)) == MatchKind::Undeclared,
        "relin at an unplanned limb -> UNDECLARED");
  check(take(vp, art(false, 5, 1, rq1, "Q14_28", 3)) == MatchKind::Undeclared,
        "a valid relin proof filed under an op with no key-switch -> UNDECLARED");
  check(take(vp, art(false, 6, 2, vfhe::make_crs_id("rescale_dropped", "Q2_60", 0, 1),
                     "Q2_60", 2, "drop")) == MatchKind::Relabelled,
        "drop board in the wrong prime's field -> RELABELLED");
  check(take(vp, art(false, 6, 1, drop, "Q15_28", 2, "drop")) == MatchKind::Undeclared,
        "drop board at a surviving limb -> UNDECLARED");
  check(take(vp, art(true, 1, 1, "region_abc__Q0_60", "Q0_60", 2)) ==
            MatchKind::Relabelled,
        "region board under another limb's slot key -> RELABELLED");
  check(take(vp, art(true, 1, 1, "region_xyz__Q14_28", "Q14_28", 2)) ==
            MatchKind::Relabelled,
        "a DIFFERENT region's board -> RELABELLED");
  {
    auto m = art(true, 9, 0, "universal__Q0_60", "Q0_60", 1);
    m.topology_key = "UNIVERSAL_add_LIMB_0_Q0_60";
    check(take(vp, m) == MatchKind::Relabelled,
          "universal board claiming the wrong op kind -> RELABELLED");
  }
  check(missing(vp) == vp.count(), "no negative satisfied any planned board");

  // --- the honest set, minus the P factor and the drop board ---
  check(take(vp, art(false, 1, 0, rq0, "Q0_60", 3)) == MatchKind::Ok, "relin q0 factor");
  check(take(vp, art(false, 1, 1, rq1, "Q14_28", 3)) == MatchKind::Ok, "relin limb 1");
  check(take(vp, art(false, 1, 2, rq2, "Q15_28", 3)) == MatchKind::Ok, "relin limb 2");
  check(take(vp, art(false, 1, 2, rq2, "Q15_28", 3)) == MatchKind::Relabelled,
        "the same board cannot be satisfied twice");
  check(take(vp, art(false, 6, 0, rs0, "Q0_60", 2)) == MatchKind::Ok, "rescale limb 0");
  check(take(vp, art(false, 6, 1, rs1, "Q14_28", 2)) == MatchKind::Ok, "rescale limb 1");
  check(take(vp, art(true, 1, 0, "region_abc__Q0_60", "Q0_60", 2)) == MatchKind::Ok,
        "region board limb 0");
  check(take(vp, art(true, 1, 1, "region_abc__Q14_28", "Q14_28", 2)) == MatchKind::Ok,
        "region board limb 1");
  {
    auto m = art(true, 9, 0, "universal__Q0_60", "Q0_60", 1);
    m.topology_key = "UNIVERSAL_addcp_LIMB_0_Q0_60";
    check(take(vp, m) == MatchKind::Ok, "universal addcp");
  }
  const std::uint32_t sub = vfhe::bootstrap_sub_op(7);
  check(take(vp, art(false, sub, 1,
                     vfhe::crs_id_from_topology_key("MPKSC_L2_P2_C2_G5_LIMB_1_Q14_28", 2),
                     "Q14_28", 2)) == MatchKind::Ok,
        "bootstrap combine at its dispatch limb");
  check(take(vp, art(false, sub, 0,
                     vfhe::crs_id_from_topology_key("MPRANGEX_L2_P2_LIMB_3_Q0_60", 2),
                     "Q0_60", 2)) == MatchKind::Ok,
        "bootstrap range closer at limb 0 (prove_wide_range records 0)");
  check(missing(vp) == 2, "P factor and drop board still MISSING (got " +
                              std::to_string(missing(vp)) + ")");
  check(take(vp, art(false, 1, 3, rp, "P1_61", 3)) == MatchKind::Ok,
        "relin P factor at limb mod_count in P's field");
  check(take(vp, art(false, 6, 2, drop, "Q15_28", 2, "drop")) == MatchKind::Ok,
        "drop board at limb mod_count in the dropped prime's field");
  check(missing(vp) == 0, "complete honest set leaves nothing MISSING");

  // The compiler's own spelling of a blueprint key (mnt_crs_id) is accepted in
  // place of the derived one -- it is still a plan-side name for THIS entry.
  {
    auto sc2 = hybrid_plan();
    sc2.entries[1].maint_crs_id = "relin__Q14_28__B3__g1";
    auto vp2 = vfhe::verifier::build_verifier_plan(sc2);
    check(take(vp2, art(false, 1, 1, "relin__Q14_28__B3__g1", "Q14_28", 3)) ==
              MatchKind::Ok,
          "mnt_crs_id spelling accepted");
    check(take(vp2, art(false, 1, 2, "relin__Q14_28__B3__g1", "Q14_28", 3)) ==
              MatchKind::Relabelled,
          "...but only for the entry that names it");
  }
  // A sidecar that names two slots for one limb cannot say which field is right.
  {
    auto sc3 = hybrid_plan();
    sc3.entries.push_back(te(11, 1, "add", "ADD_LIMB_1_Q20_28", 2));
    auto vp3 = vfhe::verifier::build_verifier_plan(sc3);
    check(!vp3.inconsistencies.empty(), "conflicting limb->slot table is reported");
  }
}

std::uint64_t fnv(const std::vector<std::uint64_t> &v) {
  std::uint64_t h = 1469598103934665603ull;
  for (std::uint64_t x : v) {
    h ^= x;
    h *= 1099511628211ull;
  }
  return h;
}

void test_galois() {
  std::cout << "galois index map\n";
  using vfhe::verifier::lattigo_automorphism_ntt_index;
  // Expected values: ring.AutomorphismNTTIndex(N, 2N, gal) from external/v-lattigo.
  const std::vector<std::uint64_t> want16 = {4, 5, 6, 7, 3, 2, 0, 1,
                                             14, 15, 13, 12, 8, 9, 10, 11};
  check(lattigo_automorphism_ntt_index(16, 5) == want16, "N=16 gal=5 matches Lattigo");
  const std::vector<std::uint64_t> want32 = {
      6,  7,  5,  4,  1,  0,  3,  2,  15, 14, 12, 13, 8,  9,  10, 11,
      20, 21, 22, 23, 18, 19, 17, 16, 29, 28, 31, 30, 27, 26, 24, 25};
  check(lattigo_automorphism_ntt_index(32, 25) == want32, "N=32 gal=25 matches Lattigo");
  check(fnv(lattigo_automorphism_ntt_index(8192, 5)) == 18314256684956770887ull,
        "N=8192 gal=5 matches Lattigo (fingerprint)");
  check(fnv(lattigo_automorphism_ntt_index(8192, 16383)) == 9362405661635191683ull,
        "N=8192 gal=2N-1 (conjugation) matches Lattigo (fingerprint)");
  check(fnv(lattigo_automorphism_ntt_index(8192, 3125)) == 5656975743754987855ull,
        "N=8192 gal=5^5 matches Lattigo (fingerprint)");
  const auto id = lattigo_automorphism_ntt_index(64, 1);
  bool is_id = id.size() == 64;
  for (std::size_t i = 0; is_id && i < id.size(); ++i) is_id = id[i] == i;
  check(is_id, "gal=1 is the identity");
  check(vfhe::verifier::is_permutation_of_n(lattigo_automorphism_ntt_index(4096, 25)),
        "N=4096 gal=25 is a permutation");
  check(lattigo_automorphism_ntt_index(16, 4).empty(), "even Galois element refused");
  check(lattigo_automorphism_ntt_index(24, 5).empty(), "non power-of-two N refused");
  check(!vfhe::verifier::is_permutation_of_n({0, 1, 1, 3}), "a repeat is not a permutation");
}

void test_bound_net_lookup() {
  std::cout << "output binding: records against bound nets\n";
  vfhe::SidecarPlan p;
  p.chain_edges.push_back({3, 4, 1, 1, -1});  // op 3's result feeds op 4
  vfhe::ChainVerifier cv;
  cv.load_edges(p.chain_edges);
  cv.observe(3, 0, "out.0", vfhe::PortDir::Out, {7, 0, 8, 0});
  cv.observe(4, 0, "in0.0", vfhe::PortDir::In, {7, 0, 8, 0});
  const auto eps = cv.endpoints();
  bool v3_is_endpoint = false;
  for (const auto &e : eps) v3_is_endpoint |= e.net == "v3.0@0";
  check(!v3_is_endpoint, "a consumed result is not an endpoint");
  const auto nv = cv.net("v3.0@0");
  check(nv.found && nv.members == 2 && !nv.conflict && nv.vals &&
            *nv.vals == vfhe::PortValues({7, 0, 8, 0}),
        "...but its net is found, with both members and their common value");
  check(!cv.net("v99.0@0").found, "a net no proof presents is not found");
  cv.observe(5, 0, "out.0", vfhe::PortDir::Out, {1, 0});
  vfhe::SidecarPlan p2;
  p2.chain_edges.push_back({5, 6, 1, 1, -1});
  vfhe::ChainVerifier cv2;
  cv2.load_edges(p2.chain_edges);
  cv2.observe(5, 0, "out.0", vfhe::PortDir::Out, {1, 0});
  cv2.observe(6, 0, "in0.0", vfhe::PortDir::In, {2, 0});
  check(cv2.net("v5.0@0").conflict,
        "members that disagree are flagged, so no record can equal all of them");
}

void test_shared_distinct_fields() {
  std::cout << "cross-prime ties need two distinct fields\n";
  const std::uint64_t qa = vfhe::catalog_prime_for_slot("Q14_28");
  const std::uint64_t qb = vfhe::catalog_prime_for_slot("Q15_28");
  {
    vfhe::ChainVerifier cv;
    cv.observe(7, 0, "bind.bits.0", vfhe::PortDir::Out, {1, 0},
               vfhe::PortClass::Shared, 2, -1, "", qa);
    cv.observe(7, 1, "bind.bits.0", vfhe::PortDir::Out, {1, 0},
               vfhe::PortClass::Shared, 2, -1, "", qa);
    const auto r = cv.check();
    check(r.shared == 1 && r.shared_bound == 0 && r.shared_untied_ops.count(7),
          "two restatements in ONE field are untied");
  }
  {
    vfhe::ChainVerifier cv;
    cv.observe(7, 0, "bind.bits.0", vfhe::PortDir::Out, {1, 0},
               vfhe::PortClass::Shared, 2, -1, "", qa);
    cv.observe(7, 1, "bind.bits.0", vfhe::PortDir::Out, {1, 0},
               vfhe::PortClass::Shared, 2, -1, "", qb);
    const auto r = cv.check();
    check(r.shared == 1 && r.shared_bound == 1 && r.shared_agreed == 1,
          "restatements in two fields are tied");
  }
  {
    vfhe::ChainVerifier cv;
    cv.observe(7, 0, "bind.bits.0", vfhe::PortDir::Out, {1, 0},
               vfhe::PortClass::Shared, 2, -1, "", qa);
    cv.observe(7, 1, "bind.bits.0", vfhe::PortDir::Out, {0, 0},
               vfhe::PortClass::Shared, 2, -1, "", qb);
    const auto r = cv.check();
    check(!r.ok() && r.shared_agreed == 0, "two fields that disagree conflict");
  }
  {
    vfhe::ChainVerifier cv;  // no field recorded: the member-count rule stands
    cv.observe(7, 0, "bind.bits.0", vfhe::PortDir::Out, {1, 0},
               vfhe::PortClass::Shared);
    cv.observe(7, 1, "bind.bits.0", vfhe::PortDir::Out, {1, 0},
               vfhe::PortClass::Shared);
    check(cv.check().shared_bound == 1, "field-less callers keep the old rule");
  }
}

void test_canonical() {
  std::cout << "canonical statements\n";
  using vfhe::verifier::first_noncanonical;
  const std::uint64_t p = 1107296257ull;
  check(first_noncanonical({0, 0, p - 1, 0}, p) == -1, "residues below p accepted");
  check(first_noncanonical({0, 0, p, 0}, p) == 1, "lo == p refused");
  check(first_noncanonical({5, 1}, p) == 0, "hi != 0 refused");
  check(first_noncanonical({1, 0}, 0) == 0, "unknown field refused");
}

void test_pubconst_write_once() {
  std::cout << "pubconst write-once\n";
  char tmpl[] = "/tmp/vfhe_pubconst_test_XXXXXX";
  const char *base = std::getenv("TMPDIR");
  std::string dir;
  if (base && *base) {
    std::string t = std::string(base) + "/vfhe_pubconst_test_XXXXXX";
    std::vector<char> buf(t.begin(), t.end());
    buf.push_back('\0');
    if (::mkdtemp(buf.data())) dir = buf.data();
  }
  if (dir.empty() && ::mkdtemp(tmpl)) dir = tmpl;
  check(!dir.empty(), "temp dir");
  if (dir.empty()) return;
  const std::uint64_t a[4] = {1, 2, 3, 4}, b[4] = {1, 2, 3, 5};
  using vfhe::PubConstOnce;
  const auto k = vfhe::PubConstKind::MpRotIdx;
  check(vfhe::pubconst_write_once(dir, "Lattigo", "e", k, 1, 4, a) == PubConstOnce::Written,
        "absent entry is written");
  check(vfhe::pubconst_write_once(dir, "Lattigo", "e", k, 1, 4, a) == PubConstOnce::Matched,
        "same value matches");
  check(vfhe::pubconst_write_once(dir, "Lattigo", "e", k, 1, 4, b) == PubConstOnce::Mismatch,
        "a different value is a mismatch");
  vfhe::PubConstEntry e;
  check(vfhe::pubconst_read(dir, "Lattigo", "e", e) && e.data.size() == 4 && e.data[3] == 4,
        "...and the stored entry was NOT overwritten");
  check(vfhe::pubconst_write_once(dir, "Lattigo", "e", vfhe::PubConstKind::MpHeader, 1, 4,
                                  a) == PubConstOnce::Mismatch,
        "a different kind under the same key is a mismatch");
  std::remove(vfhe::pubconst_path(dir, "Lattigo", "e").c_str());
  ::rmdir((dir + "/Lattigo").c_str());
  ::rmdir(dir.c_str());
}

}  // namespace

// The dropped prime, ONE derivation for the key plan and the verifier: the key's
// own _D token first, the sidecar's limb -> slot table second. The key plan used to
// compute "limb-0 slot index + mod_count" and baked rescale_dropped__Q2_60 on
// ToyBoot's hybrid chain, where the drop is Q15_28.
void test_dropped_prime_derivation() {
  std::cout << "dropped-prime derivation (key plan == verifier)\n";
  const auto sc = hybrid_plan();
  const auto plan = vfhe::build_crs_plan(sc);
  const std::string want = vfhe::make_crs_id("rescale_dropped", "Q15_28", 0, 1);
  const std::string wrong = vfhe::make_crs_id("rescale_dropped", "Q2_60", 0, 1);
  bool has_want = false, has_wrong = false;
  for (const auto &e : plan.entries) {
    has_want |= e.crs_id == want;
    has_wrong |= e.crs_id == wrong;
  }
  check(has_want && !has_wrong,
        "crs plan synthesizes the drop key for Q15_28, not Q2_60 (hybrid chain)");

  // A bootstrap rescale names its drop in the key: a 56-bit stage prime at a limb
  // no program row reaches.
  vfhe::SidecarPlan b;
  const std::uint32_t sub = vfhe::bootstrap_sub_op(3);
  const std::string tk = "RESCALE_U56" + vfhe::rescale_drop_token("Q41_56") +
                         "_LIMB_0_Q0_60";
  check(tk == "RESCALE_U56_DQ41x56_LIMB_0_Q0_60", "drop token spelling");
  check(vfhe::rescale_dropped_slot_from_topology_key(tk) == "Q41_56",
        "drop token parses back to the slot");
  check(vfhe::crs_field_slot_from_topology_key(tk) == "Q0_60",
        "drop token does not disturb the kept slot");
  const std::string id = vfhe::crs_id_from_topology_key(tk, 16);
  check(id == "rescale__Q0_60__u56dQ41x56__g1",
        "rescale crs id carries the dropped prime (got " + id + ")");
  check(id != vfhe::crs_id_from_topology_key(
                  "RESCALE_U56" + vfhe::rescale_drop_token("Q40_56") + "_LIMB_0_Q0_60",
                  15),
        "two drops of one width are different keys");
  b.entries.push_back(te(sub, 0, "rescale", tk, 16));
  b.rebuild_index();
  const auto vp = vfhe::verifier::build_verifier_plan(b);
  check(vp.dropped_prime.count(sub) &&
            vp.dropped_prime.at(sub) == vfhe::catalog_prime_for_slot("Q41_56"),
        "verifier takes the bootstrap drop from the key's _D token");
  const auto bplan = vfhe::build_crs_plan(b);
  bool drop56 = false;
  for (const auto &e : bplan.entries)
    drop56 |= e.crs_id == vfhe::make_crs_id("rescale_dropped", "Q41_56", 0, 1);
  check(drop56, "key plan takes the bootstrap drop from the key's _D token");
}

// ModUp boards record the factor limb their lift lands in, so the plan must file
// them there (it used to expect every one at limb 0); a mod-down P factor sits at
// its factor index L+v like any other factor.
void test_modup_moddown_limbs() {
  std::cout << "modup / moddown artifact limbs\n";
  vfhe::SidecarPlan p;
  const std::uint32_t mu = vfhe::bootstrap_sub_op(40), md = vfhe::bootstrap_sub_op(41);
  p.entries.push_back(te(mu, 0, "modup", "MODUP_C0_PROD_LIMB_0_Q0_60", 1));
  p.entries.push_back(te(mu, 0, "modup", "MODUP_C1_PROD_LIMB_0_Q0_60", 1));
  p.entries.push_back(te(mu, 1, "modup", "MODUP_C0_CONS_LIMB_1_Q14_28", 1));
  p.entries.push_back(te(mu, 1, "modup", "MODUP_C1_CONS_LIMB_1_Q14_28", 1));
  p.entries.push_back(te(mu, 17, "modup", "MODUP_C1_CONS_LIMB_17_P1_61", 1));
  p.entries.push_back(te(md, 0, "moddown", "MDP_L17_P4_C1_LIMB_0_Q0_60", 21));
  p.entries.push_back(te(md, 18, "moddown", "MDP_L17_P4_C1_LIMB_18_P2_61", 21));
  p.rebuild_index();
  auto vp = vfhe::verifier::build_verifier_plan(p);
  auto a = [&](std::uint32_t op, std::uint32_t limb, const std::string &tk,
               const std::string &slot, std::uint32_t mc) {
    return take(vp, art(false, op, limb, vfhe::crs_id_from_topology_key(tk, mc), slot, mc));
  };
  check(a(mu, 0, "MODUP_C0_PROD_LIMB_0_Q0_60", "Q0_60", 1) == MatchKind::Ok &&
            a(mu, 0, "MODUP_C1_PROD_LIMB_0_Q0_60", "Q0_60", 1) == MatchKind::Ok,
        "both producing boards at limb 0 (distinct keys, one coordinate)");
  check(a(mu, 1, "MODUP_C0_CONS_LIMB_1_Q14_28", "Q14_28", 1) == MatchKind::Ok &&
            a(mu, 1, "MODUP_C1_CONS_LIMB_1_Q14_28", "Q14_28", 1) == MatchKind::Ok,
        "consuming boards at their factor limb");
  check(a(mu, 17, "MODUP_C1_CONS_LIMB_17_P1_61", "P1_61", 1) == MatchKind::Ok,
        "the P-side lift at factor L+v");
  check(a(md, 18, "MDP_L17_P4_C1_LIMB_18_P2_61", "P2_61", 21) == MatchKind::Ok,
        "mod-down P factor planned and matched at L+v");
  check(missing(vp) == 1, "only the unproved Q factor is missing");
}


// ---- Pass B: the bootstrap wiring the composition check has to see -------------

// B1: the inner sum and the accumulate are ONE sub-op per op with a board per FACTOR
// limb (Q then P), so the plan files each board at its real limb; the split combine's
// two components are two PARTS of one crs_id; the BSGS lazy-QP output is its own
// port family and is rotated only for a BABY rotation.
void test_bootstrap_plan_rows() {
  std::cout << "bootstrap plan rows (inner sum / accumulate / combine parts)\n";
  vfhe::SidecarPlan p;
  const std::uint32_t lt = vfhe::bootstrap_sub_op(7), ks = vfhe::bootstrap_sub_op(8);
  // One inner sum: Q factors 0..1, P factors 2..3 (factor limb = Lq + v).
  p.entries.push_back(te(lt, 0, "lintrans", "LINTRANS_STEP1_N2_LIMB_0_Q0_60", 4));
  p.entries.push_back(te(lt, 1, "lintrans", "LINTRANS_STEP1_N2_LIMB_1_Q14_28", 4));
  p.entries.push_back(te(lt, 2, "lintrans", "LINTRANS_STEP1_N2_LIMB_2_P1_61", 4));
  p.entries.push_back(te(lt, 3, "lintrans", "LINTRANS_STEP1_N2_LIMB_3_P2_61", 4));
  // A conjugation key-switch: its two combine components share one crs_id.
  const std::string k0 = "MPKSC_L2_P2_D2_G16383_K0_LIMB_0_Q0_60";
  const std::string k1 = "MPKSC_L2_P2_D2_G16383_K1_LIMB_0_Q0_60";
  p.entries.push_back(te(ks, 0, "mpks_combine", k0, 4));
  p.entries.push_back(te(ks, 0, "mpks_combine", k1, 4));
  p.rebuild_index();
  auto vp = vfhe::verifier::build_verifier_plan(p);
  check(vp.inconsistencies.empty(), "per-limb inner sum + two-part combine plan is consistent");
  check(vp.count() == 6, "4 inner-sum boards + 2 combine parts planned (got " +
                             std::to_string(vp.count()) + ")");
  auto a = [&](std::uint32_t op, std::uint32_t limb, const std::string &tk,
               const std::string &slot, const std::string &part = "") {
    return take(vp, art(false, op, limb, vfhe::crs_id_from_topology_key(tk, 4), slot, 4,
                        part));
  };
  check(a(lt, 2, "LINTRANS_STEP1_N2_LIMB_2_P1_61", "P1_61") == MatchKind::Ok,
        "a P-basis inner-sum board is filed at its factor limb (2), in P1's field");
  check(a(lt, 0, "LINTRANS_STEP1_N2_LIMB_2_P1_61", "P1_61") != MatchKind::Ok,
        "the same board claimed at limb 0 (the old per-prime dump) is refused");
  check(vfhe::crs_id_from_topology_key(k0, 4) == vfhe::crs_id_from_topology_key(k1, 4),
        "the two combine components share one crs_id (one key)");
  check(vfhe::verifier::planned_artifact_part(k0) == "c0" &&
            vfhe::verifier::planned_artifact_part(k1) == "c1",
        "the component is the artifact part (c0 / c1)");
  check(a(ks, 0, k0, "Q0_60", "c0") == MatchKind::Ok &&
            a(ks, 0, k1, "Q0_60", "c1") == MatchKind::Ok,
        "both combine parts are planned and matched");
  check(a(ks, 0, k0, "Q0_60", "c0") != MatchKind::Ok,
        "one combine artifact cannot satisfy its part twice");
  check(a(lt, 1, "LINTRANS_STEP1_N2_LIMB_1_Q14_28", "Q14_28") == MatchKind::Ok &&
            a(lt, 3, "LINTRANS_STEP1_N2_LIMB_3_P2_61", "P2_61") == MatchKind::Ok &&
            missing(vp) == 1,
        "only the unpresented inner-sum limb is missing");

  // The lazy-QP output: rotated for a baby rotation (_G), never for a giant one.
  std::uint64_t gal = 0;
  check(vfhe::verifier::port_is_rotated("BABYC_L2_P2_D2_C0_G5_LIMB_0_Q0_60", "qp.0", gal) &&
            gal == 5,
        "baby BABYC's qp port is placed through its Galois element");
  check(!vfhe::verifier::port_is_rotated("BABYC_L2_P2_D2_C0_A1_LIMB_0_Q0_60", "qp.0", gal),
        "giant BABYC's qp port is unrotated (the accumulate applies the rotation)");
  check(vfhe::verifier::port_is_rotated("MPKSC_L2_P2_D2_G5_K1_LIMB_0_Q0_60", "out.1", gal) &&
            !vfhe::verifier::port_is_rotated("MPKSC_L2_P2_D2_G5_K1_LIMB_0_Q0_60", "in0.1", gal),
        "the combine rotates its out, not its input");
  check(vfhe::crs_id_from_topology_key("BABYC_L2_P2_D2_C0_A1_LIMB_0_Q0_60", 4) !=
            vfhe::crs_id_from_topology_key("BABYC_L2_P2_D2_C0_G5_LIMB_0_Q0_60", 4),
        "the giant form (unit c_in on every factor) is a different key from the baby form");
  check(vfhe::crs_id_from_topology_key("BABYC_L2_P2_D2_C0_G5_LIMB_0_Q0_60", 4) ==
            vfhe::crs_id_from_topology_key("BABYC_L2_P2_D2_C0_G9_LIMB_0_Q0_60", 4),
        "the Galois element is not a key determinant of BABYC");
  check(vfhe::crs_id_from_topology_key("PMUL_C1_LIMB_0_Q0_60", 4) !=
            vfhe::crs_id_from_topology_key("PMUL_LIMB_0_Q0_60", 4),
        "a one-polynomial plaintext multiply (B3/B4) has its own key");
}

// The edge model the bootstrap needs: per-consumer-component edges, producer port
// families, and edges that bind only their limbs.
void test_component_edges() {
  std::cout << "component / role / limb-bounded edges\n";
  const std::uint32_t add = 10, ks = 11, pm = 12;
  const vfhe::PortValues v0 = {1, 0, 2, 0}, v1 = {3, 0, 4, 0}, z = {0, 0, 0, 0};
  // ModUp's output (c0 + ks0, ks1): the consumer's c0 from an add, c1 from a switch.
  auto run = [&](const vfhe::PortValues &c0, const vfhe::PortValues &c1) {
    vfhe::ChainVerifier cv;
    vfhe::ChainEdge e0{add, pm, 1, 1, -1, 0, ""};
    vfhe::ChainEdge e1{ks, pm, 1, 1, 1, 1, ""};
    cv.load_edges({e0, e1});
    cv.observe(add, 0, "out.0", vfhe::PortDir::Out, v0);
    cv.observe(ks, 0, "out.1", vfhe::PortDir::Out, v1);
    cv.observe(pm, 0, "in0.0", vfhe::PortDir::In, c0);
    cv.observe(pm, 0, "in0.1", vfhe::PortDir::In, c1);
    return cv;
  };
  {
    auto cv = run(v0, v1);
    const auto r = cv.check();
    check(r.ok() && r.matched == 2 && r.unobserved == 0 && cv.endpoints().empty(),
          "an operand assembled from two producers composes, both edges matched");
  }
  {
    auto cv = run(v0, v0);
    check(!cv.check().ok(), "substituting the key-switch half is a conflict");
  }
  // A key-switch's additive input (c0, 0): only c0 is a hand-off; c1 is an input
  // endpoint, pinned by the client as the structural zero it is.
  {
    vfhe::ChainVerifier cv;
    cv.load_edges({vfhe::ChainEdge{add, ks, 1, 2, 0, 0, ""}});
    cv.observe(add, 1, "out.0", vfhe::PortDir::Out, v0);
    cv.observe(ks, 1, "in0.0", vfhe::PortDir::In, v0);
    cv.observe(ks, 1, "in0.1", vfhe::PortDir::In, z);
    const auto r = cv.check();
    const auto eps = cv.endpoints();
    bool xnet = false;
    for (const auto &e : eps) xnet |= e.net == "x11:0.1@1" && e.is_input();
    check(r.ok() && r.conflicted == 0 && xnet,
          "an unbound consumer component resolves as the input x<op>:<slot>.<c>");
    std::map<std::string, vfhe::Expectation> ex;
    ex["x11:0.1@1"].vals = z;
    std::ostringstream sink;
    const auto pr = vfhe::verifier::pin_endpoints(cv, eps, ex, {}, {}, {}, sink, "t");
    check(pr.unpinned == 0 && pr.matched == 1 && pr.mismatched == 0,
          "the structural zero is PINNED by the client's record");
    ex["x11:0.1@1"].vals = v1;
    const auto bad = vfhe::verifier::pin_endpoints(cv, eps, ex, {}, {}, {}, sink, "t");
    check(bad.mismatched == 1, "a nonzero where the circuit has a structural zero MISMATCHES");
  }
  // An edge binds [0, limb_count): the P-basis half of a Q-only producer's value.
  {
    vfhe::ChainVerifier cv;
    cv.load_edges({vfhe::ChainEdge{pm, add, 1, 2, -1, -1, ""}});
    cv.observe(add, 3, "in0.0", vfhe::PortDir::In, z);
    bool x = false;
    for (const auto &e : cv.endpoints()) x |= e.net == "x10:0.0@3";
    check(x, "a consumer limb past the edge's limb_count is an unbound input, not the "
             "producer's net");
  }
  // Port families: a BABYC `qp` and the same op's combine `out` never share a net;
  // a MUL's `t` tensor binds its relinearization.
  {
    vfhe::ChainVerifier cv;
    const std::uint32_t kb = 20, lt2 = 21, mul = 22, rl = 23;
    cv.load_edges({vfhe::ChainEdge{kb, lt2, 1, 1, -1, -1, "qp"},
                   vfhe::ChainEdge{mul, rl, 1, 1, -1, -1, "t"},
                   vfhe::ChainEdge{mul, rl, 2, 1, 2, -1, "t"}});
    cv.observe(kb, 0, "qp.0", vfhe::PortDir::Out, v0);
    cv.observe(kb, 0, "out.0", vfhe::PortDir::Out, v1);  // a different quantity
    cv.observe(lt2, 0, "in0.0", vfhe::PortDir::In, v0);
    cv.observe(mul, 0, "t.0", vfhe::PortDir::Out, v0);
    cv.observe(mul, 0, "t.1", vfhe::PortDir::Out, v1);
    cv.observe(mul, 0, "t.2", vfhe::PortDir::Out, z);
    cv.observe(rl, 0, "in0.0", vfhe::PortDir::In, v0);
    cv.observe(rl, 0, "in0.1", vfhe::PortDir::In, v1);
    cv.observe(rl, 0, "in1.0", vfhe::PortDir::In, z);
    const auto r = cv.check();
    check(r.ok() && r.conflicted == 0 && r.matched == 3 && r.unobserved == 0,
          "qp and out are separate nets; t binds the relin's c_in and switched operand");
  }
  // .edges round trip of the new fields.
  {
    const std::string path = "/tmp/vbt_edges_" + std::to_string(::getpid());
    { std::ofstream o(path); o << "5 6 1 3 1 0 qp\n7 8 2 4 -1\nentry 9 1 2\n"; }
    vfhe::SidecarPlan sp;
    vfhe::BootstrapBoundary b;
    const auto n = vfhe::merge_bootstrap_edges(path, sp, &b);
    ::unlink(path.c_str());
    check(n == 2 && sp.chain_edges[0].consumer_component == 0 &&
              sp.chain_edges[0].producer_role == "qp" &&
              sp.chain_edges[1].consumer_component == -1 &&
              sp.chain_edges[1].producer_role.empty() && b.has_entry,
          ".edges carries consumer component and producer role (and old lines still parse)");
  }
}

// KS1's divide-by-P multiplier is DERIVED (the special prime from its P-factor mark),
// not left an unpinned constant.
void test_ks1_special_prime() {
  std::cout << "KS1 invp derivation\n";
  vfhe::SidecarPlan p;
  const std::uint32_t k1 = vfhe::bootstrap_sub_op(0);
  p.entries.push_back(te(k1, 0, "ks1", "KS1_L1_P1_D1_N8192_LIMB_0_Q0_60", 2));
  p.entries.push_back(te(k1, 1, "ks1", "KS1_L1_P1_D1_N8192_LIMB_1_P1_61", 2));
  const auto sp = vfhe::verifier::build_special_primes(p);
  check(sp.count(k1) && sp.at(k1) == vfhe::catalog_prime_for_slot("P1_61"),
        "KS1's special prime comes from its P-factor mark");
  vfhe::verifier::DerivedConstants dc;
  dc.special_prime = sp;
  vfhe::ProofMeta m;
  m.op_index = k1;
  m.limb_index = 0;
  m.p_int = vfhe::catalog_prime_for_slot("Q0_60");
  m.ports.valid = true;
  vfhe::ConnectPort port;
  port.name = "invp";
  port.cls = vfhe::PortClass::Constant;
  port.offset = 0;
  port.length = 1;
  m.ports.ports.push_back(port);
  m.statement_size = 1;
  const std::uint64_t want = vfhe::verifier::mod_inv_u64(
      vfhe::catalog_prime_for_slot("P1_61") % m.p_int, m.p_int);
  std::ostringstream err;
  check(vfhe::verifier::check_derived_constants(m, {want, 0}, dc, err) &&
            dc.recomputed_nets.count("k" + std::to_string(k1) + ":invp@0"),
        "KS1 invp == P^-1 mod q0 is recomputed (settled, no expectation needed)");
  check(!vfhe::verifier::check_derived_constants(m, {want + 1, 0}, dc, err),
        "a substituted KS1 invp is REJECTED");
}


// A PROGRAM relin under nP=2 special primes is planned as the split multi-P family
// at the multiply's op index (MarkVFHETraces emitMultiPRelin). Its keys carry the
// fused token (a different port map from the bootstrap's split boards), the
// combine's two components are two boards, and the range closers sit at limb 0.
void test_program_multip_relin_plan() {
  std::cout << "program multi-P relin plan rows\n";
  vfhe::SidecarPlan p;
  const char *slot[5] = {"Q0_60", "Q14_28", "Q15_28", "P1_61", "Q17_28"};
  for (unsigned di = 0; di < 2; ++di)
    for (unsigned fi = 0; fi < 5; ++fi)
      p.entries.push_back(te(1, fi, "mpks_digit",
                             "MPKSD_L3_P2_D2_I" + std::to_string(di) + "_T1_LIMB_" +
                                 std::to_string(fi) + "_" + slot[fi], 5));
  for (unsigned k = 0; k < 2; ++k)
    for (unsigned fi = 0; fi < 5; ++fi)
      p.entries.push_back(te(1, fi, "mpks_combine",
                             "MPKSC_L3_P2_D2_T1_K" + std::to_string(k) + "_LIMB_" +
                                 std::to_string(fi) + "_" + slot[fi], 5));
  p.entries.push_back(te(1, 0, "mpks_range_x", "MPRANGEX_L3_P2_D2_LIMB_0_Q0_60", 5));
  p.entries.push_back(te(1, 0, "mpks_range_d", "MPRANGED_L3_P2_D2_I0_LIMB_0_Q0_60", 5));
  p.entries.push_back(te(1, 0, "mpks_range_d", "MPRANGED_L3_P2_D2_I1_LIMB_0_Q0_60", 5));
  auto vp = vfhe::verifier::build_verifier_plan(p);
  check(vp.inconsistencies.empty(), "the rows plan without inconsistencies");
  check(vp.count() == 10 + 10 + 3, "every digit/combine/closer row is its own board");
  const auto &d0 = vp.boards[vfhe::verifier::PlanKey{false, 1, 3, std::string()}];
  bool dP = false;
  for (const auto &b : d0) dP |= b.crs_id == "mpks_digit__P1_61__L3p2d2i0t1__g1";
  check(dP, "the special-prime digit board is planned in P's field with the fused token");
  const auto &c1 = vp.boards[vfhe::verifier::PlanKey{false, 1, 4, std::string("c1")}];
  check(c1.size() == 1 && c1[0].crs_id == "mpks_combine__Q17_28__L3p2d2t1__g1",
        "the second special prime's combine board, component 1, is its own part");
  check(vfhe::mp_fused_tensor("MPKSD_L3_P2_D2_I0_T1_LIMB_0_Q0_60") &&
            !vfhe::mp_fused_tensor("MPKSD_L17_P4_D5_I0_G12289_LIMB_0_Q0_60"),
        "only the program's boards read the multiply's tensor");
  check(vfhe::crs_id_from_topology_key("MPKSD_L3_P2_D2_I0_T1_LIMB_0_Q0_60", 5) !=
            vfhe::crs_id_from_topology_key("MPKSD_L3_P2_D2_I0_LIMB_0_Q0_60", 5),
        "a fused board never shares a key (and its port map) with an unfused one");

  // Fused wiring on ONE op index: the multiply publishes its tensor t.<c>, the
  // combine reads t.0/t.1 and the diagonal digit board t.2, the combine publishes
  // out.<c>, and the next op reads that through its operand edge.
  const vfhe::PortValues c0 = {1, 0}, c1v = {2, 0}, c2 = {3, 0}, r0 = {4, 0}, r1 = {5, 0};
  auto run = [&](const vfhe::PortValues &seen_c2) {
    vfhe::ChainVerifier cv;
    cv.load_edges({vfhe::ChainEdge{1, 4, 1, 3, -1, -1, ""}});
    cv.observe(1, 0, "t.0", vfhe::PortDir::Out, c0);
    cv.observe(1, 0, "t.1", vfhe::PortDir::Out, c1v);
    cv.observe(1, 0, "t.2", vfhe::PortDir::Out, c2);
    cv.observe(1, 0, "t.0", vfhe::PortDir::In, c0);      // MPKSC c0
    cv.observe(1, 0, "t.1", vfhe::PortDir::In, c1v);     // MPKSC c1
    cv.observe(1, 0, "t.2", vfhe::PortDir::In, seen_c2); // MPKSD diagonal
    cv.observe(1, 0, "out.0", vfhe::PortDir::Out, r0);
    cv.observe(1, 0, "out.1", vfhe::PortDir::Out, r1);
    cv.observe(4, 0, "in0.0", vfhe::PortDir::In, r0);
    cv.observe(4, 0, "in0.1", vfhe::PortDir::In, r1);
    return cv;
  };
  {
    auto cv = run(c2);
    const auto r = cv.check();
    bool tensor_open = false;
    for (const auto &e : cv.endpoints()) tensor_open |= e.net.rfind("t1.", 0) == 0;
    check(r.ok() && !tensor_open,
          "the multiply's whole tensor is consumed in-op: no t1 endpoint is left");
  }
  check(!run(r0).check().ok(), "switching some other polynomial than c2 is a conflict");
}

// Edge-limb disposition: a rescale's dropped operand limb is CHECKED (its drop
// board reads it), a modswitch's dropped limb is DISCARDED (no board reads it), and
// only a limb no planned proof touches is UNPLANNED.
void test_limb_disposition() {
  std::cout << "edge-limb disposition\n";
  vfhe::SidecarPlan p;
  for (unsigned l = 0; l < 3; ++l) p.entries.push_back(te(4, l, "mulcp", "PMUL_LIMB_" + std::to_string(l) + "_Q0_60", 3));
  for (unsigned l = 0; l < 2; ++l) p.entries.push_back(te(5, l, "modswitch", "MODSWITCH_LIMB_" + std::to_string(l) + "_Q0_60", 2));
  p.entries.push_back(te(6, 0, "rescale", "RESCALE_U31_DQ14x28_LIMB_0_Q0_60", 1));
  for (unsigned l = 0; l < 2; ++l) p.entries.push_back(te(7, l, "mulcp", "PMUL_LIMB_" + std::to_string(l) + "_Q0_60", 2));
  p.chain_edges.push_back(vfhe::ChainEdge{4, 5, 1, 3, -1, -1, ""});
  p.chain_edges.push_back(vfhe::ChainEdge{5, 6, 1, 2, -1, -1, ""});
  p.chain_edges.push_back(vfhe::ChainEdge{7, 6, 1, 3, -1, -1, ""});  // over-named
  vfhe::ChainVerifier cv;
  cv.load_plan(p);
  using D = vfhe::ChainVerifier::LimbDisposition;
  check(cv.limb_disposition(p.chain_edges[0], 2) == D::Discarded,
        "the limb a modswitch drops is discarded, not unplanned");
  check(cv.limb_disposition(p.chain_edges[0], 1) == D::Checked, "a kept limb is checked");
  check(cv.limb_disposition(p.chain_edges[1], 1) == D::Checked,
        "a rescale's dropped limb is checked against its drop board");
  check(cv.limb_disposition(p.chain_edges[2], 2) == D::Unplanned,
        "a limb neither side plans stays unplanned");
}

// A shared key's .meta names ONE sibling instance; the verifier re-instantiates
// it for the matched board from PLAN coordinates only.
void test_instantiate_key_ports() {
  using namespace vfhe;
  using namespace vfhe::verifier;
  auto port = [](const std::string &n, PortDir d, std::size_t off, PortClass c,
                 const std::string &why = "") {
    ConnectPort p; p.name = n; p.dir = d; p.offset = off; p.length = 4; p.cls = c;
    p.pinned_by = why; return p;
  };
  VerifierPlan vp;
  vp.topologies_of_key["mpks_digit__X"] = {"MPKSD_A_I0_LIMB_0_Q0_60",
                                           "MPKSD_A_I0_G5_LIMB_0_Q0_60"};
  vp.topologies_of_key["mpks_combine__X"] = {"MPKSC_A_G5_K0_LIMB_0_Q0_60",
                                             "MPKSC_A_G5_K1_LIMB_0_Q0_60"};
  // Digit: the .meta was written by the G5 instance; the relin instance must read
  // its own evk net.
  ConnectSpec d;
  d.ports = {port("t.0.0", PortDir::Out, 0, PortClass::Boundary),
             port("evk[MPKSD_A_I0_G5_LIMB_0_Q0_60].d0.0", PortDir::In, 4, PortClass::Global)};
  connect_finalize(d, 8);
  PlannedBoard bd; bd.crs_id = "mpks_digit__X"; bd.topology = "MPKSD_A_I0_LIMB_0_Q0_60";
  ConnectSpec di = d;
  instantiate_key_ports(di, vp, bd, "");
  check(di.ports[1].name == "evk[MPKSD_A_I0_LIMB_0_Q0_60].d0.0" && di.valid &&
            di.layout_fnv != d.layout_fnv,
        "instantiate: sibling evk identity rewritten to the planned topology");
  // An identity this key does not serve is NOT rewritten (fails authentication).
  ConnectSpec dx = d;
  dx.ports[1].name = "evk[SOMETHING_ELSE].d0.0";
  connect_finalize(dx, 8);
  const std::uint64_t before = dx.layout_fnv;
  instantiate_key_ports(dx, vp, bd, "");
  check(dx.ports[1].name == "evk[SOMETHING_ELSE].d0.0" && dx.layout_fnv == before,
        "instantiate: a Global not naming a sibling topology is left alone");
  // A region board is never re-instantiated.
  PlannedBoard br = bd; br.region = true;
  ConnectSpec dr = d;
  instantiate_key_ports(dr, vp, br, "");
  check(dr.ports[1].name == d.ports[1].name, "instantiate: region boards untouched");
  // Combine: .meta written by the c1 board, artifact planned as c0.
  ConnectSpec c;
  c.ports = {port("t.0.1", PortDir::In, 0, PortClass::Boundary),
             port("in0.1", PortDir::In, 4, PortClass::Boundary),
             port("out.1", PortDir::Out, 8, PortClass::Boundary),
             port("prod", PortDir::In, 12, PortClass::Advice, "this board"),
             port("xbits.1.0", PortDir::In, 16, PortClass::Shared)};
  connect_finalize(c, 20);
  PlannedBoard bc; bc.crs_id = "mpks_combine__X"; bc.topology = "MPKSC_A_G5_K0_LIMB_0_Q0_60";
  ConnectSpec c0 = c;
  instantiate_key_ports(c0, vp, bc, "c0");
  check(c0.ports[0].name == "t.0.0" && c0.ports[1].name == "in0.0" &&
            c0.ports[2].name == "out.0" && c0.ports[3].name == "prod" &&
            c0.ports[4].name == "xbits.0.0" && c0.valid,
        "instantiate: combine component taken from the planned part");
  ConnectSpec c1 = c;
  instantiate_key_ports(c1, vp, bc, "c1");
  check(c1.layout_fnv == c.layout_fnv, "instantiate: matching component unchanged");
  // Ambiguous: two components named in one map -> left as recorded.
  ConnectSpec ca = c;
  ca.ports[1].name = "in0.0";
  connect_finalize(ca, 20);
  const std::uint64_t fa = ca.layout_fnv;
  instantiate_key_ports(ca, vp, bc, "c0");
  check(ca.layout_fnv == fa, "instantiate: an ambiguous component is not guessed");
}

int main() {
  test_program_multip_relin_plan();
  test_limb_disposition();
  test_bootstrap_plan_rows();
  test_component_edges();
  test_ks1_special_prime();
  test_dropped_prime_derivation();
  test_modup_moddown_limbs();
  test_plan_binding();
  test_galois();
  test_bound_net_lookup();
  test_shared_distinct_fields();
  test_canonical();
  test_pubconst_write_once();
  test_instantiate_key_ports();
  std::cout << (g_fail ? "FAILED: " : "all passed") << (g_fail ? std::to_string(g_fail) : "")
            << "\n";
  return g_fail ? 1 : 0;
}
