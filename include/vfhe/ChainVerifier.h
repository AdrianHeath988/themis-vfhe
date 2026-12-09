// ChainVerifier -- binds independently verified proofs into one program.
//
// Nothing in a single proof stops a server from feeding op B a value op A never
// produced. This class closes that gap OUTSIDE the SNARKs: every port is mapped
// to a NET, and all ports on a net must carry identical values. Substitution
// between two proved ops becomes a net conflict.

#ifndef VFHE_CHAIN_VERIFIER_H
#define VFHE_CHAIN_VERIFIER_H

#include "vfhe/ConnectSpec.h"
#include "vfhe/Sha256.h"
#include "vfhe/SidecarPlan.h"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <functional>
#include <ostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace vfhe {


using PortValues = std::vector<std::uint64_t>;

class ChainVerifier {
 public:
  struct Failure {
    std::uint32_t producer_op = 0, consumer_op = 0, operand = 0, limb = 0;
    std::string net;
    std::string reason;
  };
  struct Report {
    std::size_t edges = 0;
    std::size_t checked = 0;
    std::size_t matched = 0;
    std::size_t mismatched = 0;
    std::size_t unobserved = 0;
    // Edge-limbs the plan requires no producing proof for (static limb-count
    // model over-naming). NOT a finding, but reported so the walk's coverage
    // stays visible rather than quietly shrinking.
    std::size_t unplanned_limb = 0;
    // Edge-limbs a MODSWITCH consumer drops: limbs at or above its kept count, which
    // its board never reads (the switched-down ciphertext has no such limb), so the
    // producer's value there is discarded by construction. Counted apart from
    // `unplanned_limb` so that one only ever means "nobody was asked to look".
    std::size_t discarded_limb = 0;

    std::size_t aliased = 0;
    std::size_t nets = 0;
    std::size_t bound = 0;
    std::size_t agreed = 0;
    std::size_t conflicted = 0;
    std::size_t dangling = 0;
    std::size_t unresolved = 0;

    std::size_t padding = 0;

    std::size_t inputs = 0;
    std::size_t outputs = 0;
    std::size_t constants = 0;
    std::size_t shared = 0;
    std::size_t shared_bound = 0;
    std::size_t shared_agreed = 0;
    std::set<std::uint32_t> shared_untied_ops;

    std::vector<Failure> failures;
    bool ok() const { return mismatched == 0 && conflicted == 0; }
  };

  enum class EndpointKind {
    Input,
    Output,
    Constant,
  };
  struct Endpoint {
    std::string net;
    EndpointKind kind = EndpointKind::Input;
    std::uint32_t op = 0;
    std::uint32_t limb = 0;
    std::uint32_t comp = 0;
    std::uint32_t operand = 0;
    const PortValues *vals = nullptr;
    bool is_input() const { return kind == EndpointKind::Input; }
  };

  static std::string evk_pad_split(const std::string &port,
                                   std::uint32_t mod_count) {
    if (mod_count == 0 || port.rfind("evk[", 0) != 0) return port;
    const std::size_t rb = port.find(']');
    if (rb == std::string::npos || rb + 2 >= port.size() || port[rb + 1] != '.')
      return port;
    const std::size_t ds = rb + 2;
    const std::size_t de = port.find('.', ds);
    if (de == std::string::npos || de == ds) return port;
    std::uint64_t J = 0;
    for (std::size_t i = ds; i < de; ++i) {
      if (!std::isdigit(static_cast<unsigned char>(port[i]))) return port;
      J = J * 10u + static_cast<std::uint64_t>(port[i] - '0');
    }
    if (J < mod_count) return port;
    return "evkpad[" + port.substr(4);
  }

  static std::string evk_net(const std::string &port, std::uint32_t limb,
                             std::uint32_t mod_count) {
    return "g:" + evk_pad_split(port, mod_count) + "@" + std::to_string(limb);
  }

  void load_plan(const SidecarPlan &plan) {
    load_edges(plan.chain_edges);
    region_members_.clear();
    region_board_len_.clear();
    aliased_operands_.clear();
    planned_limbs_.clear();
    // WHICH LIMBS THE PLAN ACTUALLY REQUIRES A PROOF FOR, per op.
    //
    // The declared-edge walk used to iterate l in [0, e.limb_count) with no bound,
    // and counted every limb whose producer-out / consumer-in ports did not co-occur
    // as `unobserved` -- a hard ACCEPT blocker. But limb_count comes from the
    // compiler's STATIC limb-count model, which the plan side already concedes can
    // name limbs the ciphertext turns out not to have: vfhe_verify_tool skips
    // planned entries with limb_index >= mod_count for exactly that reason.
    //
    // The two sides disagreeing is a FALSE REJECT: no proof is missing (`MISSING: 0`)
    // and every co-occurring edge matches, yet the run cannot ACCEPT. Measured on the
    // zkopenfhe corpus: 406 declared edges, 402 checked, 402 matched, 4 unobserved,
    // and those 4 are limbs the plan never asked anyone to prove.
    //
    // So bound the walk by the same authority the plan side uses. This CANNOT hide an
    // unproved hand-off: the set is built from the SIDECAR, which is the compiler's
    // own output authored at setup, not anything the prover supplies -- a prover
    // cannot shrink it to make an edge stop being checked. And a limb the plan
    // declares but no artifact proves is still caught, as MISSING, from the plan side.
    for (const auto &e : plan.entries) planned_limbs_[e.op_index].insert(e.limb_index);
    // A RESCALE's operand has mod_count+1 limbs, and the top one -- the limb it
    // drops -- is proved too: by the producing-side DROP board, which the verifier
    // plan requires at artifact limb mod_count (VerifierPlan.h, part "drop") and
    // whose `in0.<c>` ports read exactly that operand limb. It is a plan-derived
    // board like any other, so its limb is a planned consumer limb: the hand-off
    // into it is CHECKED, not waved through as unplanned.
    modswitch_keep_.clear();
    for (const auto &e : plan.entries) {
      if (e.limb_index == 0 && e.topology_key.rfind("RESCALE_", 0) == 0)
        planned_limbs_[e.op_index].insert(e.mod_count);
      if (e.op_kind == "modswitch") {
        auto &k = modswitch_keep_[e.op_index];
        k = std::max<std::uint32_t>(k, e.mod_count);
      }
    }

    for (const auto &e : plan.entries) {
      if (e.region_id < 0 || e.region_member_index < 0) continue;
      auto &v = region_members_[static_cast<std::uint32_t>(e.region_id)];
      const std::size_t j = static_cast<std::size_t>(e.region_member_index);
      if (v.size() <= j) v.resize(j + 1, kNoOp);
      v[j] = e.op_index;
      auto &len = region_board_len_[static_cast<std::uint32_t>(e.region_id)];
      len = std::max<std::size_t>(
          len, std::max<std::size_t>(
                   j + 1, static_cast<std::size_t>(
                              e.region_board_members > 0 ? e.region_board_members
                                                         : 0)));
    }
    for (const auto &e : plan.entries) {
      if (e.region_id < 0 || e.region_member_src.empty()) continue;
      const std::string &s = e.region_member_src;
      std::uint32_t slot = 0;
      for (std::size_t i = 0; i <= s.size(); ++slot) {
        const std::size_t d = s.find('.', i);
        const std::size_t end = d == std::string::npos ? s.size() : d;
        if (end > i && std::isdigit(static_cast<unsigned char>(s[i])))
          aliased_operands_.insert({e.op_index, slot});
        if (d == std::string::npos) break;
        i = d + 1;
      }
    }
  }

  void load_edges(const std::vector<ChainEdge> &edges) {
    edges_ = edges;
    producer_of_.clear();
    for (const ChainEdge &e : edges_) {
      ProducerRef r;
      r.op = e.producer_op_index;
      r.comp = e.producer_component;
      r.cons_comp = e.consumer_component;
      r.prefix = role_prefix(e.producer_role);
      r.limbs = e.limb_count;
      auto &v = producer_of_[{e.consumer_op_index, e.consumer_operand}];
      // One edge per (consumer, operand, consumer component): a later declaration
      // for the same slot REPLACES the earlier one, exactly as the single-entry map
      // this used to be did.
      bool replaced = false;
      for (auto &x : v)
        if (x.cons_comp == r.cons_comp) { x = r; replaced = true; break; }
      if (!replaced) v.push_back(r);
    }
  }

  // The net prefix of a producer port family (ChainEdge::producer_role).
  static char role_prefix(const std::string &role) {
    if (role == "t") return 't';
    if (role == "qp") return 'w';
    return 'v';
  }

  bool empty() const { return edges_.empty() && nets_.empty(); }

  // `region_id` and `part` complete the DISPATCH COORDINATE, beyond (op, limb,
  // mod_count). Defaulted so a caller that has none -- a unit test building nets by
  // hand -- is unchanged; a real verifier passes the artifact's, and gets conflicts
  // that name which axis their members differ on.
  //
  // `p_int` is the prime of the field the observing proof lives in. It decides
  // whether a SHARED net is tied across primes at all (see check()); 0 = unknown,
  // which never counts as a field of its own.
  // observe() = commit(prepare(...)). prepare() is the expensive half -- parse the
  // port, resolve the net name, digest Global values -- and touches no shared state
  // (part ids take their own lock), so a caller may run it on many threads at once.
  // commit() is the cheap half that inserts into the net table and is NOT
  // thread-safe; commit_all() commits a whole batch in parallel, sharded by net.
  struct Prepared;
  void observe(std::uint32_t op_index, std::uint32_t limb,
               const std::string &port, PortDir dir, PortValues vals,
               PortClass cls = PortClass::Boundary,
               std::uint32_t mod_count = 0, std::int32_t region_id = -1,
               const std::string &part = std::string(),
               std::uint64_t p_int = 0);
  Prepared prepare(std::uint32_t op_index, std::uint32_t limb,
                   const std::string &port, PortDir dir, PortValues vals,
                   PortClass cls = PortClass::Boundary,
                   std::uint32_t mod_count = 0, std::int32_t region_id = -1,
                   const std::string &part = std::string(),
                   std::uint64_t p_int = 0) const;
  void commit(Prepared &&p);
  // Commit a batch, in order within each net. Each net lives in exactly one shard,
  // so shards commit concurrently and are merged afterwards; the result is the
  // same as committing the batch serially in the given order.
  void commit_all(std::vector<Prepared> &&all, unsigned shards);

  std::vector<Endpoint> endpoints() const {
    std::vector<Endpoint> out;
    for (const auto &kv : nets_) {
      const NetState &ns = kv.second;
      if (ns.members.empty()) continue;
      const bool global = ns.members[0].kind == 'g';
      if (!global && ns.members.size() != 1) continue;
      const MemberRef &m = ns.members[0];
      Endpoint e;
      e.net = kv.first;
      if (m.kind == 's') continue;
      e.kind = (m.kind == 'k' || m.kind == 'g') ? EndpointKind::Constant
               : m.kind == 'i'                     ? EndpointKind::Input
                                                   : EndpointKind::Output;
      e.op = m.owner;
      e.limb = m.limb;
      e.comp = m.comp;
      e.operand = m.kind == 'i' ? m.slot + 1u : 0u;
      e.vals = &ns.vals;
      out.push_back(std::move(e));
    }
    return out;
  }

  // A NET BY NAME, whatever its multiplicity. endpoints() lists only the nets that
  // nothing else binds; a record in --expect can also name a net that IS bound -- a
  // program result some later op consumes -- and the client's own value must then
  // equal what every member carries. `conflict` means the members already disagree
  // among themselves, so no single record can equal all of them.
  struct NetView {
    bool found = false;
    bool conflict = false;
    std::size_t members = 0;
    char kind = 0;
    std::uint32_t owner = 0;
    const PortValues *vals = nullptr;
  };
  NetView net(const std::string &name) const {
    NetView v;
    const auto it = nets_.find(name);
    if (it == nets_.end() || it->second.members.empty()) return v;
    v.found = true;
    v.conflict = it->second.conflict;
    v.members = it->second.members.size();
    v.kind = it->second.members[0].kind;
    v.owner = it->second.members[0].owner;
    v.vals = &it->second.vals;
    return v;
  }

  Report check() const {
    Report r;

    r.unresolved = unresolved_;
    r.padding = padding_;
    r.nets = nets_.size();
    for (const auto &kv : nets_) {
      const NetState &ns = kv.second;
      // A SHARED value is tied only if it is restated in at least two DISTINCT
      // fields. Two restatements in one prime compare the same residue twice and
      // say nothing about the integer both are supposed to be reductions of --
      // which is the whole point of the cross-prime tie (NTT is a bijection, so a
      // maintenance proof with an untied advice admits any claimed result).
      const bool is_shared = !ns.members.empty() && ns.members[0].kind == 's';
      bool shared_tied = false;
      if (is_shared) {
        ++r.shared;
        // A caller that records no field at all (the in-process prover chain, the
        // older unit tests) keeps the member-count rule; the independent verifier
        // always passes the artifact's p_int, so for it the field rule applies.
        std::set<std::uint64_t> fields;
        for (const MemberRef &m : ns.members)
          if (m.p_int != 0) fields.insert(m.p_int);
        shared_tied = ns.members.size() >= 2 && (fields.empty() || fields.size() >= 2);
        if (!shared_tied) r.shared_untied_ops.insert(ns.members[0].owner);
      }
      if (ns.members.size() < 2) {
        if (ns.conflict) {
          ++r.conflicted;
          r.failures.push_back(
              {ns.members[0].owner, ns.bad.owner, ns.bad.slot + 1u,
               ns.members[0].limb, kv.first,
               (ns.width_mismatch ? std::string("re-proved port width differs")
                                  : std::string("port re-proved with different "
                                                "contents")) +
                   conflict_kind(ns.members[0], ns.bad)});
          continue;
        }
        ++r.dangling;
        switch (ns.members[0].kind) {
          case 'k': ++r.constants; break;
          case 's': break;
          case 'i': ++r.inputs;    break;
          default:  ++r.outputs;   break;
        }
        continue;
      }
      ++r.bound;
      if (shared_tied) ++r.shared_bound;
      if (!ns.conflict) {
        ++r.agreed;
        if (shared_tied) ++r.shared_agreed;
        continue;
      }
      ++r.conflicted;
      const MemberRef &ref = ns.members[0];
      const MemberRef &prod = ref.kind == 'i' ? ns.bad : ref;
      const MemberRef &cons = ref.kind == 'i' ? ref : ns.bad;
      r.failures.push_back(
          {prod.owner, cons.owner, cons.slot + 1u, ref.limb, kv.first,
           (ns.width_mismatch ? std::string("port width differs")
                              : std::string("ports on one net disagree")) +
               conflict_kind(ref, ns.bad)});
    }

    for (const ChainEdge &e : edges_) {
      const std::uint32_t limbs = e.limb_count ? e.limb_count : 1u;
      const std::uint32_t slot =
          e.consumer_operand ? e.consumer_operand - 1u : 0u;
      // Only meaningful when a plan was loaded; an edges-only client (load_edges
      // without load_plan) keeps the old unbounded behaviour rather than silently
      // skipping everything.
      const auto pl = planned_limbs_.find(e.producer_op_index);
      const bool have_plan = pl != planned_limbs_.end() && !pl->second.empty();
      // The consumer bounds it too: a modswitch consumer proves only the limbs it
      // keeps, so the producer's upper limbs are discarded, not handed off.
      const auto cl = planned_limbs_.find(e.consumer_op_index);
      const bool have_cplan = cl != planned_limbs_.end() && !cl->second.empty();
      for (std::uint32_t l = 0; l < limbs; ++l) {
        if (limb_disposition(e, l) == LimbDisposition::Discarded) {
          ++r.discarded_limb;
          continue;
        }
        if ((have_plan && pl->second.count(l) == 0) ||
            (have_cplan && cl->second.count(l) == 0)) {
          // The plan requires no proof to PRODUCE this limb, or none to CONSUME it,
          // so there is no hand-off here to observe. Counted, never folded into
          // `matched` -- an edge-limb the walk stopped looking at has to stay visible.
          ++r.unplanned_limb;
          continue;
        }
        const bool alias =
            aliased_operands_.count({e.consumer_op_index, slot}) != 0;
        const EdgeLimbState st = edge_limb(e, l);
        const bool any = st.observed, all_ok = st.ok;
        ++r.edges;
        if (!any) { ++r.unobserved; continue; }
        ++r.checked;
        if (alias) ++r.aliased;
        if (all_ok) ++r.matched; else ++r.mismatched;
      }
    }
    return r;
  }

  // ONE DECLARED EDGE AT ONE LIMB: observed iff some component's net carries both
  // the producer's output and the consumer's input for that slot (and component,
  // for a component-specific edge); ok iff none of those nets conflicts. This is the
  // exact test check() counts with -- exposed so a per-family report tallies the
  // same thing the verdict does.
  struct EdgeLimbState {
    bool observed = false;
    bool ok = true;
  };
  EdgeLimbState edge_limb(const ChainEdge &e, std::uint32_t l) const {
    EdgeLimbState st;
    const std::uint32_t slot = e.consumer_operand ? e.consumer_operand - 1u : 0u;
    const bool alias = aliased_operands_.count({e.consumer_op_index, slot}) != 0;
    const char pfx = role_prefix(e.producer_role);
    for (std::uint32_t c = 0; c < kMaxComponents; ++c) {
      // A component-specific edge speaks for its own component only.
      if (e.consumer_component >= 0 &&
          c != static_cast<std::uint32_t>(e.consumer_component))
        continue;
      const std::uint32_t pc = e.producer_component >= 0
                                   ? static_cast<std::uint32_t>(e.producer_component)
                                   : c;
      const auto it = nets_.find(std::string(1, pfx) +
                                 std::to_string(e.producer_op_index) + "." +
                                 std::to_string(pc) + "@" + std::to_string(l));
      if (it == nets_.end()) continue;
      bool has_out = false, has_in = false;
      for (const MemberRef &m : it->second.members) {
        if ((m.kind == 'o' || m.kind == 't') && m.owner == e.producer_op_index)
          has_out = true;
        if (m.kind == 'i' && m.owner == e.consumer_op_index && m.slot == slot &&
            (e.consumer_component < 0 || m.comp == c))
          has_in = true;
      }
      if (!has_out || !(has_in || alias)) continue;
      st.observed = true;
      if (it->second.conflict) st.ok = false;
    }
    return st;
  }

  // HOW MANY TIMES EACH NET IS CARRIED, and how wide it is.
  //
  // The agreement check needs a net to appear at least twice -- that is the whole
  // mechanism. What it does NOT need is for every occurrence to be TRANSMITTED: the
  // verifier compares them, so n occurrences of an equal value cost (n-1) times the
  // width in redundant payload. This exposes the n and the width; what the redundancy
  // is worth in bytes depends on the codec block the port landed in, so the caller
  // prices it rather than this header guessing.
  //
  // Advice is absent by construction: observe() returns before recording it, because
  // no net compares an advice wire. Its bytes are therefore NOT redundant under this
  // measure, whatever else they are.
  struct NetUse {
    std::string net;
    char kind = 0;             // 'k' Constant, 's' Shared, 'g' Global, else Boundary
    std::size_t members = 0;   // occurrences across the artifact set
    // STATEMENT ELEMENTS per occurrence, not words. PortValues carries {lo,hi} per
    // element (collect_port_observations pushes both), so the stored width is twice
    // the element count and reporting it raw doubles every figure derived from it.
    std::size_t elems = 0;
  };

  std::vector<NetUse> net_uses() const {
    std::vector<NetUse> out;
    out.reserve(nets_.size());
    for (const auto &kv : nets_) {
      if (kv.second.members.empty()) continue;
      NetUse u;
      u.net = kv.first;
      u.kind = kv.second.members[0].kind;
      u.members = kv.second.members.size();
      u.elems = kv.second.raw_elems / 2;  // {lo,hi} pairs -> elements
      out.push_back(std::move(u));
    }
    return out;
  }

  std::size_t observation_count() const {
    std::size_t n = 0;
    for (const auto &kv : nets_) n += kv.second.members.size();
    return n;
  }

  std::size_t value_bytes() const {
    std::size_t n = 0;
    for (const auto &kv : nets_) n += kv.second.vals.size() * sizeof(std::uint64_t);
    return n;
  }

 private:
  static constexpr std::uint32_t kNoOp = 0xffffffffu;
  static constexpr std::uint32_t kMaxComponents = 4;

  std::uint32_t part_id_of(const std::string &p) const {
    static std::mutex mu;  // prepare() runs on many threads
    std::lock_guard<std::mutex> lk(mu);
    for (std::size_t i = 0; i < part_names_.size(); ++i)
      if (part_names_[i] == p) return static_cast<std::uint32_t>(i);
    part_names_.push_back(p);
    return static_cast<std::uint32_t>(part_names_.size() - 1);
  }

  struct MemberRef {
    std::uint32_t owner = 0;
    char kind = 0;
    std::uint32_t slot = 0;
    std::uint32_t comp = 0;
    std::uint32_t limb = 0;
    // THE DISPATCH COORDINATE -- the axes a KEY is deliberately shared across.
    // Carried per member to tell a NAMING bug from a SUBSTITUTION.
    //
    // Two members disagreeing on a net is either "one name is covering two
    // different honest values" or "the server changed its story". Those need
    // opposite responses and were indistinguishable: every conflict read the same,
    // and the §3c batching bug ("digit J disagrees between op 7 at mod_count 5 and
    // exactly the op whose mod_count is J") had to be reconstructed by hand.
    //
    // With the coordinate recorded the discriminator is mechanical. Members that
    // differ in SOME axis mean the net name failed to encode an axis its key is
    // shared along; members agreeing on every axis mean a real disagreement about
    // one value. Every key-sharing optimisation adds an axis, so this keeps up with
    // them instead of being retrofitted once per discovery.
    std::uint32_t mod_count = 0;  // blueprint level bucket / Lq
    std::int32_t region_id = -1;  // region board segmentation
    std::uint32_t part_id = 0;    // index into part_names_ ("", "drop", "dig0"...)
    std::uint64_t p_int = 0;      // the observing proof's field (0 = unknown)
  };

  // WHICH AXIS DO THESE TWO MEMBERS DIFFER ON?
  //
  // Empty => they agree on every axis, so the net name is not the problem and the
  // two proofs genuinely disagree about one value: a substitution, or a prover
  // bug. Non-empty => one name is covering two contexts the key is shared across,
  // which is a NAMING defect, not a dishonest server. The two demand opposite
  // responses, and without this they printed identically.
  std::string coord_delta(const MemberRef &a, const MemberRef &b) const {
    std::string d;
    auto add = [&d](const std::string &s) {
      if (!d.empty()) d += ", ";
      d += s;
    };
    if (a.limb != b.limb)
      add("limb " + std::to_string(a.limb) + " vs " + std::to_string(b.limb));
    if (a.mod_count != b.mod_count)
      add("mod_count " + std::to_string(a.mod_count) + " vs " +
          std::to_string(b.mod_count));
    if (a.region_id != b.region_id)
      add("region " + std::to_string(a.region_id) + " vs " +
          std::to_string(b.region_id));
    if (a.part_id != b.part_id) {
      const std::string &pa = a.part_id < part_names_.size()
                                  ? part_names_[a.part_id] : std::string();
      const std::string &pb = b.part_id < part_names_.size()
                                  ? part_names_[b.part_id] : std::string();
      add("part '" + pa + "' vs '" + pb + "'");
    }
    return d;
  }

  // The verdict a conflict deserves, appended to its reason.
  std::string conflict_kind(const MemberRef &ref, const MemberRef &bad) const {
    const std::string d = coord_delta(ref, bad);
    if (d.empty())
      return " [same dispatch coordinate — a real disagreement about one value]";
    return " [differs in " + d +
           " — one net name is covering two contexts its key is shared across; "
           "this is a NAMING bug, not a substitution]";
  }

  struct NetState {
    PortValues vals;
    std::vector<MemberRef> members;
    MemberRef bad;
    bool has_ref = false;
    bool conflict = false;
    bool width_mismatch = false;
    // Elements ONE occurrence of this net carries, captured before observe() may
    // replace vals with a digest. `vals.size()` is the wrong source for a cost
    // question: a Global is digested down to a few words, so reading the width off
    // the stored values would price the boards with the heaviest duplication as if
    // they were the lightest.
    std::size_t raw_elems = 0;
    // Observation keys (op/limb/dir/port) already counted as members of this net.
    // A key always resolves to the same net, so this is exactly a global seen-set,
    // stored where it is used -- which lets shards commit without a shared set.
    std::vector<std::string> seen_keys;
  };

 public:
  struct Prepared {
    enum class Kind : std::uint8_t { Drop, Unresolved, Padding, Net };
    Kind kind = Kind::Drop;
    std::string seen_key, net, port;
    std::uint32_t op = 0, limb = 0;
    PortClass cls{};
    MemberRef mr;
    PortValues vals;
    std::size_t raw_elems = 0;
  };

 private:
  template <class Nets, class Seen>
  static void commit_net(Prepared &&p, Nets &nets, Seen &seen);

  struct PortRef {
    int member = -1;
    char kind = 0;
    std::uint32_t slot = 0;
    std::uint32_t comp = 0;
    std::uint32_t limb = 0;
    bool limb_override = false;
    std::uint32_t sub = 0;
    bool has_sub = false;
    std::string konst;
    bool qp = false;
    bool ok = false;
  };

  static bool all_digits(const std::string &s, std::size_t from = 0) {
    if (from >= s.size()) return false;
    for (std::size_t i = from; i < s.size(); ++i)
      if (s[i] < '0' || s[i] > '9') return false;
    return true;
  }

  static PortRef parse_port(const std::string &s) {
    PortRef p;
    std::string body = s;
    const std::size_t at = s.find('@');
    if (at != std::string::npos) {
      if (!all_digits(s, at + 1)) return p;
      p.limb = static_cast<std::uint32_t>(std::strtoul(s.c_str() + at + 1,
                                                       nullptr, 10));
      p.limb_override = true;
      body = s.substr(0, at);
    }
    std::vector<std::string> tok;
    for (std::size_t i = 0; i <= body.size();) {
      const std::size_t d = body.find('.', i);
      const std::size_t end = d == std::string::npos ? body.size() : d;
      tok.push_back(body.substr(i, end - i));
      if (d == std::string::npos) break;
      i = d + 1;
    }
    std::size_t i = 0;
    if (!tok.empty() && tok[0].size() > 1 && tok[0][0] == 'm' &&
        all_digits(tok[0], 1)) {
      p.member = static_cast<int>(std::strtol(tok[0].c_str() + 1, nullptr, 10));
      i = 1;
    }
    if (i >= tok.size()) return p;
    const std::string &role = tok[i];
    if (role == "out") p.kind = 'o';
    else if (role == "qp") {
      // The lazy QP-basis output of a BSGS rotation (BabyCombine): an OUTPUT, on
      // its own net family so it never meets the same key-switch's Q-basis `out`.
      p.kind = 'o';
      p.qp = true;
    }
    else if (role == "t") p.kind = 't';
    else if (role == "pt" || role == "qlast" || role == "invq") {
      p.kind = 'k';
      p.konst = role;
    }
    else if (role.size() > 2 && role[0] == 'i' && role[1] == 'n' &&
             all_digits(role, 2)) {
      p.kind = 'i';
      p.slot = static_cast<std::uint32_t>(std::strtoul(role.c_str() + 2,
                                                       nullptr, 10));
    } else return p;
    ++i;
    if (i + 1 < tok.size()) {
      if (p.kind != 't' || !all_digits(tok[i]) || !all_digits(tok[i + 1]))
        return p;
      p.sub = static_cast<std::uint32_t>(std::strtoul(tok[i].c_str(), nullptr, 10));
      p.has_sub = true;
      p.comp =
          static_cast<std::uint32_t>(std::strtoul(tok[i + 1].c_str(), nullptr, 10));
    } else if (i < tok.size()) {
      if (!all_digits(tok[i])) return p;
      p.comp = static_cast<std::uint32_t>(std::strtoul(tok[i].c_str(), nullptr,
                                                       10));
    }
    p.ok = true;
    return p;
  }

  std::string net_of(const PortRef &pr, std::uint32_t owner,
                     std::uint32_t proof_limb) const {
    const std::uint32_t limb = pr.limb_override ? pr.limb : proof_limb;
    std::string net;
    if (pr.kind == 'o') {
      net = (pr.qp ? "w" : "v") + std::to_string(owner);
    } else if (pr.kind == 't') {
      net = "t" + std::to_string(owner);
      if (pr.has_sub) net += ":" + std::to_string(pr.sub);
    } else if (pr.kind == 'k') {
      net = "k" + std::to_string(owner) + ":" + pr.konst;
      return net + "@" + std::to_string(limb);
    } else if (pr.kind == 'g') {
      return "g:" + pr.konst + "@" + std::to_string(limb);
    } else if (pr.kind == 's') {
      return "s" + std::to_string(owner) + ":" + pr.konst;
    } else {
      const ProducerRef *r = producer_for(owner, pr.slot + 1u, pr.comp, limb);
      if (r == nullptr)
        net = "x" + std::to_string(owner) + ":" + std::to_string(pr.slot);
      else {
        net = std::string(1, r->prefix) + std::to_string(r->op);
        // The edge may name WHICH component of the producer this operand carries,
        // for the consumers that read one component of a multi-component result
        // rather than a whole ciphertext (a key-switch reads only the polynomial it
        // decomposes). The sentinel -1 keeps the ordinary rule -- component index
        // matches across the hand-off -- so every pre-existing edge is unchanged.
        if (r->comp >= 0)
          return net + "." + std::to_string(r->comp) + "@" + std::to_string(limb);
      }
    }
    return net + "." + std::to_string(pr.comp) + "@" + std::to_string(limb);
  }

  static std::string key(std::uint32_t op, std::uint32_t limb,
                         const std::string &port, PortDir dir) {
    return std::to_string(op) + "/" + std::to_string(limb) + "/" +
           port_dir_name(dir) + "/" + port;
  }

  std::vector<ChainEdge> edges_;
  // The producing op, and which of its components this operand carries (-1 =
  // whatever component the consumer's own port names; see ChainEdge).
  struct ProducerRef {
    std::uint32_t op = 0;
    std::int32_t comp = -1;
    // Which consumer component the edge binds (-1 = all), the producer's net
    // family ('v' out, 't' tensor, 'w' lazy QP) and how many limbs it binds.
    std::int32_t cons_comp = -1;
    char prefix = 'v';
    std::uint32_t limbs = 0;
  };
  std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<ProducerRef>>
      producer_of_;

  // THE PRODUCER OF ONE CONSUMER WIRE: (op, operand slot, component, limb).
  //
  // A component-specific edge wins over a whole-ciphertext one. An edge binds the
  // limbs [0, limb_count) and no others: a consumer limb past it -- the P-basis half
  // of an operand whose producer runs in Q only, say -- is NOT the producer's value
  // (the producer publishes nothing there), so it resolves as an unbound input
  // (`x<op>:<slot>`) that the client must pin, rather than as a producer net only
  // the consumer is ever on. limb_count 0 is the legacy "unbounded".
  const ProducerRef *producer_for(std::uint32_t cons, std::uint32_t operand,
                                  std::uint32_t comp, std::uint32_t limb) const {
    const auto it = producer_of_.find({cons, operand});
    if (it == producer_of_.end()) return nullptr;
    const ProducerRef *generic = nullptr, *specific = nullptr;
    for (const auto &r : it->second) {
      if (r.cons_comp < 0) generic = &r;
      else if (static_cast<std::uint32_t>(r.cons_comp) == comp) specific = &r;
    }
    const ProducerRef *r = specific ? specific : generic;
    if (r && r->limbs != 0 && limb >= r->limbs) return nullptr;
    return r;
  }
  std::map<std::uint32_t, std::vector<std::uint32_t>> region_members_;
  std::map<std::uint32_t, std::size_t> region_board_len_;
  std::set<std::pair<std::uint32_t, std::uint32_t>> aliased_operands_;
  // op_index -> the limb indices the sidecar declares a proof for.
  std::map<std::uint32_t, std::set<std::uint32_t>> planned_limbs_;
  // modswitch op -> the limb count it keeps (its entries' mod_count).
  std::map<std::uint32_t, std::uint32_t> modswitch_keep_;

 public:
  enum class LimbDisposition { Checked, Discarded, Unplanned };
  // How the edge walk treats edge-limb `l`: a limb a modswitch consumer drops is
  // DISCARDED (no board reads it, by construction); a limb no planned proof
  // produces or consumes is UNPLANNED; everything else is CHECKED.
  LimbDisposition limb_disposition(const ChainEdge &e, std::uint32_t l) const {
    const auto ms = modswitch_keep_.find(e.consumer_op_index);
    if (ms != modswitch_keep_.end() && l >= ms->second) return LimbDisposition::Discarded;
    const auto pl = planned_limbs_.find(e.producer_op_index);
    const auto cl = planned_limbs_.find(e.consumer_op_index);
    if ((pl != planned_limbs_.end() && !pl->second.empty() && !pl->second.count(l)) ||
        (cl != planned_limbs_.end() && !cl->second.empty() && !cl->second.count(l)))
      return LimbDisposition::Unplanned;
    return LimbDisposition::Checked;
  }

 private:
  std::map<std::string, NetState> nets_;
  std::set<std::string> seen_;
  // Interned `part` strings. One per distinct value ("", "drop", "dig0", "comb",
  // "xrange"), so a MemberRef stays a fixed-size POD -- there is one of these per
  // observed port and a large program has millions.
  mutable std::vector<std::string> part_names_{std::string()};
  std::size_t unresolved_ = 0;
  std::size_t padding_ = 0;
};

inline void ChainVerifier::observe(std::uint32_t op_index, std::uint32_t limb,
                                   const std::string &port, PortDir dir,
                                   PortValues vals, PortClass cls,
                                   std::uint32_t mod_count, std::int32_t region_id,
                                   const std::string &part, std::uint64_t p_int) {
  commit(prepare(op_index, limb, port, dir, std::move(vals), cls, mod_count,
                 region_id, part, p_int));
}

inline ChainVerifier::Prepared ChainVerifier::prepare(
    std::uint32_t op_index, std::uint32_t limb, const std::string &port,
    PortDir dir, PortValues vals, PortClass cls, std::uint32_t mod_count,
    std::int32_t region_id, const std::string &part, std::uint64_t p_int) const {
  Prepared r;
  r.op = op_index;
  r.limb = limb;
  r.port = port;
  r.cls = cls;
  r.seen_key = key(op_index, limb, port, dir);
  r.raw_elems = vals.size();
  PortRef pr = parse_port(port);
  if (cls == PortClass::Advice) return r;  // Kind::Drop
  if (cls == PortClass::Constant || cls == PortClass::Shared) {
    pr.ok = true;
    pr.kind = cls == PortClass::Constant ? 'k' : 's';
    pr.konst = port;
    pr.limb_override = false;
  }
  if (cls == PortClass::Global) {
    pr.ok = true;
    pr.kind = 'g';
    pr.konst = evk_pad_split(port, mod_count);
    pr.limb_override = false;
    vals = digest_values(vals);
  }
  if (!pr.ok) {
    r.kind = Prepared::Kind::Unresolved;
    return r;
  }
  std::uint32_t owner = op_index;
  if (pr.member >= 0) {
    const auto it = region_members_.find(op_index);
    const std::size_t j = static_cast<std::size_t>(pr.member);
    if (it == region_members_.end() || j >= it->second.size() ||
        it->second[j] == kNoOp) {
      const auto bit = region_board_len_.find(op_index);
      r.kind = (bit != region_board_len_.end() && j < bit->second)
                   ? Prepared::Kind::Padding
                   : Prepared::Kind::Unresolved;
      return r;
    }
    owner = it->second[j];
  }
  r.mr = MemberRef{owner,
                   pr.kind,
                   pr.slot,
                   pr.comp,
                   pr.limb_override ? pr.limb : limb,
                   mod_count,
                   region_id,
                   part_id_of(part),
                   p_int};
  r.net = net_of(pr, owner, limb);
  r.vals = std::move(vals);
  r.kind = Prepared::Kind::Net;
  return r;
}

template <class Nets, class Seen>
inline void ChainVerifier::commit_net(Prepared &&p, Nets &nets, Seen &) {
  static const char *const dbg = std::getenv("HECATE_VFHE_NET_DEBUG");
  const MemberRef &mr = p.mr;
  if (dbg && *dbg == '2' && p.net.size() > 7 &&
      p.net.compare(p.net.size() - 7, 7, ".bits.0") == 0) {
    std::string s;
    for (auto v : p.vals) s += (v ? '1' : '0');
    std::fprintf(stderr, "  [netdbg2] %-24s owner=%u limb=%u %s\n",
                 p.net.c_str(), mr.owner, mr.limb, s.c_str());
  }
  NetState &ns = nets[p.net];
  bool repeat = false;
  for (const auto &k : ns.seen_keys)
    if (k == p.seen_key) { repeat = true; break; }
  if (!repeat) ns.seen_keys.push_back(std::move(p.seen_key));
  if (ns.raw_elems == 0) ns.raw_elems = p.raw_elems;
  if (!repeat) ns.members.push_back(mr);
  if (!ns.has_ref) {
    ns.vals = std::move(p.vals);
    ns.has_ref = true;
    return;
  }
  if (ns.conflict) return;
  if (p.vals.size() != ns.vals.size()) {
    ns.conflict = ns.width_mismatch = true;
    ns.bad = mr;
  } else if (p.vals != ns.vals) {
    ns.conflict = true;
    ns.bad = mr;
    if (dbg && *dbg == '1') {
      std::size_t i = 0;
      while (i < p.vals.size() && p.vals[i] == ns.vals[i]) ++i;
      std::fprintf(stderr,
                   "  [netdbg] %s: ref(op %u limb %u) vs bad(op %u limb %u)"
                   " first differ at %zu: ref=%llu bad=%llu (n=%zu)\n",
                   p.net.c_str(), ns.members[0].owner, ns.members[0].limb,
                   mr.owner, mr.limb, i,
                   (unsigned long long)(i < p.vals.size() ? ns.vals[i] : 0),
                   (unsigned long long)(i < p.vals.size() ? p.vals[i] : 0),
                   p.vals.size());
    }
  }
}

inline void ChainVerifier::commit(Prepared &&p) {
  switch (p.kind) {
    case Prepared::Kind::Drop:
      return;
    case Prepared::Kind::Padding:
      ++padding_;
      return;
    case Prepared::Kind::Unresolved:
      if (unresolved_ < 16)
        std::fprintf(stderr,
                     "  [unresolved] op %u limb %u port '%s' (%s) matches no net — a "
                     "boundary wire nothing compares\n",
                     p.op, p.limb, p.port.c_str(), port_class_name(p.cls));
      else if (unresolved_ == 16)
        std::fprintf(stderr, "  [unresolved] ... further occurrences suppressed\n");
      ++unresolved_;
      return;
    case Prepared::Kind::Net:
      commit_net(std::move(p), nets_, seen_);
      return;
  }
}

inline void ChainVerifier::commit_all(std::vector<Prepared> &&all, unsigned shards) {
  // Sharding needs the table empty: a net already present would need its shard's
  // state merged into it rather than moved. Fall back to serial order then.
  if (shards <= 1 || !nets_.empty()) {
    for (auto &p : all) commit(std::move(p));
    return;
  }
  std::vector<std::vector<std::size_t>> idx(shards);
  const std::hash<std::string> h;
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].kind == Prepared::Kind::Net)
      idx[h(all[i].net) % shards].push_back(i);
    else
      commit(std::move(all[i]));  // counters and messages, in order
  }
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  const auto t1 = now();
  std::vector<std::map<std::string, NetState>> sn(shards);
  int unused_seen = 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (long s = 0; s < static_cast<long>(shards); ++s)
    for (const std::size_t i : idx[s]) commit_net(std::move(all[i]), sn[s], unused_seen);
  const auto t2 = now();
  // Pairwise tree merge: disjoint keys, so every node moves and nothing is copied;
  // log2(shards) rounds, each round's merges independent of one another.
  for (unsigned step = 1; step < shards; step *= 2) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (long i = 0; i < static_cast<long>(shards); i += 2 * step)
      if (i + step < shards) sn[i].merge(sn[i + step]);
  }
  nets_.swap(sn[0]);
  const auto t3 = now();
  std::fprintf(stderr, "[verify-timing] commit_all: %zu obs, shards=%u parallel=%.1fs merge=%.1fs nets=%zu\n",
               all.size(), shards, secs(t1, t2), secs(t2, t3), nets_.size());
}

inline void chain_print(std::ostream &os, const ChainVerifier::Report &r,
                        std::size_t observations) {
  os << "[chain] nets=" << r.nets << " bound=" << r.bound
     << " agreed=" << r.agreed << " conflicted=" << r.conflicted
     << " dangling=" << r.dangling << " (ports=" << observations;
  if (r.unresolved) os << ", " << r.unresolved << " unresolved";
  if (r.padding) os << ", " << r.padding << " padding";
  os << ")\n";
  if (r.shared)
    os << "[chain] cross-prime: " << r.shared_agreed << "/" << r.shared_bound
       << " shared value(s) agree across primes (" << r.shared
       << " seen, " << (r.shared - r.shared_bound)
       << " not restated in two distinct fields)\n";
  os << "[chain] endpoints: " << r.inputs << " input(s), " << r.outputs
     << " output(s), " << r.constants
     << " constant(s) -- UNPINNED unless compared against the caller's own\n"
        "[chain]            ciphertexts and the program's declared constants\n";
  os << "[chain] declared edges=" << r.edges << " checked=" << r.checked
     << " matched=" << r.matched << " (" << r.aliased
     << " aliased in-board) mismatched=" << r.mismatched
     << " unobserved=" << r.unobserved
     << " unplanned_limb=" << r.unplanned_limb
     << " discarded_by_modswitch=" << r.discarded_limb << "\n";
  for (const auto &f : r.failures)
    os << "[chain] BROKEN net " << f.net << ": op" << f.producer_op << " -> op"
       << f.consumer_op << ".in" << (f.operand ? f.operand - 1u : 0u)
       << " limb " << f.limb << ": " << f.reason << "\n";
  if (!r.ok())
    os << "[chain] UNSOUND: " << r.conflicted << " net(s) and " << r.mismatched
       << " declared hand-off(s) do not hold\n";
  else if (r.bound == 0)
    os << "[chain] nothing bound -- every net had only one end proved\n";
}

}

#endif
