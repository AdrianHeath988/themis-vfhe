// ConnectSpec -- the port map that makes a proof's public statement addressable.
//   Boundary  agreement -- producer and consumer both carry it.
//   Constant  nobody inside the proof set can: one CRS serves every value, so
//             only the caller, against what the program declares. (pt, qlast,
//             invq, evk.)
//   Advice    this board's constraints or a neighbour's. `pinned_by` is mandatory
//             (connect_finalize rejects otherwise) and hashed into the layout: not
//             machine-checkable -- solvability is not a local question -- but it
//             cannot be claimed silently or changed later.
//   Shared    the same integer's bits restated in every sibling prime's field.
//             Residues differ per prime and can never agree, but BITS are 0/1
//             everywhere; this is what stops a maintenance proof being vacuous.
//   Global    a Constant keyed by the VALUE, not the op: its net drops the owner
//             so every proof reading one evk must agree (as a Constant it sat
//             alone -- 8,540 single-member nets nothing compared), and it is
//             stored as a digest (an evk port is ~1MB at N=2^16).

#ifndef VFHE_CONNECT_SPEC_H
#define VFHE_CONNECT_SPEC_H

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <istream>
#include <sstream>
#include <string>
#include <vector>

namespace vfhe {

enum class PortDir : std::uint8_t { In = 0, Out = 1 };

inline const char *port_dir_name(PortDir d) {
  return d == PortDir::In ? "in" : "out";
}

enum class PortClass : std::uint8_t {
  Boundary = 0,
  Constant = 1,
  Advice = 2,
  Shared = 3,
  Global = 4,
};

inline const char *port_class_name(PortClass c) {
  switch (c) {
    case PortClass::Boundary: return "boundary";
    case PortClass::Constant: return "constant";
    case PortClass::Advice:   return "advice";
    case PortClass::Shared:   return "shared";
    case PortClass::Global:   return "global";
  }
  return "?";
}

inline bool port_class_from_u8(std::uint8_t v, PortClass &out) {
  switch (v) {
    case 0: out = PortClass::Boundary; return true;
    case 1: out = PortClass::Constant; return true;
    case 2: out = PortClass::Advice;   return true;
    case 3: out = PortClass::Shared;   return true;
    case 4: out = PortClass::Global;   return true;
    default: return false;
  }
}

inline PortClass port_class_from_name(const std::string &n) {
  if (n == "constant") return PortClass::Constant;
  if (n == "advice") return PortClass::Advice;
  if (n == "shared") return PortClass::Shared;
  if (n == "global") return PortClass::Global;
  return PortClass::Boundary;
}

inline bool port_class_from_name(const std::string &n, PortClass &out) {
  if (n == "boundary") { out = PortClass::Boundary; return true; }
  if (n == "constant") { out = PortClass::Constant; return true; }
  if (n == "advice")   { out = PortClass::Advice;   return true; }
  if (n == "shared")   { out = PortClass::Shared;   return true; }
  if (n == "global")   { out = PortClass::Global;   return true; }
  return false;
}

inline bool port_dir_from_name(const std::string &n, PortDir &out) {
  if (n == "in")  { out = PortDir::In;  return true; }
  if (n == "out") { out = PortDir::Out; return true; }
  return false;
}

struct ConnectPort {
  std::string name;
  PortDir dir = PortDir::In;
  std::size_t offset = 0;
  std::size_t length = 0;
  PortClass cls = PortClass::Boundary;
  std::string pinned_by;
  std::vector<std::uint32_t> perm;
};

struct PortGap {
  std::size_t offset = 0;
  std::size_t length = 0;
};

struct ConnectSpec {
  std::vector<ConnectPort> ports;
  std::size_t primary_input_size = 0;
  std::uint64_t layout_fnv = 0;
  bool valid = false;

  bool total = false;
  std::vector<PortGap> gaps;
  std::vector<PortGap> overlaps;

  // THE AXES THIS KEY IS DELIBERATELY SHARED ALONG.
  //
  // A CRS is reused across contexts on purpose -- one blueprint key serves every
  // level, one combine board every Galois element, one grouped board several region
  // shapes. Each such axis carries an obligation: either the net NAME varies along
  // it, or the port's value does not. Nothing recorded which axes a key claims, so
  // the obligation lived in someone's head and every violation (blueprint padding,
  // region segments, split-key-switch partials) was found by running.
  //
  // Vocabulary, matching what a verifier can observe per artifact:
  //   "level"    mod_count / Lq   -- blueprint bucketing
  //   "segment"  region_id        -- grouped region shapes
  //   "part"     sub-proof id     -- drop / dig<i> / comb / xrange
  //   "galois"   rotation offset  -- one combine board per element (not yet
  //                                 observable from ProofMeta; declared only)
  //   "constant" a public operand -- one CRS per shape, any value
  //
  // EMPTY MEANS UNDECLARED, not "shared along nothing". A verifier reports those
  // separately rather than treating silence as a claim -- the same reason
  // `pinned_by` is mandatory. Hashed into layout_fnv, so a declaration cannot be
  // changed without changing the key's identity.
  std::vector<std::string> shared_axes;

  std::size_t count(PortDir d) const {
    std::size_t n = 0;
    for (const auto &p : ports) n += (p.dir == d);
    return n;
  }
  std::size_t count(PortClass c) const {
    std::size_t n = 0;
    for (const auto &p : ports) n += (p.cls == c);
    return n;
  }
  const ConnectPort *find(const std::string &name) const {
    for (const auto &p : ports)
      if (p.name == name) return &p;
    return nullptr;
  }
};

inline std::uint64_t connect_layout_fnv(const ConnectSpec &s) {
  std::uint64_t h = 1469598103934665603ull;
  auto mix = [&h](std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= static_cast<unsigned char>(v >> (8 * i));
      h *= 1099511628211ull;
    }
  };
  auto mix_str = [&h](const std::string &t) {
    for (unsigned char c : t) { h ^= c; h *= 1099511628211ull; }
    h ^= 0xff; h *= 1099511628211ull;
  };
  mix(static_cast<std::uint64_t>(s.primary_input_size));
  for (const auto &p : s.ports) {
    mix_str(p.name);
    mix(static_cast<std::uint64_t>(p.dir));
    mix(static_cast<std::uint64_t>(p.offset));
    mix(static_cast<std::uint64_t>(p.length));
    mix(static_cast<std::uint64_t>(p.cls));
    mix_str(p.pinned_by);
  }
  // The sharing declaration is part of the key's identity for the same reason the
  // port classes are: it says how the key may be REUSED, which is a different
  // security story for the same bytes, and must not be editable in silence.
  for (const auto &a : s.shared_axes) mix_str(a);
  return h;
}

inline void connect_compute_coverage(ConnectSpec &s) {
  s.gaps.clear();
  s.overlaps.clear();
  std::vector<const ConnectPort *> by_off;
  by_off.reserve(s.ports.size());
  for (const auto &p : s.ports) by_off.push_back(&p);
  std::sort(by_off.begin(), by_off.end(),
            [](const ConnectPort *a, const ConnectPort *b) {
              return a->offset < b->offset;
            });
  std::size_t cursor = 0;
  bool out_of_range = false;
  for (const ConnectPort *p : by_off) {
    if (p->offset + p->length > s.primary_input_size) {
      out_of_range = true;
      s.overlaps.push_back({p->offset, p->length});
      continue;
    }
    if (p->offset > cursor)
      s.gaps.push_back({cursor, p->offset - cursor});
    else if (p->offset < cursor)
      s.overlaps.push_back({p->offset, cursor - p->offset});
    cursor = std::max(cursor, p->offset + p->length);
  }
  if (cursor < s.primary_input_size)
    s.gaps.push_back({cursor, s.primary_input_size - cursor});
  s.total = s.gaps.empty() && s.overlaps.empty() && !out_of_range &&
            cursor == s.primary_input_size;
}

inline std::string connect_coverage_report(const ConnectSpec &s) {
  std::string out = "statement=" + std::to_string(s.primary_input_size) +
                    " ports=" + std::to_string(s.ports.size()) + " (" +
                    std::to_string(s.count(PortClass::Boundary)) + " boundary, " +
                    std::to_string(s.count(PortClass::Constant)) + " constant, " +
                    std::to_string(s.count(PortClass::Advice)) + " advice, " +
                    std::to_string(s.count(PortClass::Shared)) + " shared)";
  if (s.total) return out + "  TOTAL";
  std::size_t uncovered = 0;
  for (const auto &g : s.gaps) uncovered += g.length;
  out += "  INCOMPLETE: " + std::to_string(uncovered) + " element(s) unclaimed";
  for (std::size_t i = 0; i < s.gaps.size() && i < 8; ++i)
    out += "\n    gap  [" + std::to_string(s.gaps[i].offset) + ", " +
           std::to_string(s.gaps[i].offset + s.gaps[i].length) + ")";
  if (s.gaps.size() > 8)
    out += "\n    ... " + std::to_string(s.gaps.size() - 8) + " more gaps";
  for (std::size_t i = 0; i < s.overlaps.size() && i < 8; ++i)
    out += "\n    OVERLAP [" + std::to_string(s.overlaps[i].offset) + ", " +
           std::to_string(s.overlaps[i].offset + s.overlaps[i].length) + ")";
  return out;
}

inline void connect_finalize(ConnectSpec &s, std::size_t primary_input_size) {
  s.primary_input_size = primary_input_size;
  s.valid = !s.ports.empty();
  for (const auto &p : s.ports) {
    if (p.length == 0 || p.offset + p.length > primary_input_size) s.valid = false;
    if ((p.cls == PortClass::Advice) != !p.pinned_by.empty()) s.valid = false;
  }
  {
    std::vector<const std::string *> names;
    names.reserve(s.ports.size());
    for (const auto &p : s.ports) names.push_back(&p.name);
    std::sort(names.begin(), names.end(),
              [](const std::string *a, const std::string *b) { return *a < *b; });
    for (std::size_t i = 1; i < names.size(); ++i)
      if (*names[i] == *names[i - 1]) { s.valid = false; break; }
  }
  connect_compute_coverage(s);
  s.layout_fnv = s.valid ? connect_layout_fnv(s) : 0;
}

inline std::string connect_serialize(const ConnectSpec &s) {
  std::string out;
  for (const auto &p : s.ports) {
    out += "port ";
    out += p.name;
    out += ' ';
    out += port_dir_name(p.dir);
    out += ' ';
    out += std::to_string(p.offset);
    out += ' ';
    out += std::to_string(p.length);
    out += ' ';
    out += port_class_name(p.cls);
    if (!p.pinned_by.empty()) { out += ' '; out += p.pinned_by; }
    out += '\n';
  }
  if (!s.shared_axes.empty()) {
    out += "shared_axes";
    for (const auto &a : s.shared_axes) { out += ' '; out += a; }
    out += '\n';
  }
  out += std::string("ports_total ") + (s.total ? "1" : "0") + "\n";
  out += "stmt_size " + std::to_string(s.primary_input_size) + "\n";
  out += "ports_n " + std::to_string(s.ports.size()) + "\n";
  out += "ports_fnv " + std::to_string(s.layout_fnv) + "\n";
  return out;
}

inline ConnectSpec connect_deserialize(std::istream &in) {
  ConnectSpec s;
  std::size_t declared_n = 0;
  bool saw_n = false, declared_total = false, saw_total = false;
  std::uint64_t stored_fnv = 0, stmt = 0;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string k;
    if (!(ls >> k)) continue;
    if (k == "port") {
      ConnectPort p;
      std::string dir, cls;
      std::uint64_t off = 0, len = 0;
      if (!(ls >> p.name >> dir >> off >> len >> cls)) { s.valid = false; return s; }
      if (!port_dir_from_name(dir, p.dir)) { s.valid = false; return s; }
      if (!port_class_from_name(cls, p.cls)) { s.valid = false; return s; }
      p.offset = static_cast<std::size_t>(off);
      p.length = static_cast<std::size_t>(len);
      std::string rest;
      std::getline(ls, rest);
      std::size_t b = rest.find_first_not_of(' ');
      if (b != std::string::npos) p.pinned_by = rest.substr(b);
      s.ports.push_back(std::move(p));
    } else if (k == "stmt_size") {
      ls >> stmt;
    } else if (k == "ports_n") {
      ls >> declared_n;
      saw_n = true;
    } else if (k == "shared_axes") {
      // Read BEFORE connect_finalize below, because layout_fnv is recomputed there
      // and the axes are mixed into it -- a .meta whose declaration was edited must
      // fail the fnv comparison rather than round-trip.
      std::string a;
      while (ls >> a) s.shared_axes.push_back(a);
    } else if (k == "ports_total") {
      int v = 0;
      ls >> v;
      declared_total = v != 0;
      saw_total = true;
    } else if (k == "ports_fnv") {
      ls >> stored_fnv;
    }
  }
  if (s.ports.empty() || !stmt) { s.valid = false; return s; }
  connect_finalize(s, static_cast<std::size_t>(stmt));
  if (saw_n && declared_n != s.ports.size()) s.valid = false;
  if (saw_total && declared_total != s.total) s.valid = false;
  if (stored_fnv && stored_fnv != s.layout_fnv) s.valid = false;
  return s;
}

}

#endif
