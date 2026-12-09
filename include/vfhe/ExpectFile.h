// The endpoint-expectation file: what `vfhe_verify_tool --expect` pins a program's
// unconstrained nets against. 
// never silent.

#ifndef VFHE_EXPECT_FILE_H
#define VFHE_EXPECT_FILE_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vfhe {

struct Expectation {
  std::vector<std::uint64_t> vals;
};

inline constexpr char kExpectMagic[8] = {'V', 'F', 'H', 'E', 'X', 'P', 'C', '\1'};

inline bool load_expectations_binary(const std::string &path,
                                     std::map<std::string, Expectation> &out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[sizeof(kExpectMagic)];
  in.read(magic, sizeof(magic));
  if (!in || std::memcmp(magic, kExpectMagic, sizeof(magic)) != 0) return false;
  std::uint32_t n = 0;
  in.read(reinterpret_cast<char *>(&n), sizeof(n));
  if (!in) return false;
  for (std::uint32_t i = 0; i < n; ++i) {
    std::uint32_t nl = 0;
    if (!in.read(reinterpret_cast<char *>(&nl), sizeof(nl)) || nl > (1u << 20))
      return false;
    std::string net(nl, '\0');
    if (nl && !in.read(&net[0], nl)) return false;
    std::uint64_t nv = 0;
    if (!in.read(reinterpret_cast<char *>(&nv), sizeof(nv))) return false;
    Expectation e;
    e.vals.resize(static_cast<std::size_t>(nv) * 2);
    if (nv && !in.read(reinterpret_cast<char *>(e.vals.data()),
                       static_cast<std::streamsize>(e.vals.size() *
                                                    sizeof(std::uint64_t))))
      return false;
    out[net] = std::move(e);
  }
  return true;
}

inline bool write_expectations(
    const std::string &path,
    const std::vector<std::pair<std::string, std::vector<std::uint64_t>>> &recs) {
  std::ofstream o(path, std::ios::binary | std::ios::trunc);
  if (!o) return false;
  o.write(kExpectMagic, sizeof(kExpectMagic));
  const std::uint32_t n = static_cast<std::uint32_t>(recs.size());
  o.write(reinterpret_cast<const char *>(&n), sizeof(n));
  for (const auto &r : recs) {
    const std::uint32_t nl = static_cast<std::uint32_t>(r.first.size());
    o.write(reinterpret_cast<const char *>(&nl), sizeof(nl));
    o.write(r.first.data(), nl);
    const std::uint64_t nv = r.second.size() / 2;
    o.write(reinterpret_cast<const char *>(&nv), sizeof(nv));
    o.write(reinterpret_cast<const char *>(r.second.data()),
            static_cast<std::streamsize>(r.second.size() *
                                         sizeof(std::uint64_t)));
  }
  return static_cast<bool>(o);
}

struct ExpectSet {
  std::string path;
  std::vector<std::pair<std::string, std::vector<std::uint64_t>>> recs;
  std::map<std::string, std::size_t> seen;
  bool fired = false;

  bool want() const { return !path.empty(); }

  static bool negtest(std::string &pat) {
    const char *v = std::getenv("HECATE_EXPECT_NEGTEST");
    if (!v || !*v || std::string_view(v) == "0") return false;
    pat = std::string_view(v) == "1" ? std::string() : std::string(v);
    return true;
  }

  void add(const std::string &net, std::vector<std::uint64_t> vals) {
    const auto it = seen.find(net);
    if (it != seen.end()) {
      if (recs[it->second].second != vals)
        std::cerr << "[expect] net " << net
                  << " recorded twice with DIFFERENT values -- the net name does "
                     "not identify its value; keeping the first\n";
      return;
    }
    std::string pat;
    if (!fired && !vals.empty() && negtest(pat) &&
        net.find(pat) != std::string::npos) {
      fired = true;
      vals[0] ^= 1;
      std::cerr << "[expect] NEGTEST: corrupting one word of " << net
                << " -- verify MUST report [MISMATCH] on it and REJECT\n";
    }
    seen.emplace(net, recs.size());
    recs.emplace_back(net, std::move(vals));
  }

  bool seed_from(const std::string &path) {
    std::map<std::string, Expectation> prior;
    if (!load_expectations_binary(path, prior)) return false;
    for (auto &kv : prior) {
      if (seen.count(kv.first)) continue;
      seen.emplace(kv.first, recs.size());
      recs.emplace_back(kv.first, std::move(kv.second.vals));
    }
    return true;
  }

  bool flush(const char *what) const {
    if (!want()) return true;
    if (recs.empty()) {
      std::cerr << "[expect] WARNING: " << what
                << " pinned no endpoints; whatever the prover presents for them "
                   "stands unchecked\n";
      return true;
    }
    if (!write_expectations(path, recs)) {
      std::cerr << "[expect] could not write " << path << "\n";
      return false;
    }
    std::cerr << "[expect] " << what << " pinned " << recs.size()
              << " endpoint(s) -> " << path << "\n";
    return true;
  }
};

}

#endif
