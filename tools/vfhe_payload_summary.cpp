// Sum what a proving run actually SENDS to the verifier.
//
// The runner's PAYLOAD line reports du(1) over the artifact directory, which answers
// "how much disk did this cost" -- not "how much crosses the wire". Every artifact
// records the split itself (ProofMeta::proof_bytes / ::statement_size), so read the
// headers and add them up per family.
//
// statement_size counts ELEMENTS, not bytes, and the bytes per element are no longer
// a constant: a v2 artifact records its own encoded length (StatementCodec.h picks a
// width per block, so a Boolean block costs an eighth of a byte per element and a
// 31-bit residue four bytes), while a v1 artifact spent a flat 16. So the byte figure
// comes from proof_meta_statement_bytes, not from a multiplication here -- getting
// that wrong would silently report the pre-change payload for post-change runs, which
// is the one error this tool exists to prevent.
//
// WITH KEY DIRS, it also splits the statement BY PORT CLASS. That answers the only
// question the totals cannot: whether the payload is Shared-port bit decompositions
// (the cross-prime binding, which a random-linear-combination boundary check could in
// principle collapse) or Boundary/Constant residues (which it could not). The two
// have the same units and opposite design implications, and 2.66-3.07 B/element on
// one benchmark against 0.53-0.61 on another says the mix is not stable across
// workloads -- so it has to be measured per corpus, not assumed from one.
//
// THE CLASSES COME FROM THE KEY, NEVER FROM THE ARTIFACT. v3 artifacts carry no port
// array at all, and for v1/v2 the verifier deliberately overwrites whatever the
// artifact claimed (vfhe_verify_tool.cpp, "THE MAP COMES FROM THE KEY, NEVER FROM THE
// PROOF") because an artifact-supplied map was forgeable while carrying the honest
// fnv. Reading the map from the key here is not just consistency with the verifier;
// it is the only source that means anything. A corpus whose keys are gone still gets
// its totals -- the breakdown is simply reported as unresolved rather than as zero.
//
// Build (standalone, no CMake target needed):
//   clang++ -std=c++17 -O2 -I include -I external/lattice-zksnark \
//     tools/vfhe_payload_summary.cpp -o build/bin/vfhe_payload_summary

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

#include "vfhe/ProofArtifact.h"

namespace fs = std::filesystem;

namespace {

struct Tally {
  std::uint64_t files = 0;
  std::uint64_t proof = 0;      // bytes
  std::uint64_t statement = 0;  // bytes, as encoded in the file
  std::uint64_t on_disk = 0;    // bytes, includes the header/ports map
  std::uint64_t elems = 0;      // statement elements, for bytes-per-element
  std::uint64_t legacy = 0;     // artifacts still in the v1 (16 B/element) format
};

// Per-class accumulators. Bytes are doubles because a block that straddles a class
// boundary is split in proportion to its elements and there is no integer answer;
// see attribute_artifact. Elements are exact.
struct ClassTally {
  double bytes[5] = {0, 0, 0, 0, 0};
  std::uint64_t elems[5] = {0, 0, 0, 0, 0};
  double unassigned_bytes = 0;   // statement not covered by any port (non-total map)
  std::uint64_t unassigned_elems = 0;
  double framing_bytes = 0;      // blob length header + per-block code bytes
  double mixed_bytes = 0;        // bytes attributed proportionally, not exactly
  std::uint64_t artifacts = 0;   // artifacts the breakdown covers
  std::uint64_t covered_stmt = 0;    // statement bytes the breakdown covers
  std::uint64_t no_key = 0;      // key not found / map unusable
  std::uint64_t no_key_stmt = 0;     // statement bytes those artifacts carry
  std::uint64_t recon_mismatch = 0;  // re-derived blob size != stmt_encoded_bytes
  // crs_id -> statement bytes, for the artifacts with no resolvable map. A COUNT OF
  // FILES IS THE WRONG ALARM: on the NN corpus 23 unresolved artifacts out of 114
  // reads like a rounding error and was in fact 91% of the payload, because one
  // region family carried 395 of the 435 MB. Report the bytes and name the boards.
  std::map<std::string, std::uint64_t> no_key_by_id;
};

const char *kClassName[5] = {"boundary", "constant", "advice", "shared", "global"};

// "rotate__Q19_28__off8__g1" -> "rotate"; region ids keep their hash so the three
// region families stay distinguishable.
std::string family_of(const std::string &crs_id) {
  const auto us = crs_id.find("__");
  if (us == std::string::npos) return crs_id;
  const std::string head = crs_id.substr(0, us);
  if (head.rfind("region_", 0) == 0) return head;
  return head;
}

std::string gb(std::uint64_t b) {
  char buf[64];
  if (b >= (1ull << 30))
    std::snprintf(buf, sizeof buf, "%.2f GB", double(b) / 1073741824.0);
  else if (b >= (1ull << 20))
    std::snprintf(buf, sizeof buf, "%.2f MB", double(b) / 1048576.0);
  else
    std::snprintf(buf, sizeof buf, "%.2f KB", double(b) / 1024.0);
  return buf;
}

std::string gbd(double b) {
  return gb(b < 0 ? 0 : static_cast<std::uint64_t>(b + 0.5));
}

// ---------------------------------------------------------------- key resolution

std::vector<std::string> g_key_dirs;

bool file_exists(const std::string &p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// Same layout rule as the verifier: <keydir>/<backend>/<crs_id>.crs, with the older
// flat <keydir>/<crs_id>.crs tried second, first hit across dirs wins.
std::string resolve_key_path(const vfhe::ProofMeta &m) {
  for (const std::string &d : g_key_dirs) {
    if (!m.backend.empty()) {
      const std::string p = d + "/" + m.backend + "/" + m.crs_id + ".crs";
      if (file_exists(p)) return p;
    }
    const std::string p = d + "/" + m.crs_id + ".crs";
    if (file_exists(p)) return p;
  }
  return std::string();
}

// One parse per distinct key, not per artifact: a run emits hundreds of proofs
// against a handful of boards, and these maps run to 65k+ ports.
const vfhe::ConnectSpec *key_map_cached(const vfhe::ProofMeta &m) {
  static std::map<std::string, vfhe::ConnectSpec> cache;
  const std::string path = resolve_key_path(m);
  if (path.empty()) return nullptr;
  auto it = cache.find(path);
  if (it == cache.end()) {
    std::ifstream in(path + ".meta");
    vfhe::ConnectSpec s = in ? vfhe::connect_deserialize(in) : vfhe::ConnectSpec{};
    it = cache.emplace(path, std::move(s)).first;
  }
  return it->second.valid ? &it->second : nullptr;
}

// ---------------------------------------------------------------- attribution

// Bytes per class for one artifact.
//
// A PORT IS A RANGE OF ELEMENTS; A BLOCK IS A RANGE OF BYTES. The two do not line up,
// because StatementCodec picks one width per 1024-element block from the widest
// element in it. So the honest unit of attribution is the block: count how many of
// its elements belong to each class and split its bytes in that proportion. Where a
// block lies wholly inside one class -- which the codec header notes is the common
// case, the shared runs being ~1.5M elements against a 1024-element block -- the
// split is exact. Where it straddles, it is not, and those bytes are tallied
// separately so the reader gets an error bar instead of a false precision.
//
// THE CODES ARE RE-DERIVED, NOT READ. stmt_encode chooses the narrowest code that
// represents each block (sc_choose), so decoding an artifact and re-choosing
// reproduces the writer's own codes. That is an inference, and the format explicitly
// permits non-minimal encodings, so the reconstructed blob size is checked against
// the artifact's recorded stmt_encoded_bytes and a disagreement is counted and
// reported rather than quietly mis-attributed.
void attribute_artifact(const vfhe::ProofMeta &m,
                        const std::vector<std::uint64_t> &lohi,
                        const vfhe::ConnectSpec &spec, ClassTally &ct) {
  const std::size_t n = static_cast<std::size_t>(m.statement_size);
  if (n == 0 || lohi.size() / 2 != n) return;

  // 5 = unassigned. connect_finalize enforces exact tiling when spec.total, but a
  // non-total map is legal and its gaps must not be silently folded into a class.
  std::vector<std::uint8_t> cls(n, 5u);
  for (const auto &p : spec.ports) {
    if (p.offset >= n) continue;
    const std::size_t end = p.length > n - p.offset ? n : p.offset + p.length;
    const std::uint8_t c = static_cast<std::uint8_t>(p.cls);
    for (std::size_t i = p.offset; i < end; ++i) cls[i] = c;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (cls[i] < 5u) ct.elems[cls[i]]++;
    else ct.unassigned_elems++;
  }

  // v1 has no blocks: a flat 16 bytes per element, so attribution is exact and needs
  // no reconstruction at all.
  if (!vfhe::proof_format_codes_statement(m.format_version)) {
    for (std::size_t i = 0; i < n; ++i) {
      if (cls[i] < 5u) ct.bytes[cls[i]] += 16.0;
      else ct.unassigned_bytes += 16.0;
    }
    ct.artifacts++;
    return;
  }

  double recon = static_cast<double>(vfhe::kStmtBlobHeaderBytes);
  ct.framing_bytes += static_cast<double>(vfhe::kStmtBlobHeaderBytes);

  for (std::size_t base = 0; base < n; base += vfhe::kStmtBlockElems) {
    const std::size_t count =
        (n - base < vfhe::kStmtBlockElems) ? (n - base) : vfhe::kStmtBlockElems;
    const vfhe::StmtCode c =
        vfhe::detail::sc_choose(lohi.data() + 2 * base, count);
    const double payload =
        static_cast<double>(vfhe::detail::sc_block_bytes(c, count));
    recon += 1.0 + payload;          // one code byte, then the block
    ct.framing_bytes += 1.0;

    std::size_t per[6] = {0, 0, 0, 0, 0, 0};
    for (std::size_t i = 0; i < count; ++i) per[cls[base + i]]++;

    std::size_t present = 0;
    for (std::size_t k = 0; k < 6; ++k) present += per[k] ? 1 : 0;
    if (present > 1) ct.mixed_bytes += payload;

    if (payload > 0.0) {
      const double share = payload / static_cast<double>(count);
      for (std::size_t k = 0; k < 5; ++k)
        if (per[k]) ct.bytes[k] += share * static_cast<double>(per[k]);
      if (per[5]) ct.unassigned_bytes += share * static_cast<double>(per[5]);
    }
  }

  if (static_cast<std::uint64_t>(recon + 0.5) != m.stmt_encoded_bytes)
    ct.recon_mismatch++;
  ct.artifacts++;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <artifact-dir> [crs_key_dir ...]\n"
                 "  With key dirs, also splits the statement by port class.\n"
                 "  Classes are read from each key's .meta, as the verifier reads\n"
                 "  them -- an artifact's own port array is not a trustworthy\n"
                 "  source and v3 artifacts do not carry one.\n",
                 argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  for (int i = 2; i < argc; ++i) g_key_dirs.push_back(argv[i]);
  const bool want_classes = !g_key_dirs.empty();

  std::map<std::string, Tally> by_family;
  Tally total;
  ClassTally ct;
  std::uint64_t unreadable = 0;

  for (const auto &e : fs::recursive_directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    if (e.path().extension() != vfhe::kProofArtifactExt) continue;

    // Header-only unless the class pass is on: reading every statement over a
    // gigabyte-scale corpus is affordable for an offline breakdown and pure waste
    // for the totals, which the headers already answer.
    vfhe::ProofMeta m;
    std::vector<std::uint64_t> lohi;
    bool ok = want_classes
                  ? vfhe::read_proof_artifact(e.path().string(), m, &lohi, nullptr)
                  : vfhe::read_proof_artifact_header(e.path().string(), m);
    if (!ok) {
      ++unreadable;
      continue;
    }
    const std::uint64_t stmt_bytes = vfhe::proof_meta_statement_bytes(m);
    const std::uint64_t disk = std::uint64_t(fs::file_size(e.path()));
    const std::uint64_t legacy =
        m.format_version == vfhe::kProofArtifactVersionLegacy ? 1u : 0u;

    Tally &t = by_family[family_of(m.crs_id)];
    t.files++;
    t.proof += m.proof_bytes;
    t.statement += stmt_bytes;
    t.on_disk += disk;
    t.elems += m.statement_size;
    t.legacy += legacy;

    total.files++;
    total.proof += m.proof_bytes;
    total.statement += stmt_bytes;
    total.on_disk += disk;
    total.elems += m.statement_size;
    total.legacy += legacy;

    if (want_classes) {
      if (const vfhe::ConnectSpec *spec = key_map_cached(m)) {
        attribute_artifact(m, lohi, *spec, ct);
        ct.covered_stmt += stmt_bytes;
      } else {
        ct.no_key++;
        ct.no_key_stmt += stmt_bytes;
        ct.no_key_by_id[m.crs_id] += stmt_bytes;
      }
    }
  }

  std::printf("%-28s %7s %14s %14s %14s\n", "family", "proofs", "proof", "statement",
              "on-disk");
  for (const auto &kv : by_family) {
    std::printf("%-28s %7llu %14s %14s %14s\n", kv.first.c_str(),
                (unsigned long long)kv.second.files, gb(kv.second.proof).c_str(),
                gb(kv.second.statement).c_str(), gb(kv.second.on_disk).c_str());
  }
  std::printf("%-28s %7llu %14s %14s %14s\n", "TOTAL",
              (unsigned long long)total.files, gb(total.proof).c_str(),
              gb(total.statement).c_str(), gb(total.on_disk).c_str());

  std::printf("\nclient-bound payload (proof + statement): %s\n",
              gb(total.proof + total.statement).c_str());
  std::printf("statement: %llu elements at %.3f bytes/element\n",
              (unsigned long long)total.elems,
              total.elems ? double(total.statement) / double(total.elems) : 0.0);
  std::printf("bytes: proof=%llu statement=%llu total=%llu on_disk=%llu\n",
              (unsigned long long)total.proof, (unsigned long long)total.statement,
              (unsigned long long)(total.proof + total.statement),
              (unsigned long long)total.on_disk);

  if (want_classes) {
    double covered = ct.framing_bytes + ct.unassigned_bytes;
    for (std::size_t k = 0; k < 5; ++k) covered += ct.bytes[k];

    const double cov_pct =
        total.statement ? 100.0 * double(ct.covered_stmt) / double(total.statement)
                        : 0.0;
    std::printf("\nstatement by port class\n");
    std::printf("COVERAGE: %llu of %llu artifact(s), %s of %s statement bytes"
                " (%.1f%%)\n",
                (unsigned long long)ct.artifacts, (unsigned long long)total.files,
                gb(ct.covered_stmt).c_str(), gb(total.statement).c_str(), cov_pct);
    if (cov_pct < 99.0)
      std::printf("  the shares below describe THAT SUBSET, not the corpus\n");
    std::printf("%-12s %14s %8s %16s %10s\n", "class", "bytes", "share", "elements",
                "B/elem");
    for (std::size_t k = 0; k < 5; ++k) {
      if (!ct.elems[k] && ct.bytes[k] < 0.5) continue;
      std::printf("%-12s %14s %7.1f%% %16llu %10.3f\n", kClassName[k],
                  gbd(ct.bytes[k]).c_str(),
                  covered > 0 ? 100.0 * ct.bytes[k] / covered : 0.0,
                  (unsigned long long)ct.elems[k],
                  ct.elems[k] ? ct.bytes[k] / double(ct.elems[k]) : 0.0);
    }
    if (ct.unassigned_elems || ct.unassigned_bytes >= 0.5)
      std::printf("%-12s %14s %7.1f%% %16llu %10.3f\n", "(unmapped)",
                  gbd(ct.unassigned_bytes).c_str(),
                  covered > 0 ? 100.0 * ct.unassigned_bytes / covered : 0.0,
                  (unsigned long long)ct.unassigned_elems,
                  ct.unassigned_elems
                      ? ct.unassigned_bytes / double(ct.unassigned_elems)
                      : 0.0);
    std::printf("%-12s %14s %7.1f%% %16s %10s\n", "(framing)",
                gbd(ct.framing_bytes).c_str(),
                covered > 0 ? 100.0 * ct.framing_bytes / covered : 0.0, "-", "-");

    // The error bar on every row above. A block straddling two classes is split in
    // proportion to its elements, which is a guess; a block inside one class is not.
    std::printf("attributed exactly: %.2f%% of statement bytes"
                " (%s split proportionally across mixed blocks)\n",
                covered > 0 ? 100.0 * (1.0 - ct.mixed_bytes / covered) : 100.0,
                gbd(ct.mixed_bytes).c_str());

    if (ct.no_key) {
      std::printf("UNRESOLVED: %llu artifact(s) carrying %s of statement"
                  " (%.1f%% of the corpus) have no key .meta and are excluded.\n",
                  (unsigned long long)ct.no_key, gb(ct.no_key_stmt).c_str(),
                  total.statement
                      ? 100.0 * double(ct.no_key_stmt) / double(total.statement)
                      : 0.0);
      // Sorted by bytes, because one absent board can outweigh every present one.
      std::vector<std::pair<std::uint64_t, std::string>> worst;
      worst.reserve(ct.no_key_by_id.size());
      for (const auto &kv : ct.no_key_by_id) worst.emplace_back(kv.second, kv.first);
      std::sort(worst.begin(), worst.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });
      const std::size_t show = worst.size() < 8 ? worst.size() : 8;
      for (std::size_t i = 0; i < show; ++i)
        std::printf("  %14s  %s\n", gb(worst[i].first).c_str(),
                    worst[i].second.c_str());
      if (worst.size() > show)
        std::printf("  ... and %llu more crs_id(s)\n",
                    (unsigned long long)(worst.size() - show));
    }
    if (ct.recon_mismatch)
      std::printf("WARNING: %llu artifact(s) re-encoded to a different size than"
                  " their recorded stmt_encoded_bytes -- non-minimal encoding, so"
                  " their per-class split is approximate\n",
                  (unsigned long long)ct.recon_mismatch);
  }

  // A mixed directory is the normal state during a format transition, but it makes
  // the totals mean two different things at once, so say so rather than averaging in
  // silence. vfhe_stmt_recode --out converts a v1 corpus without re-proving.
  if (total.legacy)
    std::printf("NOTE: %llu of %llu artifact(s) are v1 (flat 16 B/element)\n",
                (unsigned long long)total.legacy, (unsigned long long)total.files);
  if (unreadable)
    std::printf("WARNING: %llu artifact(s) had unreadable headers\n",
                (unsigned long long)unreadable);
  return 0;
}
