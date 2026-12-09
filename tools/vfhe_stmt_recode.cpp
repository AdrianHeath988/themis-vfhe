// vfhe_stmt_recode -- what the statement format change is worth, measured on real
// artifacts, and the proof that it costs nothing.
//
// Two jobs, and the first is the important one:
//
//   VERIFY. For every artifact in a directory, decode the statement, re-encode it
//   through StatementCodec, and decode that again. If the two decodes differ by one
//   element the tool says so and exits non-zero. This is the whole safety argument
//   for the format change -- verify()'s primary input and ChainVerifier's port
//   digests are both computed from the decoded vector, so decode-exactness is
//   precisely the condition under which nothing else in the system can tell.
//
//   MEASURE. Report old bytes against new, per crs family and per port class, so the
//   payload claim is a measurement over the corpus rather than an estimate. Byte
//   accounting per class is ATTRIBUTED, not exact: a block is the unit that shares a
//   width and a long port spans many blocks, so each port is costed by encoding its
//   own elements in isolation. Attributed totals therefore sum to slightly more than
//   the whole-statement figure (each port pays for its own partial final block), and
//   the whole-statement figure is the one to quote.
//
// With --out <dir> it also writes the recoded artifacts, which is how the existing
// measurement corpus becomes v2 without re-proving anything: proofs and port maps
// are copied through untouched, only the statement encoding changes.
//
// Build (standalone, no CMake target needed):
//   clang++ -std=c++17 -O2 -I include tools/vfhe_stmt_recode.cpp \
//     -o build/bin/vfhe_stmt_recode

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "vfhe/ProofArtifact.h"
#include "vfhe/StatementCodec.h"

namespace fs = std::filesystem;

namespace {

struct Tally {
  std::uint64_t files = 0;
  std::uint64_t proof = 0;
  std::uint64_t stmt_old = 0;
  std::uint64_t stmt_new = 0;
  std::uint64_t elems = 0;
};

struct ClassTally {
  std::uint64_t elems = 0;
  std::uint64_t boolean = 0;   // elements that are 0/1 with a zero high word
  std::uint64_t attributed = 0;  // encoded bytes, per-port isolation
};

std::string family_of(const std::string &crs_id) {
  const auto us = crs_id.find("__");
  if (us == std::string::npos) return crs_id;
  return crs_id.substr(0, us);
}

std::string hb(std::uint64_t b) {
  char buf[64];
  if (b >= (1ull << 30))
    std::snprintf(buf, sizeof buf, "%.2f GB", double(b) / 1073741824.0);
  else if (b >= (1ull << 20))
    std::snprintf(buf, sizeof buf, "%.2f MB", double(b) / 1048576.0);
  else if (b >= (1ull << 10))
    std::snprintf(buf, sizeof buf, "%.2f KB", double(b) / 1024.0);
  else
    std::snprintf(buf, sizeof buf, "%llu B", (unsigned long long)b);
  return buf;
}

std::string ratio(std::uint64_t from, std::uint64_t to) {
  char buf[32];
  if (!to) return "-";
  std::snprintf(buf, sizeof buf, "%.1fx", double(from) / double(to));
  return buf;
}

// EVERYTHING vfhe_verify_tool READS OUT OF AN ARTIFACT, in one place.
//
// The verdict is a pure function of these fields plus the key, sidecar, plan and
// --expect record -- none of which this change touches. So if two artifacts of the
// same proof agree on every field below, the verifier cannot distinguish them, and
// "the format change does not move the verdict" stops being a reading of the code and
// becomes a checked property of the corpus. Enumerated by hand against the reads at
// vfhe_verify_tool.cpp rather than by reflection, so adding a field to ProofMeta does
// not silently widen the claim.
struct VerifierView {
  std::string crs_id, topology_key, slot_id, backend, part;
  std::uint64_t p_int = 0;
  std::uint32_t op_index = 0, limb_index = 0, mod_count = 0;
  std::int32_t region_id = -1, member_count = 0;
  std::uint64_t statement_size = 0, proof_bytes = 0;
  // The ONLY field of the artifact's port map that reaches a decision: compared
  // against the key's in verify_ports_authentic, and ports_unauth is a reject.
  std::uint64_t layout_fnv = 0;
  std::uint64_t primary_input_size = 0;

  static VerifierView of(const vfhe::ProofMeta &m) {
    VerifierView v;
    v.crs_id = m.crs_id; v.topology_key = m.topology_key; v.slot_id = m.slot_id;
    v.backend = m.backend; v.part = m.part;
    v.p_int = m.p_int;
    v.op_index = m.op_index; v.limb_index = m.limb_index; v.mod_count = m.mod_count;
    v.region_id = m.region_id; v.member_count = m.member_count;
    v.statement_size = m.statement_size; v.proof_bytes = m.proof_bytes;
    v.layout_fnv = m.ports.layout_fnv;
    v.primary_input_size = m.ports.primary_input_size;
    return v;
  }
};

std::string first_difference(const VerifierView &a, const VerifierView &b) {
  auto s = [](const char *f) { return std::string(f); };
  if (a.crs_id != b.crs_id) return s("crs_id");
  if (a.topology_key != b.topology_key) return s("topology_key");
  if (a.slot_id != b.slot_id) return s("slot_id");
  if (a.backend != b.backend) return s("backend");
  if (a.part != b.part) return s("part");
  if (a.p_int != b.p_int) return s("p_int");
  if (a.op_index != b.op_index) return s("op_index");
  if (a.limb_index != b.limb_index) return s("limb_index");
  if (a.mod_count != b.mod_count) return s("mod_count");
  if (a.region_id != b.region_id) return s("region_id");
  if (a.member_count != b.member_count) return s("member_count");
  if (a.statement_size != b.statement_size) return s("statement_size");
  if (a.proof_bytes != b.proof_bytes) return s("proof_bytes");
  if (a.layout_fnv != b.layout_fnv) return s("layout_fnv");
  if (a.primary_input_size != b.primary_input_size) return s("primary_input_size");
  return {};
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <artifact-dir> [--out <dir>]\n"
                 "  verifies decode(encode(stmt)) == stmt for every artifact and\n"
                 "  reports the old/new statement payload. --out also writes the\n"
                 "  recoded artifacts there. --against <dir> diffs every field the\n"
                 "  verifier reads, plus statement and proof bytes, against the same\n"
                 "  proofs in another format.\n",
                 argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  std::string out_dir, against_dir;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
    else if (std::strcmp(argv[i], "--against") == 0 && i + 1 < argc)
      against_dir = argv[++i];
    else {
      std::fprintf(stderr, "unrecognised argument: %s\n", argv[i]);
      return 2;
    }
  }
  if (!out_dir.empty()) vfhe::proof_artifact_mkdirs(out_dir);

  std::map<std::string, Tally> by_family;
  std::map<std::string, ClassTally> by_class;
  Tally total;
  std::uint64_t unreadable = 0, mismatched = 0, unwritable = 0, no_ports = 0;
  std::uint64_t compared = 0, differed = 0, uncompared = 0;
  std::uint64_t v1_in = 0, v2_in = 0;

  std::vector<fs::path> files;
  for (const auto &e : fs::recursive_directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    if (e.path().extension() != vfhe::kProofArtifactExt) continue;
    files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());

  for (const auto &path : files) {
    vfhe::ProofMeta m;
    std::vector<std::uint64_t> lohi;
    std::vector<std::uint8_t> proof;
    if (!vfhe::read_proof_artifact(path.string(), m, &lohi, &proof)) {
      std::printf("[unreadable] %s\n", path.filename().string().c_str());
      ++unreadable;
      continue;
    }
    if (vfhe::proof_format_has_port_array(m.format_version)) ++v1_in; else ++v2_in;

    // THE CONTRACT. Re-encode and decode again; the elements must be identical.
    std::vector<std::uint8_t> blob;
    vfhe::stmt_encode(lohi, blob);
    std::vector<std::uint64_t> back;
    if (!vfhe::stmt_decode(blob, m.statement_size, back) || back != lohi) {
      std::printf("[MISMATCH] %s -- re-encode did not round trip\n",
                  path.filename().string().c_str());
      ++mismatched;
      continue;
    }
    if (blob.size() != vfhe::stmt_encoded_size(lohi)) {
      std::printf("[MISMATCH] %s -- stmt_encoded_size disagrees with stmt_encode\n",
                  path.filename().string().c_str());
      ++mismatched;
      continue;
    }

    const std::uint64_t old_bytes = m.statement_size * 16ull;
    const std::uint64_t new_bytes = blob.size();

    Tally &t = by_family[family_of(m.crs_id)];
    t.files++; t.proof += m.proof_bytes;
    t.stmt_old += old_bytes; t.stmt_new += new_bytes; t.elems += m.statement_size;
    total.files++; total.proof += m.proof_bytes;
    total.stmt_old += old_bytes; total.stmt_new += new_bytes;
    total.elems += m.statement_size;

    // A v3 artifact carries no port array, so there is nothing here to attribute by
    // class. Counted rather than skipped, because an empty class table printed as a
    // table of zeroes would read as "no shared bits" -- which is the opposite of true.
    if (m.ports.ports.empty()) ++no_ports;
    for (const auto &p : m.ports.ports) {
      if (p.offset + p.length > m.statement_size) continue;
      ClassTally &c = by_class[vfhe::port_class_name(p.cls)];
      c.elems += p.length;
      std::vector<std::uint64_t> slice;
      slice.reserve(p.length * 2);
      for (std::size_t i = p.offset; i < p.offset + p.length; ++i) {
        const std::uint64_t lo = lohi[2 * i], hi = lohi[2 * i + 1];
        if (hi == 0 && lo <= 1) c.boolean++;
        slice.push_back(lo);
        slice.push_back(hi);
      }
      c.attributed += vfhe::stmt_encoded_size(slice);
    }

    if (!out_dir.empty()) {
      if (!vfhe::write_proof_artifact(out_dir, m, lohi, proof.data(), proof.size())) {
        std::printf("[unwritable] %s\n", path.filename().string().c_str());
        ++unwritable;
      }
    }

    // DIFFERENTIAL CHECK against the same proof in another format. Not "both files
    // parse" -- every field the verifier reads, plus the statement and the proof, byte
    // for byte. A difference here is the only way the format change could move a
    // verdict, so it is an error and not a note.
    if (!against_dir.empty()) {
      const std::string other = against_dir + "/" + path.filename().string();
      vfhe::ProofMeta om;
      std::vector<std::uint64_t> olohi;
      std::vector<std::uint8_t> oproof;
      if (!vfhe::read_proof_artifact(other, om, &olohi, &oproof)) {
        std::printf("[no counterpart] %s\n", path.filename().string().c_str());
        ++uncompared;
        continue;
      }
      const std::string diff =
          first_difference(VerifierView::of(m), VerifierView::of(om));
      if (!diff.empty()) {
        std::printf("[DIFFERS] %s -- %s\n", path.filename().string().c_str(),
                    diff.c_str());
        ++differed;
      } else if (olohi != lohi) {
        std::printf("[DIFFERS] %s -- statement elements\n",
                    path.filename().string().c_str());
        ++differed;
      } else if (oproof != proof) {
        std::printf("[DIFFERS] %s -- proof bytes\n", path.filename().string().c_str());
        ++differed;
      } else {
        ++compared;
      }
    }
  }

  if (!total.files) {
    std::fprintf(stderr, "no artifacts found under %s\n", dir.c_str());
    return 2;
  }

  std::printf("\n%-22s %6s %11s %12s %12s %8s\n", "family", "n", "proof",
              "stmt (v1)", "stmt (v2)", "cut");
  for (const auto &kv : by_family)
    std::printf("%-22s %6llu %11s %12s %12s %8s\n", kv.first.c_str(),
                (unsigned long long)kv.second.files, hb(kv.second.proof).c_str(),
                hb(kv.second.stmt_old).c_str(), hb(kv.second.stmt_new).c_str(),
                ratio(kv.second.stmt_old, kv.second.stmt_new).c_str());
  std::printf("%-22s %6llu %11s %12s %12s %8s\n", "TOTAL",
              (unsigned long long)total.files, hb(total.proof).c_str(),
              hb(total.stmt_old).c_str(), hb(total.stmt_new).c_str(),
              ratio(total.stmt_old, total.stmt_new).c_str());

  if (no_ports)
    std::printf("\n%llu of %llu artifact(s) carry no port map (v3), so the per-class\n"
                "breakdown below covers only the %llu that do. Point this at a v1/v2\n"
                "corpus, or read the carving from the CRS key .meta, for the full split.\n",
                (unsigned long long)no_ports, (unsigned long long)total.files,
                (unsigned long long)(total.files - no_ports));
  if (no_ports < total.files) {
  std::printf("\n%-10s %12s %9s %13s %10s\n", "class", "elements", "0/1",
              "attributed", "bytes/el");
  for (const auto &kv : by_class) {
    const ClassTally &c = kv.second;
    std::printf("%-10s %12llu %8.1f%% %13s %10.3f\n", kv.first.c_str(),
                (unsigned long long)c.elems,
                c.elems ? 100.0 * double(c.boolean) / double(c.elems) : 0.0,
                hb(c.attributed).c_str(),
                c.elems ? double(c.attributed) / double(c.elems) : 0.0);
  }
  }

  const std::uint64_t old_payload = total.proof + total.stmt_old;
  const std::uint64_t new_payload = total.proof + total.stmt_new;
  std::printf("\nclient-bound payload (proof + statement)\n");
  std::printf("  v1: %s\n", hb(old_payload).c_str());
  std::printf("  v2: %s   (%s smaller)\n", hb(new_payload).c_str(),
              ratio(old_payload, new_payload).c_str());
  std::printf("  statement bytes per element: 16.000 -> %.3f\n",
              total.elems ? double(total.stmt_new) / double(total.elems) : 0.0);
  std::printf("  read: %llu with a port array (v1/v2), %llu without (v3)\n",
              (unsigned long long)v1_in, (unsigned long long)v2_in);
  std::printf("bytes: proof=%llu stmt_v1=%llu stmt_v2=%llu elems=%llu\n",
              (unsigned long long)total.proof, (unsigned long long)total.stmt_old,
              (unsigned long long)total.stmt_new, (unsigned long long)total.elems);

  if (!against_dir.empty()) {
    std::printf("\ndifferential vs %s\n", against_dir.c_str());
    std::printf("  %llu artifact(s) identical in every field the verifier reads,\n"
                "  in the statement elements, and in the proof bytes\n",
                (unsigned long long)compared);
    if (uncompared)
      std::printf("  %llu had no counterpart\n", (unsigned long long)uncompared);
    if (differed)
      std::printf("  %llu DIFFERED\n", (unsigned long long)differed);
  }
  if (unreadable)
    std::printf("WARNING: %llu unreadable artifact(s)\n", (unsigned long long)unreadable);
  if (unwritable)
    std::printf("WARNING: %llu artifact(s) could not be written\n",
                (unsigned long long)unwritable);
  if (mismatched || differed || uncompared) {
    if (mismatched)
      std::printf("FAILED: %llu artifact(s) did not round trip\n",
                  (unsigned long long)mismatched);
    if (differed)
      std::printf("FAILED: %llu artifact(s) differ from their counterpart\n",
                  (unsigned long long)differed);
    if (uncompared)
      std::printf("FAILED: %llu artifact(s) had no counterpart to compare\n",
                  (unsigned long long)uncompared);
    return 1;
  }
  std::printf("all %llu artifact(s) round-tripped exactly\n",
              (unsigned long long)total.files);
  return (unreadable || unwritable) ? 1 : 0;
}
