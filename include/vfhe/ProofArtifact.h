// One proof, on disk, self-contained -- the unit an INDEPENDENT verifier consumes.
//
// SELF-CONTAINED IS A DELIBERATE COST. An artifact repeats what its neighbours
// already say: a `shared` bit decomposition is restated in every sibling prime's
// field, and the verifier's whole composition argument is that those restatements
// AGREE. Sending each net once and splicing it into every limb would be cheaper, and
// after v2 below it is barely cheaper -- once a bit costs a bit, the duplication is
// small in absolute terms, and it buys back the property that a verifier can be
// handed one file and reach a verdict about it. So the duplication stays; what
// changed is that it stopped costing 16 bytes per bit. See StatementCodec.h.

#ifndef VFHE_PROOF_ARTIFACT_H
#define VFHE_PROOF_ARTIFACT_H

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "vfhe/ConnectSpec.h"
#include "vfhe/StatementCodec.h"

namespace vfhe {

inline constexpr char kProofArtifactMagic[8] = {'V', 'F', 'H', 'E',
                                                'P', 'R', 'F', '\0'};
// THREE FORMATS, TWO AXES, and the writer only ever emits the newest.
//
//   v1  raw {lo64,hi64} statement pairs; full port array.
//   v2  statement through StatementCodec;  full port array.
//   v3  statement through StatementCodec;  port map identity only (layout_fnv).
//
// v1 spent 16 bytes on every element including the 79% that were single bits. v2 fixed
// that and made the PORT ARRAY the largest thing in the file -- 12.65 MB against a
// 4.99 MB statement, over the 12-artifact toysmall corpus. v3 drops the array.
//
// WHY DROPPING IT COSTS NO CHECK. The verifier already refuses to carve a statement
// the way the artifact says: it parses the map from the key's .meta and overwrites
// whatever the artifact claimed (vfhe_verify_tool.cpp, "THE MAP COMES FROM THE KEY,
// NEVER FROM THE PROOF") because an artifact-supplied map was forgeable while
// carrying the honest fnv -- permute two equal-length ports and the verifier reads
// each net off the other's slice. Both consumers of the map, check_derived_constants
// and observe_ports, run after that overwrite. So of everything the array carried,
// exactly one field survived to influence a decision: layout_fnv, compared against
// the key's in verify_ports_authentic, which is a REJECT condition (ports_unauth is
// in the ACCEPT conjunction). v3 keeps layout_fnv. Every verdict is unchanged.
//
// WHAT IT DOES COST is honest to state: an artifact no longer describes its own
// carving, so a reader that wants port classes needs the key .meta beside it. The
// verifier always had the key -- it cannot check a proof without the vk -- so this
// takes nothing from it. Tools that only walked artifacts lose the breakdown, and
// vfhe_stmt_recode says so rather than reporting an empty table as zero.
//
// READING ALL THREE IS THE POINT: every measurement quoted so far was taken over v1
// artifacts, and a reader that refused them would make the corpus unreadable at the
// same moment it became reproducible. Old versions are read-only.
inline constexpr std::uint32_t kProofArtifactVersion = 3u;
inline constexpr std::uint32_t kProofArtifactVersionPorts = 2u;
inline constexpr std::uint32_t kProofArtifactVersionLegacy = 1u;
inline constexpr const char *kProofArtifactExt = ".vfp";

// The two things a version decides, named so the read paths below read as intent
// rather than as arithmetic on a version number.
inline constexpr bool proof_format_has_port_array(std::uint32_t ver) {
  return ver <= kProofArtifactVersionPorts;
}
inline constexpr bool proof_format_codes_statement(std::uint32_t ver) {
  return ver >= kProofArtifactVersionPorts;
}

struct ProofMeta {
  std::string crs_id;
  std::string topology_key;
  std::string slot_id;
  std::string backend;
  std::uint64_t p_int = 0;

  std::uint32_t op_index = 0;
  std::uint32_t limb_index = 0;
  std::uint32_t mod_count = 0;
  std::int32_t region_id = -1;
  std::int32_t member_count = 0;

  std::string part;

  ConnectSpec ports;

  // ELEMENTS, not bytes -- the length of the primary input verify() reads.
  std::uint64_t statement_size = 0;
  std::uint64_t proof_bytes = 0;

  // Bytes the encoded statement occupies in this file. Recorded in the meta so that
  // "what does this run send" is answerable from headers alone (vfhe_payload_summary
  // reads nothing else), which it stopped being the moment statement_size * 16 was no
  // longer the answer. Zero for a v1 artifact, where it IS statement_size * 16.
  std::uint64_t stmt_encoded_bytes = 0;

  // Which on-disk format this came from. Set by read_proof_meta, never serialised --
  // the version is already in the file ahead of everything else.
  std::uint32_t format_version = kProofArtifactVersion;
};

// Bytes of statement in a file of either version, for callers that only read headers.
inline std::uint64_t proof_meta_statement_bytes(const ProofMeta &m) {
  return proof_format_codes_statement(m.format_version) ? m.stmt_encoded_bytes
                                                        : m.statement_size * 16ull;
}

inline std::string proof_artifact_filename(const ProofMeta &m) {
  char num[32];
  std::snprintf(num, sizeof(num), "%s%06u.l%03u",
                m.region_id >= 0 ? "rg" : "op", m.op_index, m.limb_index);
  std::string s(num);
  if (!m.part.empty()) s += "." + m.part;
  s += "." + m.crs_id;
  s += kProofArtifactExt;
  return s;
}

namespace detail {

template <class T>
inline void pa_wpod(std::ostream &os, const T &v) {
  os.write(reinterpret_cast<const char *>(&v), sizeof(T));
}
template <class T>
inline bool pa_rpod(std::istream &is, T &v) {
  is.read(reinterpret_cast<char *>(&v), sizeof(T));
  return static_cast<bool>(is);
}
inline void pa_wstr(std::ostream &os, const std::string &s) {
  const std::uint32_t n = static_cast<std::uint32_t>(s.size());
  pa_wpod(os, n);
  if (n) os.write(s.data(), static_cast<std::streamsize>(n));
}
inline bool pa_rstr(std::istream &is, std::string &s) {
  std::uint32_t n = 0;
  if (!pa_rpod(is, n)) return false;
  if (n > (1u << 20)) return false;
  s.assign(n, '\0');
  if (n) is.read(&s[0], static_cast<std::streamsize>(n));
  return static_cast<bool>(is);
}

}

inline void write_proof_meta(std::ostream &os, const ProofMeta &m) {
  using namespace detail;
  os.write(kProofArtifactMagic, sizeof(kProofArtifactMagic));
  pa_wpod(os, kProofArtifactVersion);
  pa_wstr(os, m.crs_id);
  pa_wstr(os, m.topology_key);
  pa_wstr(os, m.slot_id);
  pa_wstr(os, m.backend);
  pa_wpod(os, m.p_int);
  pa_wpod(os, m.op_index);
  pa_wpod(os, m.limb_index);
  pa_wpod(os, m.mod_count);
  pa_wpod(os, m.region_id);
  pa_wpod(os, m.member_count);
  pa_wstr(os, m.part);
  // NO PORT ARRAY. v3 writes the map's IDENTITY (layout_fnv, below) and not the map:
  // see the header comment for why the array was dead weight the moment the verifier
  // started taking the carving from the key.
  const std::uint64_t pis = m.ports.primary_input_size;
  pa_wpod(os, pis);
  pa_wpod(os, m.ports.layout_fnv);
  const std::uint8_t tot = m.ports.total ? 1u : 0u;
  pa_wpod(os, tot);
  pa_wpod(os, m.statement_size);
  pa_wpod(os, m.proof_bytes);
  pa_wpod(os, m.stmt_encoded_bytes);
}

namespace detail {
// Bounds the reserve, nothing else -- see read_proof_meta. Chosen far above any
// board this compiler can emit (a key-switch at N=2^16 with a 12-digit chain is
// ~1.6M ports) and far below a size that could exhaust memory.
constexpr std::uint32_t kMaxPortsSanity = 1u << 24;
}  // namespace detail

inline bool read_proof_meta(std::istream &is, ProofMeta &m) {
  using namespace detail;
  char magic[sizeof(kProofArtifactMagic)];
  is.read(magic, sizeof(magic));
  if (!is || std::memcmp(magic, kProofArtifactMagic, sizeof(magic)) != 0)
    return false;
  std::uint32_t ver = 0;
  if (!pa_rpod(is, ver)) return false;
  if (ver != kProofArtifactVersion && ver != kProofArtifactVersionPorts &&
      ver != kProofArtifactVersionLegacy)
    return false;
  m.format_version = ver;
  if (!pa_rstr(is, m.crs_id)) return false;
  if (!pa_rstr(is, m.topology_key)) return false;
  if (!pa_rstr(is, m.slot_id)) return false;
  if (!pa_rstr(is, m.backend)) return false;
  if (!pa_rpod(is, m.p_int)) return false;
  if (!pa_rpod(is, m.op_index)) return false;
  if (!pa_rpod(is, m.limb_index)) return false;
  if (!pa_rpod(is, m.mod_count)) return false;
  if (!pa_rpod(is, m.region_id)) return false;
  if (!pa_rpod(is, m.member_count)) return false;
  if (!pa_rstr(is, m.part)) return false;
  m.ports.ports.clear();
  std::uint32_t np = 0;
  if (proof_format_has_port_array(ver) && !pa_rpod(is, np)) return false;
  // A SANITY CAP ON THE ALLOCATION, not a limit on how many ports a board may have.
  //
  // This used to be 1<<16, which is a real board size: the bit-decomposition ports
  // are declared PER COEFFICIENT (`<fam>.bits.<j>`, one per j < N), so a key-switch
  // board's port count grows with N times the digit count. SEAL's key-switch at
  // mod_count 5 lands at 65568-65570 ports and was rejected by 32-34 -- the artifact
  // was complete and the proof was fine, but the verifier reported
  //   [bad] unreadable/torn artifact
  // and counted it under `verified FAIL`, which reads as "this proof did not verify".
  // Twelve of them, all six factors of the rotate and all six of the relin, and the
  // same two ops then showed up as MISSING. That is a lot of alarm for a parser
  // refusing a valid file.
  //
  // The REAL bound is below, once primary_input_size is known: every port claims at
  // least one statement element, so a well-formed map cannot have more ports than
  // the statement has entries. That check is exact and needs no constant. This one
  // exists only so a corrupt or hostile length field cannot make us reserve
  // gigabytes before we ever get to it.
  if (np > detail::kMaxPortsSanity) return false;
  // Reserve what a large-but-normal board needs; a bigger honest map just grows.
  m.ports.ports.reserve(np < (1u << 20) ? np : (1u << 20));
  for (std::uint32_t i = 0; i < np; ++i) {
    ConnectPort p;
    std::uint8_t d = 0, c = 0;
    std::uint64_t off = 0, len = 0;
    if (!pa_rstr(is, p.name) || !pa_rpod(is, d) || !pa_rpod(is, c) ||
        !pa_rpod(is, off) || !pa_rpod(is, len))
      return false;
    p.dir = d ? PortDir::Out : PortDir::In;
    if (!port_class_from_u8(c, p.cls)) return false;
    p.offset = static_cast<std::size_t>(off);
    p.length = static_cast<std::size_t>(len);
    m.ports.ports.push_back(std::move(p));
  }
  std::uint64_t pis = 0;
  if (!pa_rpod(is, pis)) return false;
  m.ports.primary_input_size = static_cast<std::size_t>(pis);
  // THE EXACT BOUND. connect_finalize requires every port to have length >= 1 and to
  // lie inside the statement, so a map with more ports than the statement has
  // elements cannot be well-formed whatever else it claims. Checked here rather than
  // guessed at above.
  if (m.ports.ports.size() > m.ports.primary_input_size) return false;
  if (!pa_rpod(is, m.ports.layout_fnv)) return false;
  std::uint8_t tot = 0;
  if (!pa_rpod(is, tot)) return false;
  const bool claimed_total = tot != 0;
  if (proof_format_has_port_array(ver)) {
    connect_compute_coverage(m.ports);
    m.ports.valid = !m.ports.ports.empty() && claimed_total == m.ports.total;
  } else {
    // NO MAP MEANS NO VALID MAP, and saying so is what keeps the absence safe. Both
    // consumers of a ProofMeta's ports (check_derived_constants, observe_ports) open
    // with `if (!m.ports.valid) return`, so a v3 artifact whose ports were never
    // replaced by the key's is a no-op rather than a silent pass over an empty map --
    // and the verifier's own ports_missing tally, which is a reject, is what fires
    // when the key could not supply one either.
    m.ports.total = claimed_total;
    m.ports.valid = false;
  }
  if (!pa_rpod(is, m.statement_size)) return false;
  if (!pa_rpod(is, m.proof_bytes)) return false;
  if (proof_format_codes_statement(ver)) {
    if (!pa_rpod(is, m.stmt_encoded_bytes)) return false;
  } else {
    m.stmt_encoded_bytes = 0;  // v1: the raw pairs, statement_size * 16
  }
  return true;
}

// Callers still hand over the lo/hi vector they always did; the encoding is this
// function's business. The blob is built before the meta is written because
// stmt_encoded_bytes lives in the meta and the meta goes out first.
inline bool write_proof_artifact(const std::string &dir, const ProofMeta &meta,
                                 const std::vector<std::uint64_t> &stmt_lohi,
                                 const void *proof, std::size_t proof_bytes) {
  ProofMeta m = meta;
  m.statement_size = static_cast<std::uint64_t>(stmt_lohi.size() / 2);
  m.proof_bytes = static_cast<std::uint64_t>(proof_bytes);
  m.format_version = kProofArtifactVersion;

  std::vector<std::uint8_t> blob;
  stmt_encode(stmt_lohi, blob);
  m.stmt_encoded_bytes = static_cast<std::uint64_t>(blob.size());

  const std::string final_path = dir + "/" + proof_artifact_filename(m);
  const std::string tmp_path = final_path + ".tmp";
  {
    std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
    if (!os) return false;
    write_proof_meta(os, m);
    if (!blob.empty())
      os.write(reinterpret_cast<const char *>(blob.data()),
               static_cast<std::streamsize>(blob.size()));
    if (proof_bytes)
      os.write(static_cast<const char *>(proof),
               static_cast<std::streamsize>(proof_bytes));
    if (!os) return false;
  }
  return std::rename(tmp_path.c_str(), final_path.c_str()) == 0;
}

inline bool read_proof_artifact_header(const std::string &path, ProofMeta &m) {
  std::ifstream is(path, std::ios::binary);
  if (!is) return false;
  return read_proof_meta(is, m);
}

// Both versions land here and both yield the SAME lo/hi vector -- that equality is
// what makes the format change invisible to verify() and to the port digests, and
// vfhe_stmt_recode asserts it over the whole artifact corpus rather than leaving it
// as a claim.
//
// EVERY ALLOCATION IS BOUNDED BY BYTES THE FILE ACTUALLY HAS. The declared sizes are
// checked against what remains after the meta before anything is sized, so a corrupt
// or hostile length field cannot make this reserve gigabytes -- the failure mode v1
// had, where `n` came off the stream and went straight into resize().
inline bool read_proof_artifact(const std::string &path, ProofMeta &m,
                                std::vector<std::uint64_t> *stmt_lohi,
                                std::vector<std::uint8_t> *proof) {
  std::ifstream is(path, std::ios::binary);
  if (!is) return false;
  if (!read_proof_meta(is, m)) return false;

  const std::streampos body = is.tellg();
  if (body < 0) return false;
  is.seekg(0, std::ios::end);
  const std::streampos end = is.tellg();
  if (end < body) return false;
  const std::uint64_t avail = static_cast<std::uint64_t>(end - body);
  is.seekg(body);
  if (!is) return false;

  std::vector<std::uint64_t> tmp;
  std::vector<std::uint64_t> &dst = stmt_lohi ? *stmt_lohi : tmp;

  if (proof_format_codes_statement(m.format_version)) {
    if (m.stmt_encoded_bytes > avail) return false;
    if (m.proof_bytes > avail - m.stmt_encoded_bytes) return false;
    std::vector<std::uint8_t> blob(static_cast<std::size_t>(m.stmt_encoded_bytes));
    if (m.stmt_encoded_bytes)
      is.read(reinterpret_cast<char *>(blob.data()),
              static_cast<std::streamsize>(m.stmt_encoded_bytes));
    if (!is) return false;
    if (!stmt_decode(blob, m.statement_size, dst)) return false;
  } else {
    // The cap comes FIRST: everything below multiplies statement_size, and the point
    // of bounding it is to do that on a number the file was not free to choose.
    // Under the cap, statement_size * 16 cannot overflow a u64 by six orders.
    if (m.statement_size > kMaxStatementSanity) return false;
    const std::uint64_t words = m.statement_size * 2;
    const std::uint64_t bytes = words * sizeof(std::uint64_t);
    // v1's layout is: the element count again, then the raw pairs. Both have to fit
    // in what follows the meta, and the count has to agree with the header's.
    if (avail < sizeof(std::uint64_t)) return false;
    const std::uint64_t after_count = avail - sizeof(std::uint64_t);
    if (bytes > after_count) return false;
    if (m.proof_bytes > after_count - bytes) return false;
    std::uint64_t declared = 0;
    if (!detail::pa_rpod(is, declared)) return false;
    if (declared != words) return false;
    dst.resize(static_cast<std::size_t>(words));
    if (words)
      is.read(reinterpret_cast<char *>(dst.data()),
              static_cast<std::streamsize>(bytes));
    if (!is) return false;
  }

  if (proof) {
    proof->resize(static_cast<std::size_t>(m.proof_bytes));
    if (m.proof_bytes)
      is.read(reinterpret_cast<char *>(proof->data()),
              static_cast<std::streamsize>(m.proof_bytes));
    if (!is) return false;
  }
  return true;
}

inline bool verify_ports_authentic(const ProofMeta &m,
                                   std::uint64_t key_layout_fnv) {
  return key_layout_fnv != 0 && m.ports.layout_fnv == key_layout_fnv;
}

inline void proof_artifact_mkdirs(const std::string &dir) {
  std::string acc;
  for (std::size_t i = 0; i < dir.size(); ++i) {
    acc += dir[i];
    if (dir[i] == '/' || i + 1 == dir.size())
      if (!acc.empty() && acc != "/") ::mkdir(acc.c_str(), 0755);
  }
}

}

#endif
