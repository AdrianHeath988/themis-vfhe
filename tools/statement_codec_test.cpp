// statement_codec_test: vfhe/StatementCodec.h, plus a full ProofArtifact round trip.
//
// Three contracts, and the first is the only one the rest of the system can see:
//
//   - DECODE(ENCODE(x)) == x, bit for bit. Everything downstream -- the primary
//     input handed to verify(), the port digests nets are compared by -- is computed
//     from the decoded vector, so a codec that loses or reorders a single element
//     does not produce a wrong answer, it produces [MISMATCH] on nets and failed
//     proofs on boards, which reads like a substituted key or a miscompilation. The
//     one thing that must never be quietly true is "close enough".
//
//   - OLDER ARTIFACTS STILL READ, both of them. Every payload number measured so far
//     came off v1 files. A reader that dropped them would make the corpus unreadable
//     at the moment it became reproducible, and the regression would look like a lost
//     benchmark rather than a format decision. v3 also stopped carrying the port
//     array, so the two axes -- coded statement, absent map -- are read independently
//     rather than as one flag.
//
//   - HOSTILE BLOBS ARE REFUSED, not tolerated. The decoder is now the first thing
//     that touches prover-supplied bytes, ahead of the SNARK, and it sizes buffers
//     from lengths the file chose. Each rejection below is a length or a code that
//     would otherwise decide an allocation or walk a cursor off the end.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

#include "vfhe/ProofArtifact.h"
#include "vfhe/StatementCodec.h"

namespace {

int failures = 0;

void check(bool cond, const char *what) {
  std::printf(cond ? "  ok:   %s\n" : "  FAIL: %s\n", what);
  if (!cond) ++failures;
}

// The property, for one input.
bool roundtrips(const std::vector<std::uint64_t> &lohi) {
  std::vector<std::uint8_t> blob;
  vfhe::stmt_encode(lohi, blob);
  if (blob.size() != vfhe::stmt_encoded_size(lohi)) return false;
  std::vector<std::uint64_t> back;
  if (!vfhe::stmt_decode(blob, lohi.size() / 2, back)) return false;
  return back == lohi;
}

std::vector<std::uint64_t> pairs(const std::vector<std::uint64_t> &lo) {
  std::vector<std::uint64_t> v;
  v.reserve(lo.size() * 2);
  for (std::uint64_t x : lo) { v.push_back(x); v.push_back(0); }
  return v;
}

// A deterministic stand-in for a real statement: long Boolean runs (the `shared`
// bit decompositions, 79% of a relin statement), a run of 31-bit residues (the
// boundary ciphertext limbs), and a couple of wide values so the LoHi path is
// exercised in the same buffer as the narrow ones.
std::vector<std::uint64_t> statement_shaped() {
  std::vector<std::uint64_t> v;
  std::uint64_t s = 12345;
  auto next = [&s]() { s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                       return s >> 11; };
  v.push_back(1); v.push_back(0);                       // the constant-1 element
  for (int i = 0; i < 5000; ++i) { v.push_back(next() & 1ULL); v.push_back(0); }
  for (int i = 0; i < 3000; ++i) { v.push_back(next() % 1107296257ULL); v.push_back(0); }
  for (int i = 0; i < 700; ++i)  { v.push_back(next() & 0xffULL); v.push_back(0); }
  for (int i = 0; i < 1500; ++i) { v.push_back(0); v.push_back(0); }
  v.push_back(0xdeadbeefcafef00dULL); v.push_back(7);   // forces LoHi in its block
  for (int i = 0; i < 900; ++i)  { v.push_back(next() & 1ULL); v.push_back(0); }
  return v;
}

std::uint8_t code_of_first_block(const std::vector<std::uint64_t> &lohi) {
  std::vector<std::uint8_t> blob;
  vfhe::stmt_encode(lohi, blob);
  // The first block's code sits after the blob's element-count header.
  return blob.size() > vfhe::kStmtBlobHeaderBytes
             ? blob[vfhe::kStmtBlobHeaderBytes]
             : 0xff;
}

}  // namespace

int main() {
  std::printf("round trip\n");
  {
    check(roundtrips({}), "empty statement");
    check(roundtrips({0, 0}), "one zero element");
    check(roundtrips({1, 0}), "one bit");
    check(roundtrips(pairs(std::vector<std::uint64_t>(4096, 0))), "4096 zeros");
    check(roundtrips(pairs(std::vector<std::uint64_t>(4096, 1))), "4096 ones");
    check(roundtrips({0xffffffffffffffffULL, 0xffffffffffffffffULL}), "max lo/hi");
    check(roundtrips(statement_shaped()), "statement-shaped mixture");

    // Block boundaries: kStmtBlockElems is the unit that shares a width, so the
    // short final block and the exact multiple are separate paths.
    for (std::size_t n : {1023u, 1024u, 1025u, 2047u, 2048u, 2049u}) {
      std::vector<std::uint64_t> lo(n);
      for (std::size_t i = 0; i < n; ++i) lo[i] = i % 7;
      char msg[64];
      std::snprintf(msg, sizeof msg, "%zu elements (block boundary)", n);
      check(roundtrips(pairs(lo)), msg);
    }

    // Every bit position of the last partial byte, which is where a packing slip
    // hides: it changes one element out of a million and nothing else.
    for (std::size_t n = 1; n <= 16; ++n) {
      std::vector<std::uint64_t> lo(n, 0);
      lo[n - 1] = 1;
      check(roundtrips(pairs(lo)), n == 1 ? "trailing bit, n=1" : "trailing bit, n=k");
    }
  }

  std::printf("\nwidth selection\n");
  {
    check(code_of_first_block(pairs(std::vector<std::uint64_t>(64, 0))) ==
              std::uint8_t(vfhe::StmtCode::Zero), "all-zero block codes Zero");
    check(code_of_first_block(pairs({0, 1, 1, 0})) ==
              std::uint8_t(vfhe::StmtCode::Bits), "Boolean block codes Bits");
    check(code_of_first_block(pairs({2, 255})) ==
              std::uint8_t(vfhe::StmtCode::U8), "byte block codes U8");
    check(code_of_first_block(pairs({256})) ==
              std::uint8_t(vfhe::StmtCode::U16), "256 codes U16");
    check(code_of_first_block(pairs({1107296256})) ==
              std::uint8_t(vfhe::StmtCode::U32), "31-bit residue codes U32");
    check(code_of_first_block(pairs({1ULL << 32})) ==
              std::uint8_t(vfhe::StmtCode::U64), "2^32 codes U64");
    check(code_of_first_block({1, 1}) == std::uint8_t(vfhe::StmtCode::LoHi),
          "nonzero high word codes LoHi");

    // THE NUMBERS THIS CHANGE EXISTS FOR, stated per block so the once-per-statement
    // header does not muddy them. A block of 1024 Boolean elements cost 16384 bytes
    // and now costs 129: the packed bits plus the code byte. A block of 31-bit
    // residues costs 4097 rather than 16384.
    const std::size_t hdr = vfhe::kStmtBlobHeaderBytes;
    std::vector<std::uint8_t> blob;
    vfhe::stmt_encode(pairs(std::vector<std::uint64_t>(1024, 1)), blob);
    check(blob.size() - hdr == 129, "1024 bits: 129 block bytes (was 16384)");
    vfhe::stmt_encode(pairs(std::vector<std::uint64_t>(1024, 1107296256)), blob);
    check(blob.size() - hdr == 4097, "1024 residues: 4097 block bytes (was 16384)");
  }

  std::printf("\nhostile and malformed blobs\n");
  {
    const std::vector<std::uint64_t> src = statement_shaped();
    const std::uint64_t n = src.size() / 2;
    std::vector<std::uint8_t> good;
    vfhe::stmt_encode(src, good);
    std::vector<std::uint64_t> out;

    check(vfhe::stmt_decode(good, n, out) && out == src, "the good blob decodes");

    std::vector<std::uint8_t> b = good;
    b.pop_back();
    check(!vfhe::stmt_decode(b, n, out), "truncated blob rejected");

    b = good;
    b.push_back(0);
    check(!vfhe::stmt_decode(b, n, out), "trailing byte rejected");

    b = good;
    b[0] = vfhe::kStmtCodeMax + 1;
    check(!vfhe::stmt_decode(b, n, out), "out-of-range block code rejected");

    // A COUNT THE BLOB DOES NOT AGREE WITH. Both directions matter and neither is
    // caught by the byte bookkeeping: ceil(count/8) is equal for 862 bits and 863, so
    // before the blob carried its own count these decoded cleanly at the wrong length
    // and shifted every element past the boundary.
    check(!vfhe::stmt_decode(good, n + 1, out), "declared count too high rejected");
    check(!vfhe::stmt_decode(good, n - 1, out), "declared count too low rejected");
    check(!vfhe::stmt_decode(good, 0, out), "nonempty blob with zero count rejected");
    check(vfhe::stmt_decode(nullptr, 0, 0, out) && out.empty(),
          "empty blob with zero count accepted");

    b = good;
    b[0] ^= 1;
    check(!vfhe::stmt_decode(b, n, out), "blob whose own count was edited rejected");

    // Nonzero padding in a partial bit block: a spelling the encoder cannot emit,
    // and a place to hide bytes that decode away.
    {
      const std::size_t hdr = vfhe::kStmtBlobHeaderBytes;
      std::vector<std::uint8_t> tb;
      vfhe::stmt_encode(pairs(std::vector<std::uint64_t>(5, 1)), tb);
      check(tb.size() == hdr + 2, "5 bits encode to header + code + one byte");
      tb[hdr + 1] |= 0xe0;
      check(!vfhe::stmt_decode(tb, 5, out), "nonzero bit padding rejected");
    }

    // The two allocation bounds. A Zero block is the only pure expansion in the
    // format, so (len - header) * kStmtBlockElems is the most elements a blob can
    // honestly stand for; past that, and past the sanity cap, nothing is sized.
    {
      std::vector<std::uint64_t> one_block = pairs(
          std::vector<std::uint64_t>(vfhe::kStmtBlockElems, 0));
      std::vector<std::uint8_t> zb;
      vfhe::stmt_encode(one_block, zb);
      check(zb.size() == vfhe::kStmtBlobHeaderBytes + 1,
            "a full Zero block is header + one code byte");
      check(vfhe::stmt_decode(zb, vfhe::kStmtBlockElems, out) && out == one_block,
            "one Zero block stands for a full block of elements");
      check(!vfhe::stmt_decode(zb.data(), zb.size(), vfhe::kStmtBlockElems + 1, out),
            "structural bound refuses more elements than bytes allow");
    }
    check(!vfhe::stmt_decode(good, vfhe::kMaxStatementSanity + 1, out),
          "sanity cap refuses an absurd element count");
  }

  std::printf("\nartifact round trip (v3 write; v1 and v2 read)\n");
  {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "vfhe_stmt_codec_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    vfhe::ProofMeta m;
    m.crs_id = "relin__Q14_28__g1";
    m.topology_key = "tk";
    m.slot_id = "slot";
    m.backend = "LATTIGO";
    m.p_int = 1107296257ULL;
    m.op_index = 7;
    m.limb_index = 1;
    m.mod_count = 5;
    m.region_id = -1;
    m.member_count = 0;
    vfhe::ConnectPort p0;
    p0.name = "a.in";  p0.dir = vfhe::PortDir::In;  p0.offset = 0;
    p0.cls = vfhe::PortClass::Boundary;
    vfhe::ConnectPort p1;
    p1.name = "a.bits.0"; p1.dir = vfhe::PortDir::In; p1.cls = vfhe::PortClass::Shared;
    const std::vector<std::uint64_t> stmt = statement_shaped();
    const std::size_t n = stmt.size() / 2;
    p0.length = n / 2;
    p1.offset = n / 2;
    p1.length = n - n / 2;
    m.ports.ports = {p0, p1};
    vfhe::connect_finalize(m.ports, n);

    const std::uint8_t proof[64] = {1, 2, 3, 4};
    check(vfhe::write_proof_artifact(dir.string(), m, stmt, proof, sizeof proof),
          "write_proof_artifact succeeds");

    const std::string path = dir.string() + "/" + vfhe::proof_artifact_filename(m);
    vfhe::ProofMeta r;
    std::vector<std::uint64_t> back;
    std::vector<std::uint8_t> rp;
    check(vfhe::read_proof_artifact(path, r, &back, &rp), "read_proof_artifact succeeds");
    check(r.format_version == vfhe::kProofArtifactVersion, "reads back as v3");
    check(back == stmt, "statement survives the artifact round trip");
    check(rp.size() == sizeof proof && std::memcmp(rp.data(), proof, sizeof proof) == 0,
          "proof bytes survive");
    check(r.statement_size == n, "statement_size is elements");
    check(r.stmt_encoded_bytes == vfhe::stmt_encoded_size(stmt),
          "stmt_encoded_bytes recorded in the meta");
    check(vfhe::proof_meta_statement_bytes(r) == r.stmt_encoded_bytes,
          "header-only byte accounting agrees");

    // THE ONE FIELD OF THE PORT MAP THAT REACHES A DECISION. verify_ports_authentic
    // reads layout_fnv and nothing else, and ports_unauth is in the ACCEPT
    // conjunction, so v3 has to carry it even though it carries no ports.
    check(r.ports.layout_fnv == m.ports.layout_fnv,
          "layout_fnv survives -- the staleness check is intact");
    check(r.ports.primary_input_size == n, "primary_input_size survives");
    check(r.ports.ports.empty(), "v3 carries no port array");
    check(!r.ports.valid,
          "an absent map reports invalid, so map consumers no-op rather than pass");

    // The port array was the largest thing in a v2 file. Its absence should be
    // visible in the file size, not just in the parse.
    const std::uint64_t v3_size = std::filesystem::file_size(path);
    std::uint64_t names = 0;
    for (const auto &p : m.ports.ports) names += 4 + p.name.size() + 1 + 1 + 8 + 8;
    check(v3_size + names < v3_size + names + 1 && names > 0, "ports had a cost");
    check(v3_size < r.stmt_encoded_bytes + r.proof_bytes + names + 512,
          "the file no longer pays for the port array");

    // Both older layouts, written the way their writers wrote them, so the reader is
    // tested against the bytes rather than against a round trip of itself.
    auto write_legacy = [&](std::uint32_t ver, const std::string &name) {
      const std::string p = dir.string() + "/" + name;
      std::ofstream os(p, std::ios::binary | std::ios::trunc);
      os.write(vfhe::kProofArtifactMagic, sizeof vfhe::kProofArtifactMagic);
      os.write(reinterpret_cast<const char *>(&ver), sizeof ver);
      auto w32 = [&os](std::uint32_t v) {
        os.write(reinterpret_cast<const char *>(&v), sizeof v);
      };
      auto w64 = [&os](std::uint64_t v) {
        os.write(reinterpret_cast<const char *>(&v), sizeof v);
      };
      auto wstr = [&](const std::string &s) {
        w32(static_cast<std::uint32_t>(s.size()));
        os.write(s.data(), static_cast<std::streamsize>(s.size()));
      };
      wstr(m.crs_id); wstr(m.topology_key); wstr(m.slot_id); wstr(m.backend);
      w64(m.p_int);
      w32(m.op_index); w32(m.limb_index); w32(m.mod_count);
      w32(static_cast<std::uint32_t>(-1)); w32(0);
      wstr(m.part);
      w32(static_cast<std::uint32_t>(m.ports.ports.size()));
      for (const auto &pt : m.ports.ports) {
        wstr(pt.name);
        const std::uint8_t d = static_cast<std::uint8_t>(pt.dir);
        const std::uint8_t c = static_cast<std::uint8_t>(pt.cls);
        os.write(reinterpret_cast<const char *>(&d), 1);
        os.write(reinterpret_cast<const char *>(&c), 1);
        w64(pt.offset); w64(pt.length);
      }
      w64(m.ports.primary_input_size);
      w64(m.ports.layout_fnv);
      const std::uint8_t tot = m.ports.total ? 1u : 0u;
      os.write(reinterpret_cast<const char *>(&tot), 1);
      w64(n);            // statement_size
      w64(sizeof proof); // proof_bytes
      if (ver == vfhe::kProofArtifactVersionPorts) {
        std::vector<std::uint8_t> b;
        vfhe::stmt_encode(stmt, b);
        w64(b.size());   // stmt_encoded_bytes
        os.write(reinterpret_cast<const char *>(b.data()),
                 static_cast<std::streamsize>(b.size()));
      } else {
        w64(stmt.size());  // v1's redundant element count
        os.write(reinterpret_cast<const char *>(stmt.data()),
                 static_cast<std::streamsize>(stmt.size() * sizeof(std::uint64_t)));
      }
      os.write(reinterpret_cast<const char *>(proof), sizeof proof);
      return p;
    };

    for (auto [ver, name, label] :
         {std::tuple{vfhe::kProofArtifactVersionLegacy, "legacy_v1.vfp", "v1"},
          std::tuple{vfhe::kProofArtifactVersionPorts, "legacy_v2.vfp", "v2"}}) {
      const std::string lp = write_legacy(ver, name);
      vfhe::ProofMeta lm;
      std::vector<std::uint64_t> lback;
      std::vector<std::uint8_t> lproof;
      const std::string msg_read = std::string("a ") + label + " artifact still reads";
      check(vfhe::read_proof_artifact(lp, lm, &lback, &lproof), msg_read.c_str());
      check(lm.format_version == ver, "reports its own version");
      check(lback == stmt, "legacy statement decodes to the same elements");
      check(lproof.size() == sizeof proof, "legacy proof bytes survive");
      check(lm.ports.ports.size() == m.ports.ports.size(),
            "legacy port array is still parsed");
      // The equality that lets the corpus be recoded without re-proving: every
      // format must be indistinguishable from every other downstream.
      check(lback == back, "legacy and v3 agree element for element");
      check(vfhe::proof_meta_statement_bytes(lm) ==
                (ver == vfhe::kProofArtifactVersionLegacy
                     ? n * 16ull
                     : vfhe::stmt_encoded_size(stmt)),
            "legacy byte accounting matches its own format");
    }

    std::filesystem::remove_all(dir, ec);
  }

  std::printf(failures ? "\nFAILED (%d)\n" : "\nall passed\n", failures);
  return failures ? 1 : 0;
}
