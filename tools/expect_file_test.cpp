// expect_file_test: the binary endpoint-expectation format (vfhe/ExpectFile.h).
//
// This format is written by Go (lib/Runtime/lattigo/expect_gen.go, asserted by
// expect_gen_test.go) and read by C++ (vfhe_verify_tool --expect). Neither build
// can see the other, so a layout drift would show up only as a verify run where
// every record is [UNKNOWN] and every endpoint [UNPINNED] -- which reads like a
// program mismatch, not like a byte-order slip.
//
// The bytes below are therefore laid out BY HAND from the spec rather than by
// round-tripping the loader against a writer that shares its assumptions. The Go
// test encodes the same spec independently; between them the contract is pinned
// from both sides.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "vfhe/ExpectFile.h"

namespace {

int failures = 0;

void check(bool cond, const char *what) {
  if (!cond) {
    std::printf("  FAIL: %s\n", what);
    ++failures;
  } else {
    std::printf("  ok:   %s\n", what);
  }
}

// Little-endian appenders: the format is LE on the wire regardless of host, and
// writing through these (rather than memcpy of a native integer) is what makes
// the test an assertion about the FORMAT.
void put_u32(std::vector<char> &b, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
void put_u64(std::vector<char> &b, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
void put_str(std::vector<char> &b, const std::string &s) {
  b.insert(b.end(), s.begin(), s.end());
}

std::string write_temp(const std::vector<char> &bytes) {
  std::string path = "/tmp/vfhe_expect_test.bin";
  std::ofstream o(path, std::ios::binary);
  o.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  o.close();
  return path;
}

}  // namespace

int main() {
  std::printf("== expect file format ==\n");

  // --- a well-formed file, laid out from the spec -------------------------
  //   magic | u32 count | { u32 name_len, name, u64 nvals, u64[2*nvals] }*
  {
    std::vector<char> b;
    put_str(b, "VFHEXPC\x01");
    put_u32(b, 2);

    // Record 0: a bootstrap sub-op's EvalMod plaintext at limb 0. The name is
    // exactly what ChainVerifier renders for a CONSTANT port, sub-op base 1<<24.
    const std::string n0 = "k16777216:pt@0";
    put_u32(b, static_cast<std::uint32_t>(n0.size()));
    put_str(b, n0);
    put_u64(b, 3);
    for (std::uint64_t v : {1ull, 2ull, 3ull}) {
      put_u64(b, v);  // lo: the canonical residue
      put_u64(b, 0);  // hi: an RNS residue is < 2^64
    }

    // Record 1: one element, full 64-bit residue.
    const std::string n1 = "k16777217:pt@5";
    put_u32(b, static_cast<std::uint32_t>(n1.size()));
    put_str(b, n1);
    put_u64(b, 1);
    put_u64(b, 0xdeadbeefcafef00dull);
    put_u64(b, 0);

    std::map<std::string, vfhe::Expectation> out;
    check(vfhe::load_expectations_binary(write_temp(b), out), "loads a valid file");
    check(out.size() == 2, "two records");
    check(out.count(n0) == 1 && out[n0].vals.size() == 6, "record 0 has 2n values");
    check(out.count(n0) == 1 && out[n0].vals[0] == 1 && out[n0].vals[1] == 0 &&
              out[n0].vals[4] == 3,
          "record 0 values are (lo, hi) pairs in statement order");
    check(out.count(n1) == 1 && out[n1].vals.size() == 2 &&
              out[n1].vals[0] == 0xdeadbeefcafef00dull,
          "a full-width residue survives");
  }

  // --- a file that is not this format at all ------------------------------
  //
  // Must be rejected rather than half-read: load_expectations falls back to the
  // TEXT reader on a false return, and the text reader would happily accept a
  // binary header's bytes as junk lines and report "nothing pinned" -- i.e. a
  // silently unpinned run instead of an error.
  {
    std::vector<char> b;
    put_str(b, "# vfhe endpoint dump\n");
    std::map<std::string, vfhe::Expectation> out;
    check(!vfhe::load_expectations_binary(write_temp(b), out),
          "a text file is rejected, not partly parsed");
  }

  // --- truncation ---------------------------------------------------------
  //
  // A count that promises more records than the file holds must fail. Returning
  // the records it did manage to read would pin SOME endpoints and leave the rest
  // silently unpinned.
  {
    std::vector<char> b;
    put_str(b, "VFHEXPC\x01");
    put_u32(b, 2);
    const std::string n0 = "k16777216:pt@0";
    put_u32(b, static_cast<std::uint32_t>(n0.size()));
    put_str(b, n0);
    put_u64(b, 1);
    put_u64(b, 42);
    put_u64(b, 0);
    // ... and then nothing, though the header claimed a second record.
    std::map<std::string, vfhe::Expectation> out;
    check(!vfhe::load_expectations_binary(write_temp(b), out),
          "a truncated file is rejected");
  }

  // --- an absurd name length ---------------------------------------------
  {
    std::vector<char> b;
    put_str(b, "VFHEXPC\x01");
    put_u32(b, 1);
    put_u32(b, 0xffffffffu);  // would otherwise try to allocate 4GB
    std::map<std::string, vfhe::Expectation> out;
    check(!vfhe::load_expectations_binary(write_temp(b), out),
          "an out-of-range name length is rejected, not allocated");
  }

  // --- the WRITER round-trips through the reader --------------------------
  // The two halves live in one header precisely so they cannot drift, but "cannot
  // drift" is a claim about a file nobody read back. A digested (Global) record is
  // in here on purpose: it holds four words that are not field elements at all, and
  // the format carries them as two (lo, hi) "elements" -- the one case where nvals
  // is not the obvious thing.
  {
    vfhe::ExpectSet es;
    es.path = "/tmp/vfhe_expect_rt.bin";
    es.add("x0:0.1@2", {7, 0, 8, 0, 9, 0});
    es.add("g:evk[relin__Q14_28__g1].1.0@0", {1, 2, 3, 0xdeadbeefcafef00dull});
    es.add("x0:0.1@2", {99, 0});  // a repeat is dropped, not appended
    check(es.recs.size() == 2, "add() dedupes by net");
    check(es.flush("round-trip test"), "flush writes the file");

    std::map<std::string, vfhe::Expectation> out;
    check(vfhe::load_expectations_binary(es.path, out),
          "the reader accepts what the writer produced");
    check(out.size() == 2, "both records round-trip");
    check(out["x0:0.1@2"].vals == std::vector<std::uint64_t>({7, 0, 8, 0, 9, 0}),
          "a value record survives byte for byte (and the FIRST write won)");
    check(out["g:evk[relin__Q14_28__g1].1.0@0"].vals ==
              std::vector<std::uint64_t>({1, 2, 3, 0xdeadbeefcafef00dull}),
          "a 4-word digest record survives byte for byte");
    std::remove(es.path.c_str());
  }

  // --- the negative-test knob corrupts exactly one matching record --------
  // A knob that quietly does nothing turns REJECT into evidence the check works
  // when it does not; one that corrupts everything says nothing about which net
  // carries the pin.
  {
    setenv("HECATE_EXPECT_NEGTEST", "g:evk[", 1);
    vfhe::ExpectSet es;
    es.path = "/tmp/vfhe_expect_neg.bin";
    es.add("k4:pt@0", {7, 0});
    es.add("g:evk[K].0.0@0", {1, 2, 3, 4});
    es.add("g:evk[K].0.1@0", {5, 6, 7, 8});
    check(es.recs[0].second[0] == 7, "a non-matching record is untouched");
    check(es.recs[1].second[0] == (1u ^ 1u), "the first matching record is corrupted");
    check(es.recs[2].second[0] == 5, "a second matching record is not");
    unsetenv("HECATE_EXPECT_NEGTEST");
    vfhe::ExpectSet clean;
    clean.path = "x";
    clean.add("g:evk[K].0.0@0", {1, 2, 3, 4});
    check(clean.recs[0].second[0] == 1 && !clean.fired,
          "unset: every value untouched");
  }

  // --- seed_from joins the client's two passes ----------------------------
  // The setup probe pins the evaluation keys and the plaintext constants; the
  // post-run boundary pass adds the ciphertexts the client sent and got back. The
  // second has to start from the first's records so ONE file carries the whole
  // pinning -- vfhe_verify_tool takes a single --expect path, and a record naming a
  // net that is not an endpoint is itself an error, so two files cannot both be
  // passed.
  {
    const std::string p = "/tmp/vfhe_expect_seed.bin";
    {
      vfhe::ExpectSet setup;  // pass 1: what setup-time knowledge covers
      setup.path = p;
      setup.add("g:evk[K].0.0@0", {1, 2, 3, 4});
      setup.add("k4:pt@0", {7, 0});
      check(setup.flush("seed test pass 1"), "pass 1 writes");
    }
    vfhe::ExpectSet boundary;  // pass 2: the client's own ciphertexts
    boundary.path = p;
    check(boundary.seed_from(p), "pass 2 seeds from pass 1's manifest");
    check(boundary.recs.size() == 2, "seeded records are carried forward");
    boundary.add("x0:0.0@0", {11, 0});
    check(boundary.recs.size() == 3, "the boundary record is appended");
    // Seeding must not lose the dedup index, or a net could be recorded twice with
    // different values and the conflict would go unreported.
    boundary.add("k4:pt@0", {99, 0});
    check(boundary.recs.size() == 3, "seeded nets stay deduped");
    check(boundary.flush("seed test pass 2"), "pass 2 writes the merged manifest");

    std::map<std::string, vfhe::Expectation> merged;
    check(vfhe::load_expectations_binary(p, merged), "the merged file reads back");
    check(merged.size() == 3, "the merged manifest carries BOTH passes");
    check(merged["g:evk[K].0.0@0"].vals ==
              std::vector<std::uint64_t>({1, 2, 3, 4}),
          "the setup pass's evk digest survives the merge");
    check(merged["k4:pt@0"].vals == std::vector<std::uint64_t>({7, 0}),
          "a seeded record keeps its FIRST value");
    check(merged["x0:0.0@0"].vals == std::vector<std::uint64_t>({11, 0}),
          "the boundary pass's ciphertext record is present");
    std::remove(p.c_str());
  }

  // A missing manifest is not fatal -- pinning only the boundary is a coherent,
  // weaker posture -- but it must be reported so the caller can say so.
  {
    vfhe::ExpectSet es;
    es.path = "x";
    check(!es.seed_from("/tmp/vfhe_expect_does_not_exist.bin"),
          "seed_from reports a missing manifest");
    check(es.recs.empty(), "a failed seed leaves the set empty");
  }

  std::remove("/tmp/vfhe_expect_test.bin");
  std::printf(failures ? "\nFAILED (%d)\n" : "\nall passed\n", failures);
  return failures ? 1 : 0;
}
