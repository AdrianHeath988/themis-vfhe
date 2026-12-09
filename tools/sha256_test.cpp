// sha256_test: vfhe/Sha256.h against the published SHA-256 vectors, and
// digest_values against the fixed vectors expect_gen_test.go asserts.
//
// Two separate contracts, both of which fail silently if broken:
//   - the hash itself. It summarises the evaluation key; a wrong hash still
//     produces 32 consistent-looking bytes, and every proof would still agree with
//     every other, so nothing in a run would notice.
//   - the AGREEMENT with Go. digest_values is computed here and reproduced in the
//     Lattigo runtime (expect_gen.go's digestOf), and a drift makes every evk
//     endpoint report MISMATCH -- which reads like a substituted key, i.e. the
//     exact alarm the mechanism exists to raise, for a reason that is a hashing bug.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "vfhe/Sha256.h"

namespace {

int failures = 0;

void check(bool cond, const char *what) {
  std::printf(cond ? "  ok:   %s\n" : "  FAIL: %s\n", what);
  if (!cond) ++failures;
}

std::string hex(const std::uint8_t *d, std::size_t n) {
  static const char *k = "0123456789abcdef";
  std::string s;
  for (std::size_t i = 0; i < n; ++i) {
    s += k[d[i] >> 4];
    s += k[d[i] & 0xf];
  }
  return s;
}

std::string sha_hex(const std::string &in) {
  vfhe::Sha256 h;
  h.update(in.data(), in.size());
  std::uint8_t d[32];
  h.final(d);
  return hex(d, 32);
}

}  // namespace

int main() {
  std::printf("== sha256 ==\n");

  // FIPS 180-4 / NIST vectors. The empty input is included on purpose: it is the
  // one an implementation most often gets wrong (the padding block is all there
  // is) and the one a live run never produces.
  check(sha_hex("") ==
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "empty input");
  check(sha_hex("abc") ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "\"abc\"");
  check(sha_hex("The quick brown fox jumps over the lazy dog") ==
            "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592",
        "pangram");
  // 200 bytes: more than three blocks, so the streaming path and the length
  // encoding both get exercised.
  check(sha_hex(std::string(200, 'a')) ==
            "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5",
        "200 x 'a' (multi-block)");

  // Incremental updates must give the same digest as one shot -- observe_ports
  // hands values in one go, but the evk stream is long enough that a caller may
  // reasonably chunk it.
  {
    vfhe::Sha256 h;
    h.update("The quick brown fox ", 20);
    h.update("jumps over the lazy dog", 23);
    std::uint8_t d[32];
    h.final(d);
    check(hex(d, 32) ==
              "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592",
          "chunked updates match one shot");
  }

  std::printf("\n== digest_values (shared with expect_gen.go) ==\n");
  {
    auto eq = [](const std::vector<std::uint64_t> &got,
                 const std::uint64_t (&want)[4]) {
      if (got.size() != 4) return false;
      for (int i = 0; i < 4; ++i)
        if (got[static_cast<std::size_t>(i)] != want[i]) return false;
      return true;
    };
    const std::uint64_t w_empty[4] = {0x141cfc9842c4b0e3ULL, 0x24b96f99c8f4fb9aULL,
                                      0x4c939b64e441ae27ULL, 0x55b852781b9995a4ULL};
    check(eq(vfhe::digest_values({}), w_empty), "empty port");

    const std::uint64_t w_123[4] = {0x21e5efbc804eb604ULL, 0xbceeb665654d8c67ULL,
                                    0xb5cc00a6301179e2ULL, 0x10511538551b3ed2ULL};
    check(eq(vfhe::digest_values({1, 0, 2, 0, 3, 0}), w_123),
          "three residues as (lo, hi) pairs");

    std::vector<std::uint64_t> big;
    big.reserve(2048);
    for (int i = 0; i < 1024; ++i) {
      big.push_back(static_cast<std::uint64_t>(i) * 2654435761ULL);
      big.push_back(0);
    }
    const std::uint64_t w_big[4] = {0x13b6af3919ac8aaeULL, 0x841fdc251bdfe761ULL,
                                    0x4f8646472560d9fcULL, 0x2f7780a76f0732e6ULL};
    check(eq(vfhe::digest_values(big), w_big), "1024 residues (evk-shaped)");

    // A digest is 4 words WHATEVER the port's size -- the property that makes evk
    // affordable to carry at all.
    check(vfhe::digest_values(std::vector<std::uint64_t>(1u << 17, 5)).size() == 4,
          "a 128k-word port still digests to 4 words");
  }

  std::printf(failures ? "\nFAILED (%d)\n" : "\nall passed\n", failures);
  return failures ? 1 : 0;
}
