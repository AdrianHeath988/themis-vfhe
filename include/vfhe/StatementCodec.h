// StatementCodec -- what a statement costs ON THE WIRE, as opposed to what it says.
//
// THE STATEMENT IS THE PAYLOAD, NOT A HEADER FOR IT. A lattice-SNARK proof is 74 KB;
// the statement it verifies against is 32 MB (relin, one limb). That ratio is not a
// bug to be fixed by sending less: the construction is succinct in the PROOF and
// never in the statement, verify() reads the whole primary input, and a port is
// compared to its neighbour by value. Every element has to reach the verifier and
// none of it can move into the witness without replacing the proof system.
//
// WHAT WAS ACTUALLY WRONG WAS THE WIDTH. Measured over every artifact this compiler
// has emitted (build/toysmall_proofs, build/toyregion_proofs -- 20 artifacts,
// 6,082,466 elements):
//
//   * the high word of the lo/hi pair was zero in 6,082,466 of 6,082,466 elements,
//     and every low word fit in 32 bits. The prover-bound primes here are 28- and
//     31-bit; the 60-bit slots exist but these boards do not reach them.
//   * the `shared` class -- the bit decompositions restated in every sibling prime's
//     field, which stop a rescale / key-switch proof being vacuous, and which are
//     79% of the payload -- is 0/1 and nothing else. 16 bytes carried one bit.
//
// So the format spent 16 bytes on values whose content was one bit or four bytes,
// and it did that 9.2 million times per program. This codec spends what a block
// needs: a width chosen per block by the writer, bit-packed where the block is
// Boolean, run-elided where it is zero.
//
// THIS CHANGES NO SECURITY PROPERTY, and the reason is worth stating precisely
// because the opposite change (comparing ports by hash) was tried and rejected.
// Both things that consume a statement -- the primary input handed to verify(), and
// the port digests ChainVerifier compares nets by -- are computed from the DECODED
// lo/hi vector (LatticeZKSink.cpp record_proof on the prover side,
// vfhe_verify_tool.cpp from_lohi on the verifier's). Decoding is exact, so both see
// bit-for-bit what they saw before. Ports are still compared by value; there is
// still nothing for an adversary to collide. What shrank is the encoding of bytes
// the verifier holds either way, not the set of bytes it holds.
//
// NON-MINIMAL ENCODINGS ARE ACCEPTED ON PURPOSE. A writer may code a Boolean block
// as LoHi and it will decode to the same statement, so this format is not canonical.
// That is safe here for the same reason the above is: nothing hashes the ENCODED
// bytes, only the decoded values, so two spellings of one statement are one
// statement. A prover gains nothing by choosing the fat spelling -- it pays the
// bytes. Structural slack that would NOT be safe is rejected: a block code out of
// range, a bit block with nonzero padding, a blob that does not decode to exactly
// the declared element count, or trailing bytes after the last block.

#ifndef VFHE_STATEMENT_CODEC_H
#define VFHE_STATEMENT_CODEC_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vfhe {

// Elements per block. A block is the unit that shares a width, so this trades two
// things off: too large and one wide element drags a long run up to 16 bytes, too
// small and the code bytes matter. At 1024 the codes are 0.1% of a u8-coded
// statement and 0.02% of a bit-packed one, and the observed port lengths (the
// `shared` runs are 1.5M elements) are orders of magnitude longer, so a block almost
// never straddles a class boundary.
inline constexpr std::size_t kStmtBlockElems = 1024;

// A SANITY CAP ON THE DECODE ALLOCATION, in elements -- not a limit on how large a
// board's statement may be. The largest this compiler has emitted is 2,048,001
// (relin at N=2^16); this sits two orders above that and far below a size that could
// exhaust memory before the bytes backing it have been read. It exists because
// statement_size arrives from the file: the previous format resized to whatever the
// stream claimed, with no cap at all, so a corrupt length field was an allocation of
// the adversary's choosing. See also stmt_decode's structural bound, which is
// tighter than this whenever the blob is small.
inline constexpr std::uint64_t kMaxStatementSanity = 1ull << 28;

enum class StmtCode : std::uint8_t {
  Zero = 0,  // every element in the block is zero          -> 0 bytes each
  Bits = 1,  // every element is 0 or 1                     -> 1 bit each
  U8 = 2,    //                                                1 byte each
  U16 = 3,   //                                                2 bytes each
  U32 = 4,   //                                                4 bytes each
  U64 = 5,   // high word zero for every element            -> 8 bytes each
  LoHi = 6,  // no assumption at all                        -> 16 bytes each
};

inline constexpr std::uint8_t kStmtCodeMax = 6;

namespace detail {

inline void sc_put(std::vector<std::uint8_t> &out, std::uint64_t v,
                   std::size_t width) {
  for (std::size_t i = 0; i < width; ++i)
    out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

inline std::uint64_t sc_get(const std::uint8_t *p, std::size_t width) {
  std::uint64_t v = 0;
  for (std::size_t i = 0; i < width; ++i)
    v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
  return v;
}

inline std::size_t sc_width(StmtCode c) {
  switch (c) {
    case StmtCode::Zero: return 0;
    case StmtCode::Bits: return 0;  // handled separately -- sub-byte
    case StmtCode::U8:   return 1;
    case StmtCode::U16:  return 2;
    case StmtCode::U32:  return 4;
    case StmtCode::U64:  return 8;
    case StmtCode::LoHi: return 16;
  }
  return 16;
}

// The narrowest code that represents this block exactly.
inline StmtCode sc_choose(const std::uint64_t *lohi, std::size_t count) {
  bool all_zero = true, all_bit = true;
  std::uint64_t lo_or = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint64_t lo = lohi[2 * i], hi = lohi[2 * i + 1];
    if (hi != 0) return StmtCode::LoHi;
    if (lo != 0) all_zero = false;
    if (lo > 1) all_bit = false;
    lo_or |= lo;
  }
  if (all_zero) return StmtCode::Zero;
  if (all_bit) return StmtCode::Bits;
  if (lo_or < (1ull << 8)) return StmtCode::U8;
  if (lo_or < (1ull << 16)) return StmtCode::U16;
  if (lo_or < (1ull << 32)) return StmtCode::U32;
  return StmtCode::U64;
}

inline std::size_t sc_block_bytes(StmtCode c, std::size_t count) {
  if (c == StmtCode::Zero) return 0;
  if (c == StmtCode::Bits) return (count + 7) / 8;
  return sc_width(c) * count;
}

}  // namespace detail

// THE BLOB CARRIES ITS OWN ELEMENT COUNT, in a leading u64, and decoding refuses a
// count that disagrees. Eight bytes on a blob that is hundreds of kilobytes, for a
// property bit-packing would otherwise cost: ceil(count/8) is the same for 862 bits
// and 863, so without this a blob decodes CLEANLY at either length, silently
// shifting every element after the boundary. That the artifact path is protected
// anyway -- statement_size is checked against the size the CRS key was generated for
// (vfhe_verify_tool, `ks != m.statement_size`), and the port map has to tile it
// exactly -- is an argument about one caller, not about the format. A blob handed to
// this decoder with the wrong length should fail loudly rather than decode into a
// shifted statement that then fails as a bad proof somewhere else.
inline constexpr std::size_t kStmtBlobHeaderBytes = 8;

// Encode a lo/hi statement vector. `lohi` is {lo,hi} per element, exactly as
// LatticeZKSink builds it and as verify_one consumes it, so lohi.size() is even.
inline void stmt_encode(const std::vector<std::uint64_t> &lohi,
                        std::vector<std::uint8_t> &out) {
  using namespace detail;
  out.clear();
  const std::size_t n = lohi.size() / 2;
  if (n == 0) return;  // an empty statement is an empty blob, header included
  out.reserve(n + n / 8 + 32);
  sc_put(out, static_cast<std::uint64_t>(n), kStmtBlobHeaderBytes);
  for (std::size_t base = 0; base < n; base += kStmtBlockElems) {
    const std::size_t count =
        (n - base < kStmtBlockElems) ? (n - base) : kStmtBlockElems;
    const std::uint64_t *blk = lohi.data() + 2 * base;
    const StmtCode c = sc_choose(blk, count);
    out.push_back(static_cast<std::uint8_t>(c));
    switch (c) {
      case StmtCode::Zero:
        break;
      case StmtCode::Bits: {
        const std::size_t nb = (count + 7) / 8;
        const std::size_t at = out.size();
        out.resize(at + nb, 0);
        for (std::size_t i = 0; i < count; ++i)
          if (blk[2 * i] & 1ull) out[at + i / 8] |= static_cast<std::uint8_t>(1u << (i % 8));
        break;
      }
      case StmtCode::LoHi:
        for (std::size_t i = 0; i < count; ++i) {
          sc_put(out, blk[2 * i], 8);
          sc_put(out, blk[2 * i + 1], 8);
        }
        break;
      default: {
        const std::size_t w = sc_width(c);
        for (std::size_t i = 0; i < count; ++i) sc_put(out, blk[2 * i], w);
        break;
      }
    }
  }
}

// Bytes stmt_encode would produce, without producing them. Used by the writer to
// fill ProofMeta::stmt_encoded_bytes before the meta is written.
inline std::size_t stmt_encoded_size(const std::vector<std::uint64_t> &lohi) {
  using namespace detail;
  const std::size_t n = lohi.size() / 2;
  if (n == 0) return 0;
  std::size_t total = kStmtBlobHeaderBytes;
  for (std::size_t base = 0; base < n; base += kStmtBlockElems) {
    const std::size_t count =
        (n - base < kStmtBlockElems) ? (n - base) : kStmtBlockElems;
    const StmtCode c = sc_choose(lohi.data() + 2 * base, count);
    total += 1 + sc_block_bytes(c, count);
  }
  return total;
}

// Decode exactly `n_elems` elements out of `len` bytes, or fail.
//
// Every rejection here is a real inconsistency rather than a taste judgement, and
// each one exists because accepting it would let the file, not the format, decide
// something: a code above kStmtCodeMax has no width so the cursor would be lost; a
// truncated payload would read past the buffer; nonzero bit padding is a spelling
// the encoder cannot produce and a channel it should not have; leftover bytes mean
// the blob and the declared count disagree about where the statement ends, which is
// what a torn write looks like.
inline bool stmt_decode(const std::uint8_t *data, std::size_t len,
                        std::uint64_t n_elems,
                        std::vector<std::uint64_t> &lohi) {
  using namespace detail;
  lohi.clear();
  if (n_elems == 0) return len == 0;
  if (n_elems > kMaxStatementSanity) return false;
  if (len < kStmtBlobHeaderBytes) return false;
  // THE STRUCTURAL BOUND, tighter than the sanity cap for any small blob: a block
  // costs at least its code byte, and the most elements a block can stand for is
  // kStmtBlockElems (a Zero block, the only one that is pure expansion). So a blob
  // of `len` bytes cannot honestly account for more than that many elements, and a
  // header claiming otherwise is refused before anything is sized.
  if (n_elems > static_cast<std::uint64_t>(len - kStmtBlobHeaderBytes) *
                    kStmtBlockElems)
    return false;
  if (detail::sc_get(data, kStmtBlobHeaderBytes) != n_elems) return false;

  const std::size_t n = static_cast<std::size_t>(n_elems);
  lohi.resize(2 * n, 0);

  std::size_t cur = kStmtBlobHeaderBytes, base = 0;
  while (base < n) {
    if (cur >= len) return false;
    const std::uint8_t raw = data[cur++];
    if (raw > kStmtCodeMax) return false;
    const StmtCode c = static_cast<StmtCode>(raw);
    const std::size_t count =
        (n - base < kStmtBlockElems) ? (n - base) : kStmtBlockElems;
    const std::size_t need = sc_block_bytes(c, count);
    if (need > len - cur) return false;
    const std::uint8_t *p = data + cur;
    std::uint64_t *blk = lohi.data() + 2 * base;
    switch (c) {
      case StmtCode::Zero:
        break;  // lohi was zero-initialised
      case StmtCode::Bits: {
        for (std::size_t i = 0; i < count; ++i)
          blk[2 * i] = (p[i / 8] >> (i % 8)) & 1u;
        const std::size_t tail = count % 8;
        if (tail && (p[need - 1] >> tail) != 0) return false;
        break;
      }
      case StmtCode::LoHi:
        for (std::size_t i = 0; i < count; ++i) {
          blk[2 * i] = sc_get(p + 16 * i, 8);
          blk[2 * i + 1] = sc_get(p + 16 * i + 8, 8);
        }
        break;
      default: {
        const std::size_t w = sc_width(c);
        for (std::size_t i = 0; i < count; ++i) blk[2 * i] = sc_get(p + w * i, w);
        break;
      }
    }
    cur += need;
    base += count;
  }
  return cur == len;
}

inline bool stmt_decode(const std::vector<std::uint8_t> &blob,
                        std::uint64_t n_elems,
                        std::vector<std::uint64_t> &lohi) {
  return stmt_decode(blob.data(), blob.size(), n_elems, lohi);
}

}  // namespace vfhe

#endif
