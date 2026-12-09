// Boundary port maps for the bootstrap boards (ConnectSpec.h / ChainVerifier.h).
//
// Until these existed every bootstrap proof reached the chain verifier with
// nothing to say: it could check each proof individually and still not know
// whether two of them were about the same ciphertext. A port map is what makes
// "this proof's output" an addressable thing — a named slice of the very
// primary_input() vector the SNARK verifier was handed.
//
// Which makes a WRONG port map worse than none at all. It does not fail loudly:
// it compares two honest proofs against slices that were never the same wire and
// reports a broken hand-off, or — the dangerous direction — lines up two slices
// that happen to agree and reports composition that was never checked. So this
// tests the addressing itself, not just that a spec came back:
//
//   1. Every port's offset/length lands EXACTLY on the board variables it names,
//      re-derived from the allocated variable indices rather than from N and
//      ctSize (which is the whole reason add_connect reads indices too).
//   2. Every port is inside the public statement. A port into the auxiliary
//      region would address a value the verifier never sees.
//   3. Ports do not overlap, and the in/out directions are the ones the
//      dataflow actually has.
//   4. ModUp's two sides publish opposite ends: producing the shared coefficient
//      it consumed, consuming the eval-domain lift it produced.

#include "vfhe/protoboard_generator_Lattigo.h"

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using Fp = Fp_b28_template_pp<LWE::B28FpParamsBase12>;
using FieldT = libff::Fr<Fp>;

namespace {

int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

// Ports are now CLASSIFIED, and every public wire must be claimed by exactly one
// of them (ConnectSpec's totality check). So "x is not a port" is no longer the
// right question -- an unclaimed wire is a keygen error. The question is whether a
// wire is a BOUNDARY, i.e. something two proofs must agree on, versus a constant
// the caller pins or advice another proof pins. These assertions check the class.
std::size_t nBoundary(const vfhe::ConnectSpec &s) {
  std::size_t n = 0;
  for (const auto &p : s.ports)
    if (p.cls == vfhe::PortClass::Boundary) ++n;
  return n;
}

bool allClass(const vfhe::ConnectSpec &s, const std::string &prefix,
              vfhe::PortClass cls) {
  bool any = false;
  for (const auto &p : s.ports)
    if (p.name.rfind(prefix, 0) == 0) {
      any = true;
      if (p.cls != cls) return false;
    }
  return any;
}

const vfhe::ConnectPort *find(const vfhe::ConnectSpec &s, const std::string &n) {
  for (const auto &p : s.ports)
    if (p.name == n) return &p;
  return nullptr;
}

// Does `port` address exactly `v[comp*N .. comp*N+N)`? Offsets are 0-based into
// primary_input(); libsnark variable indices are 1-based with 0 the constant ONE.
bool addresses(const vfhe::ConnectPort *p,
               const libsnark::pb_variable_array<FieldT> &v, std::size_t comp,
               std::size_t N) {
  if (!p || (comp + 1) * N > v.size()) return false;
  return p->offset == static_cast<std::size_t>(v[comp * N].index) - 1 &&
         p->length == N;
}

// Public-region containment + pairwise disjointness.
void structural(const vfhe::ConnectSpec &s, const std::string &tag) {
  check(s.valid, tag + ": spec is valid");
  bool inside = true;
  for (const auto &p : s.ports)
    if (p.offset + p.length > s.primary_input_size) inside = false;
  check(inside, tag + ": every port lies inside the public statement");

  std::vector<std::pair<std::size_t, std::size_t>> iv;
  for (const auto &p : s.ports) iv.push_back({p.offset, p.offset + p.length});
  std::sort(iv.begin(), iv.end());
  bool disjoint = true;
  for (std::size_t i = 1; i < iv.size(); ++i)
    if (iv[i].first < iv[i - 1].second) disjoint = false;
  check(disjoint, tag + ": ports are pairwise disjoint");
}

}  // namespace

int main() {
  Fp::init_public_params();
  const std::size_t N = 16, ctSize = 2;
  const std::uint64_t kQ0 = 576475045954584577ULL;
  const FieldT psi = FieldT(3);

  // ---- ModUp, producing side: the shared q0 coefficient in, NTT(a) out. ----
  // Every board of one ModUp shares a sub-op now, so names carry the component.
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_modup<FieldT>(
        pb, N, /*producing=*/true, kQ0, psi, /*strict=*/false);
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, N);
    structural(s, "modup/producing");
    const auto *in = find(s, "in0.0");
    check(addresses(in, bd.val, 0, N), "modup/producing: in0.0 == val");
    check(in && in->dir == vfhe::PortDir::In, "modup/producing: in0.0 is an input");
    const auto *out = find(s, "out.0");
    check(addresses(out, bd.eval, 0, N) && out->dir == vfhe::PortDir::Out,
          "modup/producing: out.0 == NTT(a), the lifted ciphertext's limb 0");
    check(nBoundary(s) == 2, "modup/producing: in0.0 and out.0 are the boundary");
    // Shared, not Advice: the bit decomposition is restated by every consuming
    // proof in a different prime field, and bits are 0/1 everywhere, so this is
    // the one thing that CAN agree across the family. That agreement is what
    // stops each per-prime lift being independently satisfiable.
    check(allClass(s, "c0.bits.", vfhe::PortClass::Shared),
          "modup/producing: the shared bits are classified Shared");
  }

  // ---- ModUp, consuming side: publishes the eval-domain lift. --------------
  {
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_modup<FieldT>(
        pb, N, /*producing=*/false, kQ0, psi, /*strict=*/true);
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, N);
    structural(s, "modup/consuming");
    const auto *out = find(s, "out.1");
    check(addresses(out, bd.eval, 0, N), "modup/consuming(V[1]): out.1 == eval");
    check(out && out->dir == vfhe::PortDir::Out, "modup/consuming: out.1 is an output");
    // The coeff-domain lift is intra-op: no other proof carries it, so a port for
    // it could only ever be reported as dangling.
    check(nBoundary(s) == 1,
          "modup/consuming: eval is the only boundary; the coeff lift is advice");
    check(allClass(s, "c1.lift", vfhe::PortClass::Advice) &&
              allClass(s, "c1.wrap", vfhe::PortClass::Advice) &&
              allClass(s, "c1.bits.", vfhe::PortClass::Shared),
          "modup/consuming: lift and centering wrap are advice, bits shared");
  }

  // ---- LinearTransform: K rotated operands in, one inner sum out. ----------
  {
    const std::size_t K = 3;
    const std::string kLt = "LINTRANS_STEP2_N3_LIMB_0_Q0_28";
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_lineartransform<FieldT>(pb, N, ctSize, K);
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, N, kLt);
    structural(s, "lintrans");
    bool all = true;
    for (std::size_t k = 0; k < K; ++k)
      for (std::size_t c = 0; c < ctSize; ++c) {
        const auto *p = find(s, "in" + std::to_string(k) + "." + std::to_string(c));
        if (!addresses(p, bd.in[k], c, N) || p->dir != vfhe::PortDir::In) all = false;
      }
    check(all, "lintrans: in<k>.<comp> addresses bd.in[k] component-wise");
    bool outs = true;
    for (std::size_t c = 0; c < ctSize; ++c) {
      const auto *p = find(s, "out." + std::to_string(c));
      if (!addresses(p, bd.out, c, N) || p->dir != vfhe::PortDir::Out) outs = false;
    }
    check(outs, "lintrans: out.<comp> addresses bd.out component-wise");
    // The diagonals are a GLOBAL constant now, not a baked coefficient: claimed as
    // ports (or coverage fails) and pinned by digest (or a prover picks its own
    // decoding matrix).
    check(allClass(s, "w[", vfhe::PortClass::Global),
          "lintrans: the DFT diagonals are a GLOBAL constant, pinned by digest");
    check(find(s, "w[" + kLt + "].0") != nullptr,
          "lintrans: the diagonal port names the matrix step it belongs to");
    check(s.ports.size() == (K + 1) * ctSize + K,
          "lintrans: (K+1)*ctSize ports, no diagonals among them");
  }

  // ---- PermuteAccumulate: G giant-step inputs, one accumulated output. -----
  {
    const std::size_t G = 3;
    std::vector<std::vector<std::size_t>> idx(G, std::vector<std::size_t>(N));
    for (std::size_t g = 0; g < G; ++g)
      for (std::size_t m = 0; m < N; ++m) idx[g][m] = (m + g) % N;
    libsnark::protoboard<FieldT> pb;
    auto bd =
        vfhe::pbgen::lattigo::gen_board_permaccum<FieldT>(pb, N, ctSize, G, idx);
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, N);
    structural(s, "permaccum");
    bool all = true;
    for (std::size_t g = 0; g < G; ++g)
      for (std::size_t c = 0; c < ctSize; ++c) {
        const auto *p = find(s, "in" + std::to_string(g) + "." + std::to_string(c));
        if (!addresses(p, bd.in[g], c, N) || p->dir != vfhe::PortDir::In) all = false;
      }
    check(all, "permaccum: in<g>.<comp> addresses bd.in[g] component-wise");
    bool outs = true;
    for (std::size_t c = 0; c < ctSize; ++c) {
      const auto *p = find(s, "out." + std::to_string(c));
      if (!addresses(p, bd.out, c, N) || p->dir != vfhe::PortDir::Out) outs = false;
    }
    check(outs, "permaccum: out.<comp> addresses bd.out component-wise");
    check(s.ports.size() == (G + 1) * ctSize,
          "permaccum: (G+1)*ctSize ports, no index maps among them");
  }

  // ---- The layout fnv is part of the key's identity. -----------------------
  // Two boards that differ in port layout must not be interchangeable, so the
  // fnv has to move when the layout does.
  {
    libsnark::protoboard<FieldT> pb3, pb4;
    auto b3 = vfhe::pbgen::lattigo::gen_board_lineartransform<FieldT>(pb3, N, ctSize, 3);
    auto b4 = vfhe::pbgen::lattigo::gen_board_lineartransform<FieldT>(pb4, N, ctSize, 4);
    const auto s3 = vfhe::pbgen::add_connect<FieldT>(pb3, b3, N, "K3");
    const auto s4 = vfhe::pbgen::add_connect<FieldT>(pb4, b4, N, "K4");
    check(s3.layout_fnv != 0 && s3.layout_fnv != s4.layout_fnv,
          "lintrans: a different diagonal count is a different port layout");
  }

  // ---- The multi-P key-switch family. -------------------------------------
  // Most of the bootstrap's proof volume, and the place where "what is NOT a
  // port" carries the most weight: the digits are the same integer in another
  // field and the evk is a circuit constant, so porting either would report
  // conflicts on honest proofs.
  {
    const std::size_t d = 3, nComp = 2, B = 8;
    std::vector<FieldT> pow2(B, FieldT::one());
    std::vector<std::size_t> Bd(d, 8);
    std::vector<std::vector<FieldT>> pow2d(d, std::vector<FieldT>(8, FieldT::one()));
    std::vector<FieldT> grpHalf(d, FieldT::zero());
    std::vector<std::uint64_t> ridx(N);
    for (std::size_t m = 0; m < N; ++m) ridx[m] = m;

    // The evk net's key identity: on a real dispatch this is the topology key,
    // which fixes which published key and which slice of it the board reads.
    const std::string kKeyId = "MPKS_L4_P2_D3_G5_LIMB_0_Q0_28";

    // Q factor: the M_k box.
    libsnark::protoboard<FieldT> pbq;
    auto bq = vfhe::pbgen::lattigo::gen_board_relin_multip<FieldT>(
        pbq, N, d, nComp, /*isQ=*/true, B, pow2, FieldT::zero(), FieldT::one(),
        psi, Bd, pow2d, grpHalf, ridx.data());
    const auto sq = vfhe::pbgen::add_connect<FieldT>(pbq, bq, N, kKeyId);
    structural(sq, "mpks/Q");
    bool io = true;
    for (std::size_t k = 0; k < nComp; ++k) {
      const auto *i = find(sq, "in0." + std::to_string(k));
      const auto *o = find(sq, "out." + std::to_string(k));
      if (!i || i->offset != static_cast<std::size_t>(bq.cin_arr[k][0].index) - 1 ||
          i->length != N || i->dir != vfhe::PortDir::In) io = false;
      if (!o || o->offset != static_cast<std::size_t>(bq.res_arr[k][0].index) - 1 ||
          o->length != N || o->dir != vfhe::PortDir::Out) io = false;
    }
    check(io, "mpks/Q: in0.<k> == cin_arr[k], out.<k> == res_arr[k]");
    check(nBoundary(sq) == 2 * nComp,
          "mpks/Q: the M_k box is the only boundary");
    check(allClass(sq, "evk[", vfhe::PortClass::Global),
          "mpks/Q: the evaluation key is GLOBAL (one net per key, digest-valued)");
    check(find(sq, "evk[" + kKeyId + "].0.0") != nullptr,
          "mpks/Q: the evk port names the KEY, so proofs sharing it share a net");
    check(allClass(sq, "modup_in.", vfhe::PortClass::Advice),
          "mpks/Q: the digits are advice (cross-field, tied by their bits)");

    // P factor: no ciphertext output, so no ports at all.
    libsnark::protoboard<FieldT> pbp;
    auto bp = vfhe::pbgen::lattigo::gen_board_relin_multip<FieldT>(
        pbp, N, d, nComp, /*isQ=*/false, B, pow2, FieldT::zero(), FieldT::zero(),
        psi, Bd, pow2d, grpHalf, ridx.data());
    const auto sp = vfhe::pbgen::add_connect<FieldT>(pbp, bp, N, kKeyId);
    // VALID with an EMPTY boundary. This used to assert !valid, from when a P
    // factor was treated as having nothing to say; it does. A P factor produces no
    // ciphertext, so no In/Out ports -- but its statement still carries the evk and
    // the mod-up/mod-down bit decompositions, and those bits are the PRODUCING side
    // of the cross-prime tie every base factor restates. Invalidating the spec
    // drops them, leaving the tie with one endpoint, which the chain checker can
    // only report as "restated by a single proof", i.e. unchecked.
    check(sp.valid && nBoundary(sp) == 0,
          "mpks/P: no boundary, but the spec stays valid so its shared bits count");
    check(allClass(sp, "evk[", vfhe::PortClass::Global),
          "mpks/P: still claims its constants -- an unclaimed wire is a keygen error");
  }

  // ---- Split key-switch: the partials must not collide across digits. ------
  {
    const std::size_t d = 3, ctOut = 2, B = 8;
    std::vector<FieldT> pow2d(8, FieldT::one()), pow2(B, FieldT::one());
    std::vector<std::uint64_t> ridx(N);
    for (std::size_t m = 0; m < N; ++m) ridx[m] = m;

    // Same key for all d digits: they are digits of ONE key-switch, so the digit
    // index in the port name is what keeps them off each other's evk net.
    const std::string kKeyId = "MPKSD_L4_P2_D3_G5_LIMB_0_Q0_28";
    std::vector<std::string> digit_names;
    for (std::size_t di = 0; di < d; ++di) {
      libsnark::protoboard<FieldT> pb;
      auto bd = vfhe::pbgen::lattigo::gen_board_relin_multip_digit<FieldT>(
          pb, N, ctOut, 8, pow2d, FieldT::zero(), psi);
      const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, di, kKeyId, N);
      structural(s, "mpksd/digit" + std::to_string(di));
      bool ok = nBoundary(s) == ctOut;
      for (std::size_t k = 0; k < ctOut; ++k) {
        const std::string n = "t." + std::to_string(di) + "." + std::to_string(k);
        const auto *p = find(s, n);
        if (!p || p->offset != static_cast<std::size_t>(bd.partial[k][0].index) - 1 ||
            p->length != N || p->dir != vfhe::PortDir::Out) ok = false;
        digit_names.push_back(n);
      }
      check(ok, "mpksd/digit" + std::to_string(di) +
                    ": t.<di>.<k> == partial[k], the only boundary ports");
    }
    // The whole point of the sub-index: d*ctOut DISTINCT names. Without it every
    // digit would emit "t.<k>" and land on one net carrying different values.
    std::sort(digit_names.begin(), digit_names.end());
    check(std::unique(digit_names.begin(), digit_names.end()) == digit_names.end(),
          "split key-switch: every (digit, component) partial has its own name");

    // Combine, Q factor: consumes every digit's partial for ITS component and
    // closes the box.
    const std::size_t comp = 1;
    libsnark::protoboard<FieldT> pbc;
    auto bc = vfhe::pbgen::lattigo::gen_board_relin_multip_combine<FieldT>(
        pbc, N, d, /*isQ=*/true, B, pow2, FieldT::zero(), FieldT::one(), psi);
    // A non-identity automorphism: the board must not depend on it, but the port
    // must carry it.
    std::vector<std::uint64_t> gal(N);
    for (std::size_t m = 0; m < N; ++m) gal[m] = (m * 5 + 3) % N;
    const auto sc = vfhe::pbgen::add_connect<FieldT>(pbc, bc, comp, gal.data(), N);
    structural(sc, "mpksc/Q");
    bool ok = true;
    for (std::size_t i = 0; i < d; ++i) {
      const auto *p =
          find(sc, "t." + std::to_string(i) + "." + std::to_string(comp));
      if (!p || p->offset != static_cast<std::size_t>(bc.partial[i][0].index) - 1 ||
          p->dir != vfhe::PortDir::In) ok = false;
    }
    check(ok, "mpksc/Q: t.<i>.<comp> consumes every digit board's partial");
    const auto *ci = find(sc, "in0." + std::to_string(comp));
    const auto *co = find(sc, "out." + std::to_string(comp));
    check(ci && ci->offset == static_cast<std::size_t>(bc.cin[0].index) - 1 &&
              co && co->offset == static_cast<std::size_t>(bc.res[0].index) - 1,
          "mpksc/Q: in0.<comp> == cin, out.<comp> == res");
    // The automorphism moved OUT of the R1CS and ONTO the port. Both halves matter:
    // the board must be Galois-free (so one key serves every rotation) and the port
    // must still apply gamma (so the published value is what the consumer reads).
    check(co && co->perm.size() == N && co->perm[0] == 3 && co->perm[1] == 8,
          "mpksc/Q: the out port carries the automorphism, not the board");
    libsnark::protoboard<FieldT> pbc2;
    auto bc2 = vfhe::pbgen::lattigo::gen_board_relin_multip_combine<FieldT>(
        pbc2, N, d, /*isQ=*/true, B, pow2, FieldT::zero(), FieldT::one(), psi);
    std::vector<std::uint64_t> gal2(N);
    for (std::size_t m = 0; m < N; ++m) gal2[m] = (m * 7 + 1) % N;
    const auto sc2 = vfhe::pbgen::add_connect<FieldT>(pbc2, bc2, comp, gal2.data(), N);
    check(pbc.num_constraints() == pbc2.num_constraints() &&
              sc.layout_fnv == sc2.layout_fnv,
          "mpksc/Q: two Galois elements give ONE key (same R1CS, same layout fnv)");

    // Combine, P factor: partials only -- it produces no ciphertext.
    libsnark::protoboard<FieldT> pbcp;
    auto bcp = vfhe::pbgen::lattigo::gen_board_relin_multip_combine<FieldT>(
        pbcp, N, d, /*isQ=*/false, B, pow2, FieldT::zero(), FieldT::zero(), psi);
    const auto scp = vfhe::pbgen::add_connect<FieldT>(pbcp, bcp, comp, nullptr, N);
    check(nBoundary(scp) == d && find(scp, "out." + std::to_string(comp)) == nullptr,
          "mpksc/P: partials are the only boundary, and there is no result");
  }

  // ---- Standalone div-P mod-down. -----------------------------------------
  {
    const std::size_t nComp = 2, B = 8;
    std::vector<FieldT> pow2(B, FieldT::one());
    libsnark::protoboard<FieldT> pbq;
    auto bq = vfhe::pbgen::lattigo::gen_board_moddown<FieldT>(
        pbq, N, nComp, /*isQ=*/true, B, pow2, FieldT::zero(), FieldT::one(), psi);
    const auto sq = vfhe::pbgen::add_connect<FieldT>(pbq, bq, N);
    structural(sq, "mdp/Q");
    bool io = true;
    for (std::size_t c = 0; c < nComp; ++c) {
      const auto *i = find(sq, "in0." + std::to_string(c));
      const auto *o = find(sq, "out." + std::to_string(c));
      if (!i || i->offset != static_cast<std::size_t>(bq.prod[c][0].index) - 1 ||
          i->dir != vfhe::PortDir::In) io = false;
      if (!o || o->offset != static_cast<std::size_t>(bq.ks[c][0].index) - 1 ||
          o->dir != vfhe::PortDir::Out) io = false;
    }
    check(io, "mdp/Q: in0.<c> == prod (the inner sum), out.<c> == ks");
    check(nBoundary(sq) == 2 * nComp,
          "mdp/Q: prod/ks are the boundary; divround and X bits are advice");
    // divround is pinned by this board's own ModDownP constraints (Advice); the
    // CRT bits are restated by every sibling factor (Shared).
    check(allClass(sq, "divr.", vfhe::PortClass::Advice) &&
              allClass(sq, "xbits.", vfhe::PortClass::Shared),
          "mdp/Q: divround is advice, the CRT bits are shared");

    libsnark::protoboard<FieldT> pbp;
    auto bp = vfhe::pbgen::lattigo::gen_board_moddown<FieldT>(
        pbp, N, nComp, /*isQ=*/false, B, pow2, FieldT::zero(), FieldT::zero(), psi,
        /*p_index=*/2);
    const auto sp = vfhe::pbgen::add_connect<FieldT>(pbp, bp, N);
    structural(sp, "mdp/P");
    bool pin = true;
    for (std::size_t c = 0; c < nComp; ++c) {
      // in0.<c> at the P factor's own limb: the inner sum / accumulate producing
      // it is one multi-limb board, so the P half of the operand has the same
      // producer and the same port name as the Q half (no per-prime slot, no @0).
      const auto *i = find(sp, "in0." + std::to_string(c));
      if (!i || i->offset != static_cast<std::size_t>(bp.prod[c][0].index) - 1 ||
          i->dir != vfhe::PortDir::In || find(sp, "in3." + std::to_string(c) + "@0"))
        pin = false;
    }
    check(pin, "mdp/P: in0.<c> (at the factor's limb) == prodP, the P-side operand");
    check(sp.valid && nBoundary(sp) == nComp,
          "mdp/P: prodP is the boundary; adv (== iNTT(prodP)) is advice");
    check(allClass(sp, "adv.", vfhe::PortClass::Advice),
          "mdp/P: the P-side residue is advice pinned by this board's iNTT");
  }

  // ---- The big-field range closer: its ports ARE the tie. ------------------
  //
  // gen_board_wide_range proves X[j] < M and nothing else. On its own that is a
  // statement about numbers nobody else used: the per-factor proofs bind X mod q_i
  // to a shared bit decomposition in their own small fields, and only the bound
  // makes those bits describe ONE integer. The board published no ports at all, so
  // the verifier never saw the one proof whose entire value is in the connection --
  // and it did not meet the factor proofs in-process either, because a manifest
  // line is one prover process and the range line is its own.
  //
  // So the requirement is not "has a port map" but "has the SAME port names the
  // factor boards give those bits", since a Shared net is "s<op>:<port>" and the
  // whole family shares one sub-op index. These checks are that equality, spelled
  // out against the names mpks_nonboundary_ports emits.
  {
    // 2 groups (ciphertext components) x 3 coefficients, 9-bit modulus.
    const std::size_t groups = 2, per = 3, n = groups * per, B = 9;
    // M = 2^9: the bound is expressed as the CONSTANT'S BITS, never recomposed into
    // a field element -- see PrefixCompare.h for why an arithmetic form is vacuous
    // in a field narrower than M.
    auto mbit = [](std::size_t k) { return k >= 9; };  // M = 512, bits 0..8 clear
    libsnark::protoboard<FieldT> pb;
    auto bd = vfhe::pbgen::lattigo::gen_board_wide_range<FieldT>(pb, n, B, mbit);
    const auto s = vfhe::pbgen::add_connect<FieldT>(pb, bd, "xbits", per);
    structural(s, "wide_range");
    check(s.ports.size() == n, "wide_range: one port per coefficient");
    check(s.total,
          "wide_range: the ports tile the statement (the comparator scratch is "
          "witness, so the statement IS the X bits)");
    check(allClass(s, "xbits.", vfhe::PortClass::Shared),
          "wide_range: the X bits are SHARED -- the cross-prime class, not boundary");
    bool named = true;
    for (std::size_t g = 0; g < groups; ++g)
      for (std::size_t j = 0; j < per; ++j) {
        const auto *p =
            find(s, "xbits." + std::to_string(g) + "." + std::to_string(j));
        const std::size_t flat = g * per + j;
        if (!p || p->offset != static_cast<std::size_t>(bd.xb[flat][0].index) - 1 ||
            p->length != B || p->dir != vfhe::PortDir::In)
          named = false;
      }
    check(named,
          "wide_range: xbits.<group>.<coeff> is group-major over bd.xb -- the same "
          "name the mod-down factor boards publish, so they share one net");
    // ONE board for every group, not one per group. The R1CS does not depend on the
    // grouping, so per-group boards would share a crs_id while presenting different
    // port maps -- and the verifier requires the artifact's map to match the ONE
    // layout_fnv in that key's .meta, so every group past the first would be
    // rejected as unauthenticated. This is that constraint, stated:
    libsnark::protoboard<FieldT> pb1;
    auto bd1 = vfhe::pbgen::lattigo::gen_board_wide_range<FieldT>(pb1, per, B, mbit);
    const auto s1 = vfhe::pbgen::add_connect<FieldT>(pb1, bd1, "xbits", per, 1);
    check(vfhe::pbgen::add_connect<FieldT>(pb1, bd1, "xbits", per, 0).layout_fnv !=
              s1.layout_fnv,
          "wide_range: the group index is part of layout_fnv (hence of the key)");
    // The digit closer uses the mod-UP role name and names its own digit via
    // group_base -- and each digit has its own key, so the layouts may differ.
    const auto sd = vfhe::pbgen::add_connect<FieldT>(pb1, bd1, "dbits", per, 3);
    check(find(sd, "dbits.3.0") != nullptr && find(sd, "xbits.3.0") == nullptr,
          "wide_range: the digit closer publishes dbits.<digit>.<j>, not xbits");
  }

  std::cout << "\n" << (g_fail ? "FAILED" : "PASSED") << " (" << g_fail
            << " failures)\n";
  return g_fail ? 1 : 0;
}
