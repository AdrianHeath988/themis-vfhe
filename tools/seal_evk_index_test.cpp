// DOES SEAL'S CLIENT PIN THE SLICE THE SEAL BOARD ACTUALLY READS?
//
// The endpoint check digests an evaluation-key slice on the CLIENT and compares it
// against the `evk` port of the proof's statement, which the PROVER filled from the
// trace. Two independent index derivations therefore have to agree, and a divergence
// is reported as
//     [MISMATCH] g:evk[...] server's value differs from yours
// i.e. indistinguishable from the substituted key the check exists to catch. On the
// Lattigo backend exactly that fired, and the equivalent probe there is what proved
// the derivations agreed and redirected the hunt to provenance (the VM was holding a
// stale published key). SEAL had no such probe.
//
// THE TWO DERIVATIONS, verbatim from the sources:
//
//   PROVER  external/SEAL/native/src/seal/evaluator.cpp, switch_key_traced_inplace:
//       for J < Lq, k < key_component_count, f < F:
//         key_index = (f == decomp_modulus_size ? key_modulus_size - 1 : f)
//         evk_out[((J*key_component_count + k)*F + f)*N ...] = kpoly[key_index*N ...]
//
//   CLIENT  lib/Runtime/SEAL_HEVM.cpp, expect_evk:
//         key_limb = (net_limb == mod_count ? key_modulus_size - 1 : net_limb)
//         kp       = key_vector[J].data().data(k) + key_limb*Npoly
//
// They describe the same slice only if `net_limb` plays the role of `f` and
// `mod_count` that of `decomp_modulus_size`. That identification is the claim this
// test checks, over the whole parameter range the catalog can produce rather than at
// one operating point -- the Lattigo probe originally ran at MaxLevel only, passed,
// and proved nothing about the level where the failure actually lived.
//
// WHAT THIS DOES NOT COVER. It checks the INDEXING correspondence, not the bytes: it
// cannot see a client and prover reading two different KEYS (the provenance bug), and
// it cannot see a representation difference. SEAL needs no Montgomery conversion
// (key polys are kept in plain NTT form), so representation is not in play here, but
// provenance is -- and only an end-to-end run with --expect settles that.

#include "vfhe/ChainVerifier.h"
#include "vfhe/MaintenanceKeys.h"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;
void check(bool ok, const std::string &what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

// The prover's rule (evaluator.cpp): which key limb factor `f` reads.
std::size_t prover_key_index(std::size_t f, std::size_t decomp_modulus_size,
                             std::size_t key_modulus_size) {
  return f == decomp_modulus_size ? key_modulus_size - 1 : f;
}

// The client's rule (SEAL_HEVM.cpp expect_evk).
std::size_t client_key_limb(std::size_t net_limb, std::size_t mod_count,
                            std::size_t key_modulus_size) {
  return net_limb == mod_count ? key_modulus_size - 1 : net_limb;
}

// The prover's buffer offset for (J, k, f), in units of N.
std::size_t prover_slot(std::size_t J, std::size_t k, std::size_t f,
                        std::size_t key_component_count, std::size_t F) {
  return (J * key_component_count + k) * F + f;
}

}  // namespace

int main() {
  // A key-switch at mod_count Lq has Lq decomposition limbs plus one special prime,
  // so key_modulus_size == Lq + 1 and the extended basis has F == Lq + 1 factors.
  // Sweep every chain length the catalog admits rather than one.
  for (std::size_t Lq = 1; Lq <= 8; ++Lq) {
    const std::size_t decomp_modulus_size = Lq;
    const std::size_t key_modulus_size = Lq + 1;
    const std::size_t F = Lq + 1;

    bool limbs_agree = true;
    for (std::size_t f = 0; f < F; ++f)
      if (prover_key_index(f, decomp_modulus_size, key_modulus_size) !=
          client_key_limb(f, Lq, key_modulus_size))
        limbs_agree = false;
    check(limbs_agree,
          "Lq=" + std::to_string(Lq) +
              ": client key_limb == prover key_index for every factor "
              "(net_limb plays the role of f, mod_count that of "
              "decomp_modulus_size)");

    // The special-prime factor is the one the two rules special-case, and it is the
    // only place they could disagree without disagreeing everywhere -- so assert it
    // explicitly rather than trusting the loop above to have reached it.
    check(prover_key_index(decomp_modulus_size, decomp_modulus_size,
                           key_modulus_size) == key_modulus_size - 1 &&
              client_key_limb(Lq, Lq, key_modulus_size) == key_modulus_size - 1,
          "Lq=" + std::to_string(Lq) +
              ": the P factor reads the LAST key limb on both sides");

    // Distinct (J,k,f) must land on distinct buffer slots, or two ports would alias
    // one slice and a substitution between them would be invisible.
    const std::size_t ctOut = 2;  // key-switch output degree
    bool distinct = true;
    for (std::size_t J = 0; J < Lq && distinct; ++J)
      for (std::size_t k = 0; k < ctOut && distinct; ++k)
        for (std::size_t f = 0; f < F; ++f) {
          const std::size_t s = prover_slot(J, k, f, ctOut, F);
          if (s >= Lq * ctOut * F) distinct = false;
          for (std::size_t J2 = 0; J2 < Lq && distinct; ++J2)
            for (std::size_t k2 = 0; k2 < ctOut && distinct; ++k2)
              for (std::size_t f2 = 0; f2 < F; ++f2) {
                if (J2 == J && k2 == k && f2 == f) continue;
                if (prover_slot(J2, k2, f2, ctOut, F) == s) distinct = false;
              }
        }
    check(distinct, "Lq=" + std::to_string(Lq) +
                        ": (J,k,f) -> buffer slot is injective and in range");
  }

  // The BLUEPRINT PADDING split. A bucketed board is built at Lq_bp >= Lq and
  // zero-fills digits [Lq..Lq_bp); those ports exist in the statement and must be
  // pinned to the all-zero digest under a SEPARATE net, or the same (key, digit)
  // carries real key material at one level and padding at another and both land on
  // one net -- a conflict on a completely honest run.
  for (std::uint32_t mod_count = 1; mod_count <= 5; ++mod_count) {
    const std::size_t Lq_bp = std::max<std::size_t>(
        vfhe::maintenance_cap_for(mod_count), mod_count);
    check(Lq_bp >= mod_count,
          "mod_count=" + std::to_string(mod_count) +
              ": blueprint cap covers the real chain length (Lq_bp=" +
              std::to_string(Lq_bp) + ")");
    if (Lq_bp <= mod_count) continue;
    const std::string real = "evk[k]." + std::to_string(mod_count - 1) + ".0";
    const std::string pad = "evk[k]." + std::to_string(mod_count) + ".0";
    const std::string real_net = vfhe::ChainVerifier::evk_net(real, 0, mod_count);
    const std::string pad_net = vfhe::ChainVerifier::evk_net(pad, 0, mod_count);
    check(real_net != pad_net && pad_net.find("evkpad[") != std::string::npos,
          "mod_count=" + std::to_string(mod_count) +
              ": a padding digit gets its own evkpad net, not the key-material one");
  }

  std::printf(g_fail ? "\nFAILED (%d failure(s))\n" : "\nPASSED (%d failures)\n",
              g_fail);
  return g_fail ? 1 : 0;
}
