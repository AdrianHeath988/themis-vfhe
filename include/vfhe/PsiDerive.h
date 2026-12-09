// derive_psi -- the negacyclic-NTT 2N-th root of unity mod q from compile-time
// params ALONE, so CRS generation (which has no trace) bakes the same twiddles into
// the CT_NTT gadget that proving does.


#ifndef VFHE_PSI_DERIVE_H
#define VFHE_PSI_DERIVE_H

#include <cstdint>
#include <vector>

namespace vfhe {

enum class PsiBackend { SEAL, LATTIGO };

inline std::uint64_t psi_mulmod(std::uint64_t a, std::uint64_t b,
                                std::uint64_t q) {
  return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) % q);
}

inline std::uint64_t psi_powmod(std::uint64_t a, std::uint64_t e,
                                std::uint64_t q) {
  std::uint64_t r = 1 % q;
  a %= q;
  while (e) {
    if (e & 1) r = psi_mulmod(r, a, q);
    a = psi_mulmod(a, a, q);
    e >>= 1;
  }
  return r;
}

inline std::vector<std::uint64_t> psi_unique_prime_factors(std::uint64_t m) {
  std::vector<std::uint64_t> f;
  if (m % 2 == 0) {
    f.push_back(2);
    while (m % 2 == 0) m /= 2;
  }
  for (std::uint64_t d = 3; d <= m / d; d += 2) {
    if (m % d == 0) {
      f.push_back(d);
      while (m % d == 0) m /= d;
    }
  }
  if (m > 1) f.push_back(m);
  return f;
}

inline std::uint64_t derive_psi_seal(std::uint64_t N, std::uint64_t q) {
  const std::uint64_t degree = 2 * N;
  if ((q - 1) % degree != 0) return 0;
  const std::uint64_t quotient = (q - 1) / degree;
  const std::uint64_t neg1 = q - 1;
  std::uint64_t w = 0;
  for (std::uint64_t a = 2; a < q; ++a) {
    const std::uint64_t cand = psi_powmod(a, quotient, q);
    if (cand != 0 && psi_powmod(cand, degree / 2, q) == neg1) {
      w = cand;
      break;
    }
  }
  if (w == 0) return 0;
  const std::uint64_t wsq = psi_mulmod(w, w, q);
  std::uint64_t cur = w, best = w;
  for (std::uint64_t i = 0; i < degree; i += 2) {
    if (cur < best) best = cur;
    cur = psi_mulmod(cur, wsq, q);
  }
  return best;
}

inline std::uint64_t derive_psi_lattigo(std::uint64_t N, std::uint64_t q) {
  const std::uint64_t degree = 2 * N;
  if ((q - 1) % degree != 0) return 0;
  const std::vector<std::uint64_t> factors = psi_unique_prime_factors(q - 1);
  std::uint64_t g = 2;
  for (;;) {
    ++g;
    bool generator = true;
    for (std::uint64_t p : factors) {
      if (psi_powmod(g, (q - 1) / p, q) == 1) {
        generator = false;
        break;
      }
    }
    if (generator) break;
    if (g >= q) return 0;
  }
  return psi_powmod(g, (q - 1) / degree, q);
}

inline std::uint64_t derive_psi(std::uint64_t N, std::uint64_t q,
                                PsiBackend backend) {
  return backend == PsiBackend::SEAL ? derive_psi_seal(N, q)
                                     : derive_psi_lattigo(N, q);
}

}

#endif
