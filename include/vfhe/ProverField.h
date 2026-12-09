#ifndef VFHE_PROVER_FIELD_H
#define VFHE_PROVER_FIELD_H

// Field/ring selector per prime slot: 28-bit limbs take the native uint128 path
// (Fp_b28 over Ring_common_pp<q_int>), wider ones -- e.g. the 60-bit bootstrap
// primes -- the big-int CPU path (Fp_b60 over Ring_common_big_pp<q_log>). The
// q_int == 0 sentinel on every B60Cbig* picks the branch, so the unused
// specialization never forms. Base carries p_int, Params carries q_int/q_log; both
// come from VFHE_FOREACH_PROVER_BOUND_SLOT (PrimeCatalogGenerated.h).
//
// A header because prover and independent verifier must resolve the SAME field for
// a slot: one picking differently would reject honest proofs.
//
// INCLUDE AFTER lwe/tests/common.hpp (defines the four templates) and the
// lattice-params header defining the B28/B60 classes.

namespace vfhe {

template <bool Big, class Base, class Params> struct prover_field_selector;

template <class Base, class Params>
struct prover_field_selector<false, Base, Params> {
  using Fp = Fp_b28_template_pp<Base>;
  using Ring = Ring_common_pp<Params::q_int>;
};

template <class Base, class Params>
struct prover_field_selector<true, Base, Params> {
  using Fp = Fp_b60_template_pp<Base>;
  using Ring = Ring_common_big_pp<Params::q_log>;
};

template <class Base, class Params>
using prover_Fp =
    typename prover_field_selector<(Params::q_int == 0), Base, Params>::Fp;

template <class Base, class Params>
using prover_Ring =
    typename prover_field_selector<(Params::q_int == 0), Base, Params>::Ring;

}

#endif
