#!/usr/bin/env python3
"""Find catalog-bindable bootstrap STAGE primes (Phase A of plan.md).

The Lattigo bootstrap auto-generates ~60-bit stage primes for
CoeffsToSlots / EvalMod / SlotsToCoeffs / P with LOW 2-adicity (16-21), so
the lattice-zkSNARK QAP FFT domain (2^19 at N=2^15) cannot be built in their
fields. This finds replacement primes of the SAME bit-sizes (so bootstrap
numerics are preserved) that additionally satisfy:

  * p prime, 2^(bw-1) < p < 2^bw          (exact bit-size)
  * p == 1 mod 2^TWO_ADIC                  (2-adicity >= TWO_ADIC for the SNARK)
  * p == 1 mod NthRoot (=2^16)            (Lattigo bootstrap NTT-friendly; implied)
  * distinct from the residual chain + each other

For each it also emits the prover-field data (Phase A3): 2-adicity s, smallest
multiplicative generator g, root_of_unity = g^((p-1)/2^s) mod p, and the big-int
SNARK ring q_log = bw + 90 (keeps b_int ~= 2^89 = q/(2p) constant, as in the
existing B*C15 / B60Cbig classes).
"""
import sympy

# 2-adicity must cover the LARGEST SNARK QAP FFT domain any bootstrap op needs in
# this prime's field. The bit-decomposition gadget (RnsDigitBinding, used by
# modup/rescale/relin) emits ~kN*bits(q) ~ 2^15*60 ~ 2^21 constraints => domain
# 2^21; deeper key-switch R1CS go higher. 26 covers domains up to 2^26 (67M
# constraints), well above any single op at N=2^15. (q0 itself uses 40.)
TWO_ADIC = 26
B_INT = 590679829335140766631067648  # ~2^89, shared message bound (q/(2p))

# (logqi, count) the default Lattigo bootstrap REQUESTS, from the exact
# primesBitLenNew dump (HECATE_DUMP_BTPSCHED=1) at LOGN=15, qCount=6, Q0BITS=60,
# PCOUNT=2. NOTE: keyed by Lattigo's requested logqi (the bit-SIZE arg), which
# is what StagePrimePool is keyed on — the actual prime bit-length may be logqi
# or logqi+1. Stage Q = {39:3, 60:8, 56:4}; stage P = {61:4}.
Q_NEED = [(39, 3), (56, 4), (60, 8)]   # all fresh high-2-adicity (>=26) stage primes
P_NEED = [(61, 4)]

# Residual chain (excluded) + existing 60-bit catalog primes (reusable for 60-bit).
RESIDUAL = [576475045954584577, 167772161, 469762049, 1107296257,
            1711276033, 1811939329, 2113929217]
EXISTING_60 = [1152921504577486849, 1152921504556515329, 1152921504555466753,
               1152921504542883841, 1152921504508280833, 1152921504495697921,
               1152921504373014529, 1152921504364625921, 1152921504282836993,
               1152921504256622593, 1152921504245088257, 1152921504241942529,
               1152921504207339521]


def two_adicity(p):
    return ((p - 1) & -(p - 1)).bit_length() - 1


def find_primes(bw, count, used):
    """Largest primes < 2^bw with 2-adicity >= TWO_ADIC, descending."""
    step = 1 << TWO_ADIC
    hi = 1 << bw
    lo = 1 << (bw - 1)
    # largest k with k*2^TWO_ADIC + 1 < 2^bw
    k = (hi - 1 - 1) // step
    out = []
    while len(out) < count and k > 0:
        p = k * step + 1
        if p > lo and sympy.isprime(p) and p not in used:
            out.append(p)
            used.add(p)
        k -= 1
    if len(out) < count:
        raise RuntimeError(f"only found {len(out)}/{count} for {bw}-bit")
    return out


def prover_data(p):
    s = two_adicity(p)
    g = sympy.primitive_root(p)  # smallest primitive root
    root = pow(g, (p - 1) >> s, p)
    q_log = p.bit_length() + 90
    assert B_INT <= (1 << q_log) // (2 * p), f"b_int too big for p={p}, q_log={q_log}"
    return s, g, root, q_log


def main():
    used = set(RESIDUAL) | set(EXISTING_60)
    print(f"# TWO_ADIC>={TWO_ADIC}, b_int={B_INT}, q_log=bw+90\n")
    for role, need in (("Q", Q_NEED), ("P", P_NEED)):
        for logqi, count in need:
            primes = find_primes(logqi, count, used)
            print(f"## {role} logqi={logqi} x{count}")
            for p in primes:
                s, g, root, q_log = prover_data(p)
                print(f"  {p}  bw={p.bit_length()} 2adic={s} gen={g} q_log={q_log}")
                print(f"      root_of_unity={root}")
            print()


if __name__ == "__main__":
    main()
