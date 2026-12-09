import hecate as hc
import sys

# Reassociated variant of benchmarks/Cascudo.py, kept separate so the faithful
# transcription of Cascudo et al. section 6.3 stays untouched.
#
# Same function, different association. The original writes the flooding tail as a
# left-associated chain against the accumulator:
#
#     acc = d * d;  for i: acc = acc + omega[i]
#
# Every one of those adds has a rescaled left operand and a fresh right operand, so the
# pipeline inserts a level-alignment modswitch per flooding term -- 128 terms x 4 limbs =
# 512 of the 533 proofs in the measured run, 97.6% of the proof count for 18.6% of the
# gates.
#
# Here the tail is summed first, at the single level all the flooding inputs already
# share, so those adds need no alignment at all; one modswitch then brings the whole sum
# down to meet the product:
#
#     flood = omega[0] + ... + omega[L-1];  acc = d * d + flood
#
# Addition is associative, so this computes the same function. It is not a different
# security posture either: the original modswitches every flooding term individually, so
# the flooding noise is divided by the dropped prime in both versions -- the only
# difference is doing that rounding once instead of 128 times.

LAMBDA = int(sys.argv[1]) if len(sys.argv) > 1 else 128

ARITY = 2 + LAMBDA


@hc.func(",".join(["c"] * ARITY))
def CascudoSum(*ct):
    x, w = ct[0], ct[1]
    omega = ct[2:]

    flood = omega[0]
    for i in range(1, LAMBDA):
        flood = flood + omega[i]

    d = x - w
    return d * d + flood


modName = hc.save("traced", "traced")
print(modName)
