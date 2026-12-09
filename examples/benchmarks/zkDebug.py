import hecate as hc
import os

# Bisection harness for the zkOpenFHE scale bug.
#
# The full circuit returns a result that is a CONSTANT 21.4414x the plaintext model --
# constant across every slot, so it is a scale/encoding fault, not noise and not a
# mis-modelled rotation schedule. This file rebuilds the same circuit but returns an
# INTERMEDIATE, selected by ZKDBG_STAGE, so the first stage whose ratio departs from 1.0
# is the operation that introduces it.
#
#   dot   the 512-slot rotate-and-add reduction alone
#   z     + the plaintext bias        (first ct+plain)
#   z2    + one ct*ct multiply        (first relin/rescale)
#   z4    + a second multiply level
#   t1    z * c1                      (first ct*plain multiply)
#   poly  the full degree-8 sum       (what the benchmark returns)
STAGE = os.environ.get("ZKDBG_STAGE", "poly")


def sum_512_elements(data):
    for i in range(9):
        data = data + data.rotate(1 << (8 - i))
    return data


@hc.func("c,c")
def ZKDebug(x_data, weights):
    wx = x_data * weights
    dot = sum_512_elements(wx)
    if STAGE == "dot":
        return dot

    z = dot + hc.Plain([0.01])
    if STAGE == "z":
        return z

    z2 = z * z
    if STAGE == "z2":
        return z2

    z3 = z2 * z
    z4 = z2 * z2
    if STAGE == "z4":
        return z4

    t1 = z * hc.Plain([0.15012])
    if STAGE == "t1":
        return t1

    z5 = z4 * z
    z7 = z4 * z3
    z8 = z4 * z4

    # MINIMAL cross-level adds: two terms produced at different multiplicative
    # depths. t1 is z*plain (depth 2); t3 is z3*plain (depth 4). Each verifies alone.
    t3 = z3 * hc.Plain([-0.00159])
    if STAGE == "t3":
        return t3
    if STAGE == "add2":          # depth 2 + depth 4
        return t1 + t3
    if STAGE == "add2rev":       # same, operands swapped
        return t3 + t1
    if STAGE == "addsame":       # CONTROL: two terms at the SAME depth
        return t3 + z3 * hc.Plain([0.00002])

    # sum of the ciphertext terms only -- no plaintext constant anywhere
    ct_sum = (t1
              + z3 * hc.Plain([-0.00159])
              + z5 * hc.Plain([0.00004])
              + z7 * hc.Plain([-0.0000002])
              + z8 * hc.Plain([0.00000001]))
    if STAGE == "sumct":
        return ct_sum
    # same value, but the constant added LAST (ciphertext on the left)
    if STAGE == "polyrev":
        return ct_sum + hc.Plain([0.5])
    return (hc.Plain([0.5])
            + t1
            + z3 * hc.Plain([-0.00159])
            + z5 * hc.Plain([0.00004])
            + z7 * hc.Plain([-0.0000002])
            + z8 * hc.Plain([0.00000001]))


if __name__ == "__main__":
    print("stage:", STAGE, "->", hc.save("traced", "traced"))
