import hecate as hc
import os

# =====================================================================
# Sigmoid polynomial approximation -- the MAINTENANCE-LADDER microbenchmark.
#
# WHY THIS EXISTS. The level-aware maintenance blueprint (Section 5.3.1)
# partitions the levels at which key switches occur into K buckets. Its DP
# runs over the compiled program's LEVEL HISTOGRAM, so a circuit only
# exercises it if relinearizations land at several DIFFERENT levels. Real
# workloads we can afford do not: Cascudo is depth 1 with one mulcc (a
# single-point histogram, nothing to bucket), and the circuits that do have
# depth -- LeNetSq, ZHE -- are dominated by rotation keys and cost terabytes.
#
# Horner evaluation of a polynomial is exactly the shape wanted: each step is
# a ciphertext-ciphertext multiply one level deeper than the last, so degree d
# gives relins at ~d/2 consecutive levels. And it has NO ROTATIONS, which is
# what keeps the keyset small -- key COUNT tracks distinct rotation offsets,
# not depth (measured: SobelFilter, 9 offsets -> 2.67 TB; a rotation-free
# circuit of the same depth -> ~343 GB).
#
# This replaces ToyRegionOnly (`a+a; a+1; a+a; a+a; a*a` x5), which measures
# the same thing but computes nothing nameable. Polynomial activation
# evaluation is the expensive core of every HE neural network, and DEGREE=8 is
# the activation from the vFHE paper's own standard workload.
#
# EVERY ADDITION IS CIPHERTEXT + PLAINTEXT. Horner is used rather than
# baby-step/giant-step precisely because BSGS sums terms produced at different
# multiplicative depths, and a ct+ct add whose operands have different rescale
# histories is incommensurate -- the verifier rejects it. Measured on the BSGS
# form of this same polynomial: 2 incommensurate adds.
#
#   DEGREE=8 (default) depth 5, 5 relin levels -> needs 7+ limbs, so N=2^14/8
#   DEGREE=5           depth 4, 3 relin levels -> fits N=2^13/6
#
# The 2^13 variant costs two ladder rungs. At N=2^13 the security ceiling is
# 218 bits and the chain is 6 Q + 1 P = 215.7 bits, i.e. 6 limbs, which
# supports depth 4. A genuine sigmoid is ODD about 0.5, so the even
# coefficients fit to zero and depth 4 admits only c0 + c1 z + c3 z^3 + c5 z^5.
#
# Coefficients are least-squares fits of the logistic sigmoid over [-8, 8],
# the range HE logistic regression uses. Max |error|: 0.032 at degree 8,
# 0.061 at degree 5.
# =====================================================================

DEGREE = int(os.environ.get("SIGMOID_DEGREE", "8"))


@hc.func("c")
def SigmoidPoly(z):
    u = z * z                                        # mulcc -> level 1

    if DEGREE == 8:
        # c0 + c1 z + c3 z^3 + c5 z^5 + c7 z^7   (c8 fits to 0: sigmoid is odd)
        acc = u * hc.Plain([-0.0000011962478070])    # mulcp  c7
        acc = acc + hc.Plain([0.00016590804393])     # addcp  c5
        acc = acc * u + hc.Plain([-0.008194077318])  # mulcc -> level 3 , c3
        acc = acc * u + hc.Plain([0.2168917246])     # mulcc -> level 4 , c1
        p   = acc * z + hc.Plain([0.5])              # mulcc -> level 5 , c0
    else:
        # c0 + c1 z + c3 z^3 + c5 z^5
        acc = u * hc.Plain([0.00004222206126])       # mulcp  c5
        acc = acc + hc.Plain([-0.004595579959])      # addcp  c3
        acc = acc * u + hc.Plain([0.1912998522])     # mulcc -> level 3 , c1
        p   = acc * z + hc.Plain([0.5])              # mulcc -> level 4 , c0

    return p


modName = hc.save("traced", "traced")
print(modName)
