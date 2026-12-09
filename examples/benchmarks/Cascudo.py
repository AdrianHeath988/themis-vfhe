import hecate as hc
import sys

# The circuit Cascudo, Costache, Cozzo, Fiore, Guimaraes and Soria-Vazquez cost out in
# "Verifiable Computation for Approximate Homomorphic Encryption Schemes", section 6.3:
# the "Medium circuit" of Viand-Knabenhans-Hithnawi, NoiseFlood(ModSwitch((x - w)^2)) for
# a client input x and a private server input w -- one ciphertext-ciphertext squaring,
# then a mod-switch, then a noise flooding realized as a linear combination of O(lambda)
# ciphertexts with binary coefficients. Flooding is what makes
# the circuit interesting to them rather than incidental: their scheme proves ciphertext
# arithmetic natively over R_q and only the non-algebraic maintenance work needs range
# checks, so a long tail of ciphertext additions is nearly free on the proof side while
# the single multiply and its mod-switch carry the cost.
#
# Their parameters: proof-friendly full-RNS CKKS at N = 2^13 and L = 3 with 49-bit primes
# (q_0 is the product of L+1 of them), extension degree d = 4, giving (W, D, L, N, c) =
# (1, 1, 3, 8192, 5) for the multiply-and-modswitch part with a 20-bit lookup table, and
# lambda = 128 flooding terms added to the maximum size of the arithmetic-circuit PIOP.
# At that size the range-check PIOP dominates completely -- maximum size 286720 against
# 139 for the arithmetic one. Their machine is an AWS m7i.metal-48xl (Intel Xeon Platinum
# 8488C at 3.2GHz, 768GB) using up to 48 threads.
#
# What they report for it, as an estimate assembled from measured building blocks rather
# than an end-to-end run: each sum-check takes 4s and each R_q0 commitment 1.9s under
# their optimized Reed-Solomon encoding (4.9 minutes under stock Brakedown), so a loose
# upper bound puts the whole proof at 13.3s of commitments plus 12s of sum-checks.
# Verifier time they explicitly leave as future work, since it would need a Brakedown
# implementation optimized for their fields.
#
# The same circuit is the Medium column of Viand-Knabenhans-Hithnawi's own table, which
# is the comparison anchor: over BGV in SEAL at N = 8192 and log2 q = 137 = 45 + 46 + 46,
# on an AWS c5d.4xlarge (16 vCPU, 32GB), Rinocchio proves it in 443.000s and verifies in
# 0.181s after a 56.90s setup (three protocol instances, for soundness amplification),
# Aurora proves it in 5028.085s and verifies in 106.345s with no setup, Groth16 takes
# 633.741s / 0.002s after a 642.470s setup, Bulletproofs 8697.741s / 575.792s, and the
# unverified FHE baseline is 0.014s.
#
# The mod-switch is not written here: our pipeline inserts the rescale itself after the
# multiply. The flooding terms are separate ciphertext inputs, one per binary coefficient,
# which is the all-ones instance of their linear combination; the proof cost is per
# addition regardless of which encryption of zero each one is.
#
# Note on lambda: Viand-Knabenhans-Hithnawi never state how many encryptions of zero
# their flooding adds -- only that it "adds randomly-selected encryptions of zero". The
# 128 is Cascudo et al.'s assumption when re-costing the circuit, made "for completeness"
# and near-free in their scheme, so the measured Rinocchio and Aurora numbers may be for a
# different flooding width. It is the only published figure for this circuit, which is why
# it is the default here, but the tail is where our pipeline pays most, so treat the
# comparison as sensitive to it.
#
#     python3 Cascudo.py 64

LAMBDA = int(sys.argv[1]) if len(sys.argv) > 1 else 128

ARITY = 2 + LAMBDA


@hc.func(",".join(["c"] * ARITY))
def Cascudo(*ct):
    x, w = ct[0], ct[1]
    omega = ct[2:]

    d = x - w
    acc = d * d
    for i in range(LAMBDA):
        acc = acc + omega[i]
    return acc


modName = hc.save("traced", "traced")
print(modName)
