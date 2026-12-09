import hecate as hc
import random
import sys

# The benchmark circuit from Atapoor, Baghery, Pereira, Spiessens,
# "Verifiable FHE via Lattice-based SNARKs" (IACR CiC 1(1)), Section 5, Eq. (2):
#
#   c_{l+1,j} = ( sum_{i=1}^{k_l} a_{l,ij} * c_{l,i} + b_{l,j} )^2 ,  j = 1..k_{l+1}
#
# evaluated for l = 0 and l = 1 -- an approximate feedforward neural network with a
# square activation, so each layer is a depth-one circuit: a plaintext-ciphertext
# matrix-vector product plus bias, then one ciphertext-ciphertext multiplication
# (tensor + relin + modswitch).
#
# Their config: BGV, N = 2^12, 128-bit security, Q = Q^(1) = q0*q1*q2 (three 30-bit
# primes) dropping to Q^(0) = q0*q1 after the modswitch -- a 3-limb chain at mult
# depth 2, which they verify with 6 proofs across 2 layers x 3 prime fields.
#
# Widths k_1 = 3 and k_2 = 1 are fixed by the paper; k_0 is the input width they
# sweep in Table 2 over {5, 15, 25, 35, 50, 75, 100}. k_0 = 5 is the first row;
# pass another value on the command line to walk the sweep:
#
#     python3 VFHENeuralNet.py 100

K0 = int(sys.argv[1]) if len(sys.argv) > 1 else 5
K1 = 3
K2 = 1

# Fixed seed so the same k_0 always compiles the same circuit. The paper does not
# publish weights -- only the widths matter for the proof cost.
_rng = random.Random(0xC051C)
A0 = [[_rng.uniform(-1.0, 1.0) for j in range(K1)] for i in range(K0)]
B0 = [_rng.uniform(-1.0, 1.0) for j in range(K1)]
A1 = [[_rng.uniform(-1.0, 1.0) for j in range(K2)] for i in range(K1)]
B1 = [_rng.uniform(-1.0, 1.0) for j in range(K2)]


def layer(inputs, A, B, width):
    """One Eq. (2) layer: affine map over ciphertexts, then square."""
    outputs = []
    for j in range(width):
        acc = inputs[0] * hc.Plain([A[0][j]])           # mulcp
        for i in range(1, len(inputs)):
            acc = acc + inputs[i] * hc.Plain([A[i][j]])  # mulcp + add
        acc = acc + hc.Plain([B[j]])                     # addcp (bias)
        outputs.append(acc * acc)                        # mul/relin, ends the layer
    return outputs


@hc.func(",".join(["c"] * K0))
def VFHENeuralNet(*c0):
    c1 = layer(list(c0), A0, B0, K1)   # l = 0:  k_0 -> k_1 = 3
    c2 = layer(c1, A1, B1, K2)         # l = 1:  k_1 -> k_2 = 1
    return c2[0] if len(c2) == 1 else c2


modName = hc.save("traced", "traced")
print(modName)
