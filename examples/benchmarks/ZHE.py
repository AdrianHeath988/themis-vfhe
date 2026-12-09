import hecate as hc
import sys

# The ZHE logistic-regression-training benchmark (Zhou, Li, Wang, Yang, Zhang, Hong,
# Wei, Chen, IEEE S&P 2025, section 7.1.1 scenario 3, "LRA"):
#CKKS at N = 16384 and L = 6, the modulus chain being two 55-bit primes and
# six 50-bit primes; 15 features and 512 samples, chosen so that every feature of every
# sample fits in a single ciphertext -- 512 rows of 16 padded columns is 8192 slots,
# exactly N/2, and that exactness is what makes the sample-axis reduction below cyclic.
# What they report for it: 176.56ms of HE evaluation, a 4.98s prover and a 3.25s verifier
# (27x and 17x overhead, their cheapest of either), a 186.26MB proof, and a preprocessing
# phase of 63.75s at 1Gbps that degrades only to 64.55s at 50Mbps and 65.94s at 30ms
# latency, since it is constant-round with sublinear communication.
#
# Pass a sample count to change the batch; 512 is the paper's row and requires log N = 14.
#
#     python3 ZHE.py 256

COLS = 16
SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 512
SLOTS = SAMPLES * COLS

A1 = 1.20096 / 8.0
A3 = -0.81562 / 512.0
A0 = 0.5

GAMMA = 0.01
ETA = 0.25

# DEPTH FOLDING (see reproduction.md, "Level budget"). Written literally, this circuit
# is 8 multiplications deep and needs levelUpperBound = 9 -- 10 limbs -- so at the
# paper's 8-limb chain dacapo inserts a bootstrap, and ZHE's own LRA is leveled. Two
# plaintext constants are folded into multiplies the circuit already performs, which
# costs nothing and removes two levels from the critical path:
#
#   1. The cube root of A3 rides the MASK multiply. With u = A3^(1/3) * ip,
#      A3*ip^3 + A1*ip + A0 == u*(u^2 + A1/A3^(1/3)) + A0, so the separate `sq * A3`
#      multiply disappears. A3 < 0, so the real cube root is negative and A1/A3^(1/3)
#      is a plain negative scalar; the identity is exact (checked to 3e-16).
#   2. (1 - ETA) is distributed over w_next = v + GAMMA*g. The gradient branch then
#      carries a single mulcp by (1-ETA)*GAMMA instead of GAMMA followed by (1-ETA),
#      and the two shallow terms (1-ETA)*v and ETA*w are summed at depth 1.
#
# The value computed is unchanged -- tests/ZHE.py still checks it against the same
# independent numpy reference.
CBRT_A3 = -abs(A3) ** (1.0 / 3.0)     # real cube root of A3 (A3 < 0)
C1 = A1 / CBRT_A3                     # the linear coefficient in the folded basis

MASK = [CBRT_A3 if (s % COLS) == COLS - 1 else 0.0 for s in range(SLOTS)]


def right(ct, k):
    return ct.rotate(SLOTS - k)


@hc.func("c,c,c")
def ZHE(z, v, w):
    ip = z * v
    k = 1
    while k < COLS:
        ip = ip + right(ip, k)
        k *= 2

    # MASK carries A3^(1/3), so u = A3^(1/3) * ip from here on.
    u = ip * hc.Plain(MASK)
    k = 1
    while k < COLS:
        u = u + u.rotate(k)
        k *= 2

    sq = u * u
    s = (sq + hc.Plain([C1])) * u + hc.Plain([A0])

    g = s * z
    k = COLS
    while k < SLOTS:
        g = g + g.rotate(k)
        k *= 2

    # (1-ETA)*(v + GAMMA*g) + ETA*w, with (1-ETA) distributed so the deep gradient
    # branch pays one plaintext multiply rather than two.
    shallow = v * hc.Plain([1.0 - ETA]) + w * hc.Plain([ETA])
    return shallow + g * hc.Plain([(1.0 - ETA) * GAMMA])


modName = hc.save("traced", "traced")
print(modName)
