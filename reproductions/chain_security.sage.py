# Lattice-estimator security of the parameter sets in the paper's security table that
# are not the bootstrap key sets (those are reproductions/lwe_security.sage.py):
# the leveled chains, the unconstrained reference chain, and the ResNet-20 projection.
#
#   LATTICE_ESTIMATOR=<clone of malb/lattice-estimator> \
#     sage -python reproductions/chain_security.sage.py [row ...]      # default: every row
#
# Each row is (N, log2(QP), secret distribution). log2(QP) is the bit size of the full
# key-switching modulus, as the table prints it; the modulus is taken as 2^round(log2(QP)).
# Error distribution: discrete Gaussian, sigma = 3.2 (the v-lattigo default). The estimate
# is the cheapest attack under the estimator's default cost model. The N = 2^16 rows take
# the longest.
import math, os, sys
sys.path.insert(0, os.environ.get("LATTICE_ESTIMATOR", "lattice-estimator"))
from estimator import *

ternary = lambda N: ND.UniformMod(3)
h192 = lambda N: ND.SparseTernary(n=N, p=96, m=96)
ROWS = [
    ("LR inference/training, Sobel, Harris, LeNet-5: 8 limbs + P", 2**14, 278.4, "ternary", ternary),
    ("2-layer NN: 6 limbs + P",                                    2**13, 215.7, "ternary", ternary),
    ("unconstrained reference: 8 x 60-bit + 61-bit P",              2**14, 540.0, "ternary", ternary),
    ("ResNet-20 projection, SiLU, 60-bit limbs",                    2**16, 1749,  "ternary", ternary),
    ("ResNet-20 projection, SiLU, 60-bit limbs",                    2**16, 1749,  "h=192",   h192),
    ("ResNet-20 projection, 33-bit limbs",                          2**16, 1756,  "ternary", ternary),
    ("ResNet-20 projection, 33-bit limbs",                          2**16, 1756,  "h=192",   h192),
]
JOBS = int(os.environ.get("JOBS", "8"))
Xe = ND.DiscreteGaussian(3.2)
for i in ([int(x) for x in sys.argv[1:]] or range(len(ROWS))):
    name, N, bits, sname, Xs = ROWS[i]
    print(f"=== [{i}] {name}: N=2^{int(math.log2(N))}, log2(QP)={bits}, {sname}", flush=True)
    P = LWE.Parameters(n=N, q=2 ** int(round(bits)), Xs=Xs(N), Xe=Xe, m=N)
    r = LWE.estimate(P, deny_list=("arora-gb", "bkw", "bdd_mitm_hybrid", "dual_mitm_hybrid"), jobs=JOBS)
    best = min((math.log2(x["rop"]), k) for k, x in r.items())
    print(f"    -> min over attacks: {best[0]:.1f} bits ({best[1]})", flush=True)
