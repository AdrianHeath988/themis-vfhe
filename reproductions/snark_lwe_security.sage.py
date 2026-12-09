# Lattice-estimator security of the linear-only vector encryption inside the ISW21 SNARK,
# as instantiated in external/lattice-zksnark/lwe/tests/circ_lattice_params.hpp.
# Secret and error: discrete Gaussian with width s=18, i.e. sigma = s/sqrt(2*pi) (prg.hpp).
# The CRS exposes far more than n samples, so m is left unbounded.
#
#   LATTICE_ESTIMATOR=<clone of malb/lattice-estimator> sage -python reproductions/snark_lwe_security.sage.py
#
# The security table uses the first and third parameter set; the second is ISW21's published
# modulus, for reference.
import math, os, sys
sys.path.insert(0, os.environ.get("LATTICE_ESTIMATOR", "lattice-estimator"))
from estimator import *
sig = 18.0/math.sqrt(2*math.pi)
sets = {
 "B28C15_* (30-31-bit fields, all leveled workloads)": (4580, 122),
 "B28C15 as published by ISW21 (q_log 118)":            (4580, 118),
 "B60Cbig (60-bit fields, bootstrap)":                   (8192, 150),
}
for name,(n,ql) in sets.items():
    print(f"=== {name}: n={n} q=2^{ql} sigma={sig:.2f}", flush=True)
    P = LWE.Parameters(n=n, q=2**ql, Xs=ND.DiscreteGaussian(sig), Xe=ND.DiscreteGaussian(sig))
    r = LWE.estimate(P, deny_list=("arora-gb","bkw"), jobs=4)
    for k,v in r.items(): print(f"    {k}: 2^{math.log2(v['rop']):.1f}")
    print(f"    -> min over attacks: {min(math.log2(x['rop']) for x in r.values()):.1f} bits", flush=True)
