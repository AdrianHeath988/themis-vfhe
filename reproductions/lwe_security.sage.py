# Lattice-estimator security of the bootstrap key sets (N=2^13).
# Moduli are the exact catalog primes of the run. Needs HECATE and LATTICE_ESTIMATOR set.
# Distributions are v-lattigo defaults: rlwe.DefaultXs = Ternary{P:2/3}, DefaultXe = DG(3.2);
# bootstrapping Xs = Ternary{H:192}; EphemeralSecretWeight = 32.
import json, math, os, sys
sys.path.insert(0, os.environ.get("LATTICE_ESTIMATOR", "lattice-estimator"))
from estimator import *

cat = json.load(open(os.path.join(os.environ["HECATE"], "include/vfhe/prime_catalog.json")))
v = {s["id"]: int(s["value"]) for s in cat["slots"]}
prod = lambda ids: math.prod(v[i] for i in ids)
resQ = ["Q0_60", "Q14_28", "Q15_28", "Q16_28"]
btpQ = resQ + ["Q36_39", "Q37_39"] + [f"Q{i}_60" for i in range(1, 9)] + ["Q39_56", "Q40_56", "Q41_56"]
N = 2**13
Xe = ND.DiscreteGaussian(3.2)
sets = {
  "A program (residual)": (prod(resQ + ["P1_61", "Q17_28"]), ND.UniformMod(3)),
  "B bootstrapping keys": (prod(btpQ + ["P1_61", "P2_61", "P3_61", "P4_61"]), ND.SparseTernary(n=N, p=96, m=96)),
  "C encapsulation (h=32)": (prod(["Q0_60", "P1_61"]), ND.SparseTernary(n=N, p=16, m=16)),
}
mode = sys.argv[1] if len(sys.argv) > 1 else "rough"
for name, (q, Xs) in sets.items():
    print(f"=== {name}: N=2^13 log2(q)={math.log2(q):.2f}", flush=True)
    P = LWE.Parameters(n=N, q=q, Xs=Xs, Xe=Xe, m=N)
    if mode == "rough":
        r = LWE.estimate.rough(P)
    else:
        r = LWE.estimate(P, deny_list=("arora-gb", "bkw"), jobs=16)
    best = min(math.log2(x["rop"]) for x in r.values())
    print(f"    -> min over attacks: {best:.1f} bits", flush=True)
