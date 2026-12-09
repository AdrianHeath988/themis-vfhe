import hecate as hc
import json
import numpy as np
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/zkOpenFHE.py -- the STANDARD logistic regression inference
# workload of Knabenhans, Viand, Merino-Gallardo and Hithnawi (vFHE, WAHC '24) §6.1:
# polynomial degree 8192, 512 features, and a degree-eight polynomial approximation of
# the sigmoid, evaluated on SIMD-batched ciphertexts.
#
#     python3 tests/zkOpenFHE.py dacapo 30 LATTIGO CPU
#
# This is their STANDARD workload, not the simplified one, and the distinction is the
# whole point of the comparison: the standard version packs features into slots and so
# needs homomorphic rotations, which is exactly what Ring-SNARKs cannot express. Their
# own Figure 1 vs Figure 2 splits on this -- Rinocchio appears only against the
# simplified, unbatched workload; against the standard one their SNARK column is
# Groth16 via zkOpenFHE.
#
# DEPTH-5 variant. Same polynomial, evaluated baby-step/giant-step instead of Horner,
# with the addends depth-EQUALISED by explicit `* Plain(1.0)` so that every ct+ct add
# has same-depth operands. The point of this harness is to check that the scale hazard
# which forced Horner (4 incommensurate adds, answer 21x wrong) does not return.
#
# INPUT SCALE. Drawn from U(-0.2, 0.2) rather than U(-1, 1). The circuit sums 512
# products and then raises the result to the eighth power: at unit scale the dot
# product lands near +/-7.5 and z^8 near 1e7, a dynamic range that says nothing about
# the proof system and everything about evaluating a degree-8 polynomial in CKKS.
# Their setup is BGV with a 32-bit plaintext modulus, where intermediates are exact mod
# t and the range costs nothing. At this scale z stays near +/-0.3, which is where a
# sigmoid approximation is fit in the first place. It changes accuracy only -- the
# circuit shape, and hence the proof count and prove time, are identical either way.
SCALE = 0.2

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

BENCH = "zkOpenFHE5"
FUNC = "StandardLogRegInference5"

hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{FUNC}.cst",
          f"optimized/{a_compile_type}/{BENCH}.{a_compile_opt}._hecate_{FUNC}.hevm")

lib_name, hw_name = sys.argv[3], sys.argv[4]
with open(Path(__file__).resolve().parent.parent.parent /
          f"profiled_{lib_name}_{hw_name}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1

random.seed(100)
x = [random.uniform(-SCALE, SCALE) for _ in range(slots)]
w = [random.uniform(-SCALE, SCALE) for _ in range(slots)]
hevm.setInput(0, x)
hevm.setInput(1, w)

timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()

# Plaintext image of the circuit, step for step.
#
# The reduction is modelled with the SAME doubling schedule the trace runs -- offsets
# 256, 128, ... 1, i.e. `1 << (8 - i)` for i in 0..8 -- rather than assumed to be a
# complete sum. rotate(k) is a left rotation, so its plaintext image is roll(-k).
acc = np.array(x) * np.array(w)
for i in range(9):
    acc = acc + np.roll(acc, -(1 << (8 - i)))
z = acc + 0.01

# BSGS, in the SAME association the circuit uses. Expands to the identical polynomial
# c0 + c1 z + c3 z^3 + c5 z^5 + c7 z^7 + c8 z^8 that the Horner form evaluates.
u = z * z
w = u * u
A = u * (-0.00159) + 0.15012           # c3*u + c1
B = u * (-0.0000002) + 0.00004         # c7*u + c5
C = w * B
D = A * 1.0 + C
E = z * D
F = (w * 0.00000001) * w               # c8 * z^8
expected = E + F + 0.5                 # + c0

diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
