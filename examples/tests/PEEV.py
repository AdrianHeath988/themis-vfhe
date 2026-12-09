import hecate as hc
import json
import numpy as np
import os
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/PEEV.py -- the unbatched dot product PEEV evaluates
# (sizes 8, 16, 32). K pairs of SEPARATE ciphertexts, multiplied pairwise and summed,
# with no rotations at all: PEEV's ring-SNARK cannot express a Galois automorphism, so
# the dot product has to be spent as 2K ciphertext slots instead of one packed vector.
#
#     python3 tests/PEEV.py dacapo 30 LATTIGO CPU
#     PEEV_K=8 python3 tests/PEEV.py dacapo 30 LATTIGO CPU
#
# K must match the trace: benchmarks/PEEV.py takes it as argv[1] and bakes 2K inputs
# into the signature, so a mismatch loads a circuit with the wrong arity.

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

K = int(os.environ.get("PEEV_K", "32"))

BENCH = "PEEV"
FUNC = "PEEV_Unbatched_DotProduct"

hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{FUNC}.cst",
          f"optimized/{a_compile_type}/{BENCH}.{a_compile_opt}._hecate_{FUNC}.hevm")

lib_name, hw_name = sys.argv[3], sys.argv[4]
with open(Path(__file__).resolve().parent.parent.parent /
          f"profiled_{lib_name}_{hw_name}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1

# 2K independent ciphertext inputs: X[0..K-1] then W[0..K-1], matching the order the
# benchmark splits args in.
random.seed(100)
X = [[random.uniform(-1.0, 1.0) for _ in range(slots)] for _ in range(K)]
W = [[random.uniform(-1.0, 1.0) for _ in range(slots)] for _ in range(K)]
for i, v in enumerate(X):
    hevm.setInput(i, v)
for i, v in enumerate(W):
    hevm.setInput(K + i, v)

timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()

expected = np.zeros(slots)
for i in range(K):
    expected = expected + np.array(X[i]) * np.array(W[i])
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
