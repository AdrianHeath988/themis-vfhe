import hecate as hc
import json
import numpy as np
import os
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/Atapoor.py -- the Eq. (2) two-layer approximate neural
# network from Atapoor, Baghery, Pereira, Spiessens, "Verifiable FHE via Lattice-based
# SNARKs". The weights are regenerated from the same seed and in the same order as the
# benchmark, so `expected` below is the plaintext image of the traced circuit.
#
#     python3 tests/Atapoor.py dacapo 30 LATTIGO CPU
#     ATAPOOR_K0=15 python3 tests/Atapoor.py dacapo 30 LATTIGO CPU

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

K0 = int(os.environ.get("ATAPOOR_K0", "5"))
K1 = 3
K2 = 1

_rng = random.Random(0xC051C)
A0 = [[_rng.uniform(-1.0, 1.0) for j in range(K1)] for i in range(K0)]
B0 = [_rng.uniform(-1.0, 1.0) for j in range(K1)]
A1 = [[_rng.uniform(-1.0, 1.0) for j in range(K2)] for i in range(K1)]
B1 = [_rng.uniform(-1.0, 1.0) for j in range(K2)]

# The traced function is VFHENeuralNet, so the artifacts carry that stem while the
# compiled program is named after the benchmark file.
BENCH = "Atapoor"
FUNC = "VFHENeuralNet"

hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{FUNC}.cst",
          f"optimized/{a_compile_type}/{BENCH}.{a_compile_opt}._hecate_{FUNC}.hevm")

lib_name, hw_name = sys.argv[3], sys.argv[4]
with open(Path(__file__).resolve().parent.parent.parent /
          f"profiled_{lib_name}_{hw_name}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1

random.seed(100)
inputs = [[random.uniform(-1.0, 1.0) for _ in range(slots)] for _ in range(K0)]
for i, v in enumerate(inputs):
    hevm.setInput(i, v)


def layer(vals, A, B, width):
    """Plaintext image of one Eq. (2) layer: affine map, then square."""
    out = []
    for j in range(width):
        acc = vals[0] * A[0][j]
        for i in range(1, len(vals)):
            acc = acc + vals[i] * A[i][j]
        acc = acc + B[j]
        out.append(acc * acc)
    return out


timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()

# Pin the program's own boundary onto the setup records. clientSetup wrote the
# setup half (evk digests, plaintext constants) at load(); this is the other half,
# and it can only run HERE -- an input is whatever the client chose to send and an
# output is not known until the server has answered. Without it the verifier
# reports every input and result as UNPINNED and returns REJECT, because the chain
# is then self-consistent about values nobody checked against the client's own.
# No-op when HECATE_EXPECT_OUT is unset.
hevm.pinInputsOutputs()

h1 = layer([np.array(v) for v in inputs], A0, B0, K1)
expected = layer(h1, A1, B1, K2)[0]
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
