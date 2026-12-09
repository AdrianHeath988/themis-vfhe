import hecate as hc
import json
import numpy as np
import os
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/PEEV_Improved.py -- the SIMD-batched form of the same dot
# product. One packed ciphertext per operand, a single ct-ct multiply, then a
# log2(K) rotate-and-add reduction, then a plaintext bias. This is the version PEEV
# cannot express: its ring-SNARK has no Galois support, so it must fall back to the
# 2K-ciphertext form in tests/PEEV.py.
#
#     python3 tests/PEEV_Improved.py dacapo 30 LATTIGO CPU
#     PEEV_K=1024 python3 tests/PEEV_Improved.py dacapo 30 LATTIGO CPU
#
# K must match the trace (benchmarks/PEEV_Improved.py argv[1]): it fixes the number of
# rotations, hence the circuit shape. At K = slots the reduction is complete and every
# output slot holds the full dot product.

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

K = int(os.environ.get("PEEV_K", "8192"))

# Same seed and draw order as the benchmark, so the bias matches the traced constant.
_rng = random.Random(0x9EE7)
B = _rng.uniform(-1.0, 1.0)

BENCH = "PEEV_Improved"
FUNC = "THEMIS_SIMD_DotProduct"

hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{FUNC}.cst",
          f"optimized/{a_compile_type}/{BENCH}.{a_compile_opt}._hecate_{FUNC}.hevm")

lib_name, hw_name = sys.argv[3], sys.argv[4]
with open(Path(__file__).resolve().parent.parent.parent /
          f"profiled_{lib_name}_{hw_name}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1

random.seed(100)
x = [random.uniform(-1.0, 1.0) for _ in range(slots)]
w = [random.uniform(-1.0, 1.0) for _ in range(slots)]
hevm.setInput(0, x)
hevm.setInput(1, w)

timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()

# Plaintext image of the rotate-and-add tree: the same doubling schedule the circuit
# runs, so a partial reduction (K < slots) is modelled exactly rather than assumed to
# be a full sum.
acc = np.array(x) * np.array(w)
j = 1
while j < K:
    acc = acc + np.roll(acc, -j)
    j *= 2
expected = acc + B
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
