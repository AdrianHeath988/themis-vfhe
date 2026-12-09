import hecate as hc
import json
import numpy as np
import os
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/CascudoSum.py -- the reassociated variant of the Cascudo
# et al. section 6.3 circuit: the flooding tail is summed at its own level first, then
# one modswitch brings it down to meet the product. Same function as tests/Cascudo.py,
# so the expected value below is identical; only the proof shape differs.
#
#     python3 tests/CascudoSum.py dacapo 30 LATTIGO CPU
#     CASCUDO_LAMBDA=64 python3 tests/CascudoSum.py dacapo 30 LATTIGO CPU
#
# LAMBDA must match the trace: benchmarks/CascudoSum.py takes it as argv[1] and bakes the
# arity in, so a mismatch loads a circuit with the wrong number of inputs.
#
# The flooding terms are encryptions of ZERO -- that is what noise flooding is, and it is
# what makes `expected` below just the squaring. They are still 128 real ciphertext
# additions on the proof side, which is the whole point of the benchmark: the tail is
# nearly free for Cascudo et al. and is where our per-op proof cost accumulates.

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

LAMBDA = int(os.environ.get("CASCUDO_LAMBDA", "128"))
ARITY = 2 + LAMBDA

BENCH = "CascudoSum"
FUNC = "CascudoSum"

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
omega = [[0.0] * slots for _ in range(LAMBDA)]

hevm.setInput(0, x)
hevm.setInput(1, w)
for i, v in enumerate(omega):
    hevm.setInput(2 + i, v)

timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()

d = np.array(x) - np.array(w)
expected = d * d
for v in omega:
    expected = expected + np.array(v)
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
