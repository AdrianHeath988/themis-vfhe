import hecate as hc
import json
import numpy as np
import os
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/Cascudo.py -- NoiseFlood(ModSwitch((x - w)^2)), the "Medium
# circuit" of Viand-Knabenhans-Hithnawi as re-costed by Cascudo, Costache, Cozzo, Fiore,
# Guimaraes and Soria-Vazquez, section 6.3.
#
#     python3 tests/Cascudo.py dacapo 30 LATTIGO CPU
#     CASCUDO_LAMBDA=64 python3 tests/Cascudo.py dacapo 30 LATTIGO CPU
#
# LAMBDA must match the trace: benchmarks/Cascudo.py takes it as argv[1] and bakes the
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

BENCH = "Cascudo"
FUNC = "Cascudo"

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

# Pin the client's own inputs and the returned result into the expectation file
# (as in tests/Atapoor.py). Without it every program input/output verifies as
# UNPINNED and the verifier returns REJECT. No-op when HECATE_EXPECT_OUT is unset.
hevm.pinInputsOutputs()

d = np.array(x) - np.array(w)
expected = d * d
for v in omega:
    expected = expected + np.array(v)
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
