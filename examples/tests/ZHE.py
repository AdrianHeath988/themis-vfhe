import hecate as hc
import json
import numpy as np
import os
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/ZHE.py -- one Nesterov iteration of the encrypted logistic
# regression training of ZHE section 7.1.1 scenario 3. The packing is exact, so the
# sample count must satisfy samples * 16 == slots: 512 for the paper's N = 16384, 256 on
# an N = 8192 context. Trace the benchmark at the same count.
#
#     python3 tests/ZHE.py dacapo 30 LATTIGO CPU
#     ZHE_SAMPLES=256 python3 tests/ZHE.py dacapo 30 LATTIGO CPU

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

COLS = 16
FEATURES = 15
SAMPLES = int(os.environ.get("ZHE_SAMPLES", "512"))

A1 = 1.20096 / 8.0
A3 = -0.81562 / 512.0
A0 = 0.5

GAMMA = 0.01
ETA = 0.25

BENCH = "ZHE"
FUNC = "ZHE"

hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{FUNC}.cst",
          f"optimized/{a_compile_type}/{BENCH}.{a_compile_opt}._hecate_{FUNC}.hevm")

lib_name, hw_name = sys.argv[3], sys.argv[4]
with open(Path(__file__).resolve().parent.parent.parent /
          f"profiled_{lib_name}_{hw_name}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1

if SAMPLES * COLS != slots:
    raise SystemExit(
        f"ZHE: the packing is exact -- {SAMPLES} samples x {COLS} columns is "
        f"{SAMPLES * COLS} slots but this context has {slots}. Use ZHE_SAMPLES="
        f"{slots // COLS} and trace benchmarks/ZHE.py with the same count.")

_rng = random.Random(0x21E)
labels = [_rng.choice((-1.0, 1.0)) for _ in range(SAMPLES)]
design = [[_rng.uniform(-1.0, 1.0) for _ in range(FEATURES)] for _ in range(SAMPLES)]
beta = [_rng.uniform(-0.1, 0.1) for _ in range(FEATURES)]
w_old = [_rng.uniform(-0.1, 0.1) for _ in range(FEATURES)]

# z_ij = y_i * x_ij in row-major order, the trailing column being the pad that brings the
# row up to a power of two.
z = np.zeros((SAMPLES, COLS))
for i in range(SAMPLES):
    for j in range(FEATURES):
        z[i][j] = labels[i] * design[i][j]

# The weight vectors live replicated down every row, which is the layout the gradient
# comes back in.
v_vec = np.zeros(COLS)
w_vec = np.zeros(COLS)
v_vec[:FEATURES] = beta
w_vec[:FEATURES] = w_old

hevm.setInput(0, list(z.reshape(-1)))
hevm.setInput(1, list(np.tile(v_vec, SAMPLES)))
hevm.setInput(2, list(np.tile(w_vec, SAMPLES)))

timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()
# Pin the client's own inputs and the returned outputs into the expectation
# manifest (see Atapoor.py). Without it `verify` reports them UNPINNED and
# rejects. No-op when HECATE_EXPECT_OUT is unset.
hevm.pinInputsOutputs()

ip = z @ v_vec
sig = A0 + A1 * ip + A3 * ip ** 3
grad = z.T @ sig
w_next = v_vec + GAMMA * grad
expected = np.tile((1.0 - ETA) * w_next + ETA * w_vec, SAMPLES)

diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
