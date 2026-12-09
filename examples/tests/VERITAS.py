import hecate as hc
import json
import numpy as np
import random
import sys
import time
from pathlib import Path

# Run harness for benchmarks/VERITAS.py -- the LoLa MNIST pipeline of VERITAS section
# 6.3.4. The image, the 5x5x5 convolution kernels and the 10x180 output layer are drawn
# from a fixed seed (the paper's pre-trained model is not published, and only the shapes
# drive the cost), packed in the same order the benchmark's inputs assume, so `expected`
# below is the plaintext image of the traced circuit.
#
#     python3 tests/VERITAS.py dacapo 30 LATTIGO CPU

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

IMG = 28
KERNEL = 5
STRIDE = 4
MAPS = 5
CLASSES = 10

CONV = (IMG - KERNEL) // STRIDE + 1
WIN = CONV * CONV
TAPS = KERNEL * KERNEL
FEAT = MAPS * WIN

BENCH = "VERITAS"
FUNC = "VERITAS"

hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{FUNC}.cst",
          f"optimized/{a_compile_type}/{BENCH}.{a_compile_opt}._hecate_{FUNC}.hevm")

lib_name, hw_name = sys.argv[3], sys.argv[4]
with open(Path(__file__).resolve().parent.parent.parent /
          f"profiled_{lib_name}_{hw_name}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1

_rng = random.Random(0x101A)
image = [[_rng.uniform(-1.0, 1.0) for _ in range(IMG)] for _ in range(IMG)]
wconv = [[_rng.uniform(-1.0, 1.0) for k in range(TAPS)] for m in range(MAPS)]
wfc = [[_rng.uniform(-1.0, 1.0) for i in range(FEAT)] for j in range(CLASSES)]

def wrap(v):
    """Repeat the first CLASSES-1 features past FEAT so the FC diagonal rotations,
    which are cyclic mod FEAT, read the wrapped feature instead of an empty slot."""
    for s in range(CLASSES - 1):
        v[FEAT + s] = v[s]
    return v


# One ciphertext per kernel tap: tap k = (r, c) holds pixel (STRIDE*i + r, STRIDE*j + c)
# of window (i, j), replicated across the 5 map blocks of WIN slots each.
for k in range(TAPS):
    r, c = divmod(k, KERNEL)
    v = [0.0] * slots
    for m in range(MAPS):
        for w in range(WIN):
            i, j = divmod(w, CONV)
            v[m * WIN + w] = image[STRIDE * i + r][STRIDE * j + c]
    hevm.setInput(k, wrap(v))

# The conv weight for tap k, laid out so block m carries kernel map m's coefficient.
for k in range(TAPS):
    v = [0.0] * slots
    for m in range(MAPS):
        for w in range(WIN):
            v[m * WIN + w] = wconv[m][k]
    hevm.setInput(TAPS + k, wrap(v))

# The n-th diagonal of the 10x180 output layer.
for n in range(CLASSES):
    v = [0.0] * slots
    for idx in range(FEAT):
        v[idx] = wfc[idx % CLASSES][(idx + n) % FEAT]
    hevm.setInput(2 * TAPS + n, v)

timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()

conv = np.zeros(FEAT)
for m in range(MAPS):
    for w in range(WIN):
        i, j = divmod(w, CONV)
        conv[m * WIN + w] = sum(
            wconv[m][k] * image[STRIDE * i + k // KERNEL][STRIDE * j + k % KERNEL]
            for k in range(TAPS))
act = conv * conv
expected = np.array([float(np.dot(wfc[j], act)) for j in range(CLASSES)])

diff = res[0][:CLASSES] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
