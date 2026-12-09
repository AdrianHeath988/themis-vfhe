import hecate as hc
import json
import numpy as np
import sys
import time
from pathlib import Path
from random import seed, uniform

seed(100)

a_compile_type = sys.argv[1]
a_compile_opt = int(sys.argv[2])
hc.setLibnHW(sys.argv)

stem = Path(__file__).stem
hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{stem}.cst",
          f"optimized/{a_compile_type}/{stem}.{a_compile_opt}._hecate_{stem}.hevm")

lib_name, hw_name = sys.argv[3], sys.argv[4]
with open(Path(__file__).resolve().parent.parent.parent /
          f"profiled_{lib_name}_{hw_name}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1

a = [uniform(-1.0, 1.0) for _ in range(slots)]

hevm.setInput(0, a)
timer = time.perf_counter_ns()
hevm.run()
timer = time.perf_counter_ns() - timer
res = hevm.getOutput()

# Pin the program's own boundary onto the setup records. The setup half (evk
# digests, plaintext constants) is written by clientSetup at load(); this is the
# other half, and it can only run HERE -- an input is whatever the client chose to
# send and an output is not known until the server has answered. Without it the
# verifier reports the program's inputs and results as UNPINNED, which means the
# chain is self-consistent about values nobody checked against the client's own.
# No-op when HECATE_EXPECT_OUT is unset.
hevm.pinInputsOutputs()

# Reference: -(((a + roll(a,-1))^2) * 3.0 + 0.5)  (RMS is informational; bootstrap
# ops in the management may degrade it -- the proof pass/fail counts are the
# validation target).
a_arr = np.array(a)
t = a_arr + np.roll(a_arr, -1)
expected = -(t * t * 3.0 + 0.5)
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
