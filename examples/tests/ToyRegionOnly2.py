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

# Region 1 is  a -> 2a -> 2a+1 -> 4a+2 -> 8a+4 -> (8a+4)^2
# Regions 2..10 are  x -> x+2 -> x+5 -> 2x+10 -> 4x+20 -> (4x+20)^2
#
# NOTE this circuit is a REGION-FORMATION stress test, not a numerics test: ten
# squarings take |a| <= 1 to ~1e431, which overflows float64 at region 8 and
# exceeds any CKKS modulus (12 limbs of ~2^31 is ~1e112) well before that. The RMS
# below is therefore expected to be inf/nan and says nothing about the backend --
# what this driver checks is that the compiled program EXECUTES: that every op
# dispatches, the 12-limb N=2^15 chain builds, and hevm.run() completes.
expected = (8.0 * np.array(a) + 4.0) ** 2
for _ in range(9):
    expected = (4.0 * expected + 20.0) ** 2
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
