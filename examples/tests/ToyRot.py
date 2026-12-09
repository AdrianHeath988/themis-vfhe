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

# Reference: a + roll(a,-1). hc rotate(1) shifts slots left by one.
a_arr = np.array(a)
expected = a_arr + np.roll(a_arr, -1)
actual = np.asarray(res[0][:slots], dtype=float)
rms = float(np.sqrt(np.mean((actual - expected) ** 2)))

print("=" * 62)
print("EXPECTED[:6] =", np.round(expected[:6], 4))
print("ACTUAL  [:6] =", np.round(actual[:6], 4))
print("expected: min=%9.4f max=%9.4f  mean|.|=%9.4f" % (expected.min(), expected.max(), np.abs(expected).mean()))
print("actual  : min=%9.4f max=%9.4f  mean|.|=%9.4f" % (actual.min(), actual.max(), np.abs(actual).mean()))
print("corr(actual, expected) = %.6f" % np.corrcoef(actual, expected)[0, 1])
# If the rotate went the WRONG WAY, actual should match a + roll(a, +1) instead.
alt = a_arr + np.roll(a_arr, +1)
print("corr vs roll(+1) alt   = %.6f" % np.corrcoef(actual, alt)[0, 1])
# If the rotate was a NO-OP, actual would be 2a.
print("corr vs 2a (no-op rot) = %.6f" % np.corrcoef(actual, 2 * a_arr)[0, 1])
print("=" * 62)

hevm.printer(timer / pow(10, 9), rms)
