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

# rotate(1) shifts the slots LEFT by one, i.e. np.roll(a, -1); then
# region1: a -> 2a -> 2a+1 -> 4a+2 -> (4a+2)^2 ; region2: x -> x+2 -> 2x+4 -> 4x+8 -> (4x+8)^2
r = np.roll(np.array(a), -1)
x = (4.0 * r + 2.0) ** 2
expected = (4.0 * x + 8.0) ** 2
diff = res[0][:slots] - expected
rms = float(np.sqrt(np.mean(diff * diff)))
hevm.printer(timer / pow(10, 9), rms)
