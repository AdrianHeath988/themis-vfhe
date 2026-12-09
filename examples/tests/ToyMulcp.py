import hecate as hc
import json, sys, time
import numpy as np
from pathlib import Path
from random import seed, uniform
seed(100)
ct = sys.argv[1]; opt = int(sys.argv[2]); hc.setLibnHW(sys.argv)
stem = Path(__file__).stem
hevm = hc.HEVM()
hevm.load(f"traced/_hecate_{stem}.cst", f"optimized/{ct}/{stem}.{opt}._hecate_{stem}.hevm")
with open(Path(__file__).resolve().parent.parent.parent / f"profiled_{sys.argv[3]}_{sys.argv[4]}.json") as f:
    slots = json.load(f)["polynomialDegree"] >> 1
a = [uniform(-1.0, 1.0) for _ in range(slots)]
hevm.setInput(0, a)
t = time.perf_counter_ns(); hevm.run(); t = time.perf_counter_ns() - t
res = hevm.getOutput()
# The encoder tiles a short constant across the slots (vm.encode: values[i % len]),
# which np.resize reproduces exactly.
w = np.resize(np.array([0.5, 1.5]), slots)
rms = float(np.sqrt(np.mean((res[0][:slots] - np.array(a)*w) ** 2)))
hevm.printer(t/1e9, rms)
