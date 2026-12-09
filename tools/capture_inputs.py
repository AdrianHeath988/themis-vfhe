#!/usr/bin/env python3
"""Capture the input vectors a test harness passes to hevm.setInput, without running FHE.

Runs examples/tests/<name>.py against a stub `hecate` module whose HEVM records
setInput and stops at run(). Writes <out>.npz with one array per input index.
    python3 tools/capture_inputs.py SobelFilter /path/out.npz
"""
import os, runpy, sys, tempfile, types
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent.parent
name, out = sys.argv[1], sys.argv[2]
REPLAY = os.environ.get("REPLAY")  # "mlir|cst|N" -> getOutput returns the plaintext replay
captured = {}
state = {}

class _Stop(Exception):
    pass

class HEVM:
    def __init__(self, *a, **k): pass
    def load(self, *a, **k): pass
    def setInput(self, i, data): captured[i] = np.array(data, dtype=float)
    def run(self, *a, **k):
        if not REPLAY:
            raise _Stop
        sys.path.insert(0, str(H / "tools"))
        import ckks_error_bound as eb, json as _j
        mlir, cst, N = REPLAY.split("|")
        cat = _j.load(open(H / "include/vfhe/prime_catalog.json"))
        Q = [int(s["value"]) for s in cat["slots"] if s["role"] == "Q" and s["bit_width"] == 28]
        r = eb.run(mlir, cst, Q[:8], 2013265921, int(N),
                   inputs=[captured[i] for i in sorted(captured)])
        state["out"] = r["out"]
    def getOutput(self):
        return np.array([state["out"]])
    def printer(self, lat, rms, *a, **k): print(f"REPLAY rms vs test reference: {rms:.3e}")
    def __getattr__(self, k): return lambda *a, **kw: None

hc = types.ModuleType("hecate")
hc.HEVM = HEVM
hc.setLibnHW = lambda *a, **k: None
hc.hecate_dir = H
hc.__getattr__ = lambda k: (lambda *a, **kw: None)
sys.modules["hecate"] = hc

os.chdir(H / "examples")
sys.path.insert(0, str(H / "examples" / "tests"))
sys.argv = [f"tests/{name}.py", "dacapo", "30", "LATTIGO", "CPU"]
try:
    runpy.run_path(f"tests/{name}.py", run_name="__main__")
except _Stop:
    pass
np.savez(out, **{str(k): v for k, v in sorted(captured.items())})
print(name, {k: (v.shape, float(np.abs(v).max())) for k, v in sorted(captured.items())})
