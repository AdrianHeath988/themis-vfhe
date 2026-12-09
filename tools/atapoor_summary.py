#!/usr/bin/env python3
"""Pull the comparison-table metrics out of an Atapoor proved-run log."""
import os, re, sys

log = open(sys.argv[1], errors="replace").read()


def num(pat, cast=float, default=float("nan")):
    m = re.search(pat, log)
    return cast(m.group(1)) if m else default


npass = len(re.findall(r"verify=PASS|proof=OK", log))
nfail = len(re.findall(r"verify=FAIL|proof=FAIL|not satisfied|missing CRS", log))
prove_ms = [int(x) for x in re.findall(r"prove/verify split: prove=(\d+)ms", log)]
verify_ms = [int(x) for x in re.findall(r"prove/verify split: prove=\d+ms verify=(\d+)ms", log)]
loads = re.findall(r"crs_load\(mmap\) = (\d+) ms  (\S+\.crs)", log)
files = {f for _t, f in loads}

print("proofs PASS            : %d" % npass)
print("proofs FAIL            : %d" % nfail)
print("proof wall (s)         : %.2f" % num(r"latency \(s\): ([0-9.]+)"))
print("prove cumulative (s)   : %.2f" % (sum(prove_ms) / 1000.0))
print("verify cumulative (s)  : %.3f" % (sum(verify_ms) / 1000.0))
print("crs load cumulative (s): %.2f" % (sum(int(t) for t, _ in loads) / 1000.0))
print("distinct keys loaded   : %d (%.1f GB)"
      % (len(files),
         sum(os.path.getsize(f) for f in files if os.path.exists(f)) / 1e9))
print("rms                    : %s" % (re.search(r"rms: (\S+)", log) or ["", "n/a"])[1])
