#!/usr/bin/env python3
"""maint_sweep.py -- end-to-end proof wall vs the number of key-switch CRS keys.

Measures the thing that actually matters for a prover deployment: the WALL time
of the proof section, CRS loading included, as the number of level-independent
key-switch (relin) keys is varied.

Why this is expected to have an interior optimum, not a monotone trend:
  - MORE keys  -> each relin proves a board sized to its own level instead of the
                  top-of-chain blueprint, so prove time falls.
  - MORE keys  -> a larger resident working set, so CRS load traffic and scheduler
                  eviction rise.
The paper (Atapoor et al. §3.2) models only the first axis and treats CRS as a
one-time setup artifact; in a resident-key scheduler it is paid per proof.

METHOD. At 8 limbs the cap ladders are NOT nested (caps(2)={5,8} vs caps(3)={3,6,8}),
so in general each K needs boards the others never build. But K=6's board set is a
strict SUPERSET of every K<=6 (verified), so ONE bake covers the whole sweep and every
point can then be timed off the same warm cache, round-robin. That removes the
between-point drift that a blocked per-K sweep suffers -- which matters here because a
K=1-vs-K=2 null experiment (byte-identical key sets) previously measured 22% apart.

K >= 6 saturates: caps(6..8) are all the same board assignment, so 6 is the floor.

K IS PINNED HERE, and only here. In a normal compile it is derived by the cost model
(include/vfhe/MaintenanceCostModel.h) from the program's level spread and the host
residency budget; there is no configured key count. This sweep is the measurement
that model is answerable to, so it overrides it outright (--vfhe-maint-force-k) --
a sweep whose points the compiler could quietly re-choose would measure nothing.
To exercise the MODEL rather than override it, sweep --vfhe-maint-residency-gb
instead: the budget is the knob that decides K, and walking it reproduces these same
points through the path production actually takes.

  ./venv/bin/python3 tools/maint_sweep.py            # bake + sweep K=1..6, 3 reps
  SWEEP_KS=1,3,6 SWEEP_REPS=2 ./venv/bin/python3 tools/maint_sweep.py
  SWEEP_SKIP_BAKE=1 ...                              # cache already holds K=6's set
"""
import os
import re
import sys
import glob
import json
import time
import subprocess
import statistics as st

HECATE = os.path.expanduser("~/v-hecate-compiler")
EXAMPLES = os.path.join(HECATE, "examples")
CACHE = os.path.expanduser("~/.hevm/vfhe-crs")
HOPT = os.path.join(HECATE, "build", "bin", "hecate-opt")
LIBDIR = os.path.join(HECATE, "build", "lib")
SYSROOT_LIB = os.path.expanduser("~/toolchain/sysroot/usr/lib/x86_64-linux-gnu")
PROFILE = os.path.join(HECATE, "profiled_LATTIGO_CPU.json")
ENVSH = os.path.expanduser("~/toolchain/env.sh")
OUT = os.path.join(HECATE, "results", "maint_sweep")
PY = sys.executable

CIRCUIT = os.environ.get("SWEEP_CIRCUIT", "ToyRegionOnly")
WATERLINE = os.environ.get("SWEEP_WATERLINE", "30")
KS = [int(x) for x in os.environ.get("SWEEP_KS", "1,2,3,5").split(",")]
REPS = int(os.environ.get("SWEEP_REPS", "3"))
BAKE_K = int(os.environ.get("SWEEP_BAKE_K", str(max(KS))))
SKIP_BAKE = os.environ.get("SWEEP_SKIP_BAKE", "") not in ("", "0")
# k=3 is the measured knee on this box (1:151.7s 2:134.6s 3:104.5s 4:127.0s 5:138.8s).
PER_GPU = os.environ.get("SWEEP_PER_GPU_SERVERS", "3")

# 8-limb provable chain: the shortest that lets the depth-5 circuit compile with no
# bootstrap. MUST match the compiled ActiveConfig.
CHAIN = {"HECATE_LATTIGO_LOGN": "14", "HECATE_LATTIGO_QCOUNT": "8",
         "HECATE_LATTIGO_QBITS": "28", "HECATE_LATTIGO_Q0BITS": "28",
         "HECATE_LATTIGO_PCOUNT": "1", "HECATE_LATTIGO_SCALE": "30"}

_p = subprocess.run(["bash", "-c", "source %s >/dev/null 2>&1 && env -0" % ENVSH],
                    text=True, capture_output=True)
TENV = dict(c.split("=", 1) for c in _p.stdout.split("\0") if "=" in c)


def run(cmd, env=None, cwd=None, feed=False, timeout=10800):
    e = dict(TENV)
    e["LD_LIBRARY_PATH"] = os.pathsep.join([LIBDIR, SYSROOT_LIB,
                                            e.get("LD_LIBRARY_PATH", "")])
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=e, input=("\n" if feed else None),
                       text=True, capture_output=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def plan_caps():
    """The ladder the compiler just chose. It depends on the program's level
    histogram and on a cost model the prover does not run, so the prover cannot
    re-derive it and has to be told (HECATE_VFHE_MAINT_CAPS). This is the ONLY
    channel: get it wrong and the compile-time crs_id names a board nobody built."""
    mp = os.path.join(EXAMPLES, "optimized", "dacapo",
                      "%s.%s.maintenance_plan.json" % (CIRCUIT, WATERLINE))
    if not os.path.exists(mp):
        return ""
    return ",".join(str(c) for c in (json.load(open(mp)).get("caps") or []))


def compile_at(K):
    # Regions are OFF by default (SWEEP_REGIONS=1 re-enables). This sweep ablates
    # the key-switch ladder; the region builder is orthogonal to it, and the region
    # PROVE path currently corrupts device state -- a relin proof scheduled after a
    # region proof faults with an illegal memory access in the GPU response
    # (r1cs_lattice_snark.hpp:784), reproducible on a single GPU with no batching.
    # Leaving it off keeps this sweep runnable and changes nothing it measures.
    cmd = [HOPT, "--dacapo", "--enable-vfhe"]
    if os.environ.get("SWEEP_REGIONS", "") not in ("", "0"):
        cmd.append("--vfhe-regions")
    cmd += ["--vfhe-maint-force-k=%d" % K, "--ckks-config=%s" % PROFILE,
            "--waterline=%s" % WATERLINE,
            os.path.join("traced", "%s.mlir" % CIRCUIT), "-o",
            os.path.join(EXAMPLES, "optimized", "dacapo",
                         "%s.%s.mlir" % (CIRCUIT, WATERLINE))]
    return run(cmd, cwd=EXAMPLES)


def parse(log):
    """Everything the run tells us about the proof section."""
    d = {}
    m = re.search(r"latency \(s\): ([0-9.]+)", log)
    # hevm.run() wall == the proof section end-to-end (blocks until proofs drain)
    d["proof_wall"] = float(m.group(1)) if m else float("nan")
    d["prove_cum"] = sum(int(x) for x in re.findall(
        r"prove/verify split: prove=(\d+)ms", log)) / 1000.0
    d["verify_cum"] = sum(int(x) for x in re.findall(
        r"prove/verify split: prove=\d+ms verify=(\d+)ms", log)) / 1000.0
    # CRS load: distinct files mmap'd and the time spent doing it == the working set
    loads = re.findall(r"crs_load\(mmap\) = (\d+) ms  (\S+\.crs)", log)
    d["load_cum"] = sum(int(t) for t, _ in loads) / 1000.0
    files = {f for _t, f in loads}
    d["keys_loaded"] = len(files)
    d["bytes_loaded"] = sum(os.path.getsize(f) for f in files
                            if os.path.exists(f))
    rel = [(int(l), int(p)) for t, l, p in re.findall(
        r"\[proof-timing\] (RELIN\S*) +crs_load=(\d+)ms crs_gen=\d+ms "
        r"prove\+verify=(\d+)ms", log) if int(p) > 0]
    d["relin_n"] = len(rel)
    d["relin_pv"] = sum(p for _l, p in rel) / 1000.0
    d["relin_load"] = sum(l for l, _p in rel) / 1000.0
    d["npass"] = len(re.findall(r"verify=PASS|proof=OK", log))
    d["nfail"] = len(re.findall(r"verify=FAIL|proof=FAIL|not satisfied|missing CRS", log))
    d["baked_inline"] = len(re.findall(r"\[crs-cache\] saved", log))
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "sweep.log"), "a")

    def w(s):
        logf.write(s + "\n"); logf.flush(); print(s, flush=True)

    w("\n" + "=" * 84)
    w("proof-section wall vs num_maintenance_keys   circuit=%s  K=%s  reps=%d"
      % (CIRCUIT, KS, REPS))
    w("chain: N=2^14 q_count=8 (bootstrap-free)  per_gpu_servers=%s" % PER_GPU)
    w("=" * 84)

    rc, out = run([PY, os.path.join(EXAMPLES, "benchmarks", "%s.py" % CIRCUIT)],
                  cwd=EXAMPLES)
    if rc != 0:
        w("TRACE FAILED\n%s" % out[-600:]); return 1

    # ---- phase 1: one bake covering every K (K=BAKE_K's set is the superset) ----
    if not SKIP_BAKE:
        w("\n[bake] generating K=%d's key set (superset of all K<=%d)" % (BAKE_K, BAKE_K))
        rc, _ = compile_at(BAKE_K)
        if rc != 0:
            w("  COMPILE FAILED"); return 1
        genenv = dict(CHAIN)
        genenv.update({"HECATE_VFHE_SINK": "lattice",
                       "HECATE_CRS_GENONLY": "1", "HECATE_CRS_CACHE": "1",
                       "HECATE_CRS_GPU": "1", "HECATE_QAP_GEN_GPU": "1",
                       "HECATE_PROVE_GPUS": "8"})
        bcaps = plan_caps()
        if bcaps:
            genenv["HECATE_VFHE_MAINT_CAPS"] = bcaps
        t0 = time.time()
        rc, glog = run([PY, os.path.join("tests", "%s.py" % CIRCUIT),
                        "dacapo", WATERLINE, "LATTIGO", "CPU"],
                       env=genenv, cwd=EXAMPLES, feed=True)
        open(os.path.join(OUT, "bake.log"), "w").write(glog)
        files = glob.glob(os.path.join(CACHE, "*.crs"))
        w("  bake wall=%.0fs  cache now %d keys, %.0f GB  (rc=%d)"
          % (time.time() - t0, len(files),
             sum(os.path.getsize(f) for f in files) / 1e9, rc))

    # ---- phase 2: interleaved runs, round-robin over K ----
    res = {K: [] for K in KS}
    runenv = dict(CHAIN)
    runenv.update({"HECATE_VFHE_SINK": "lattice", "HECATE_CRS_CACHE": "1",
                   "HECATE_CRS_GPU": "1", "HECATE_QAP_GPU": "1",
                   "HECATE_SCHED": "1", "HECATE_SCHED_PREFETCH": "1",
                   "HECATE_SCHED_KEYS": os.environ.get("SWEEP_SCHED_KEYS", "4"),
                   "HECATE_SCHED_EVICT_OPS": "8",
                   # Byte-denominated residency ceiling. Without it the slot budget
                   # (servers x SCHED_KEYS) exceeds the distinct-key count at every
                   # K, eviction never fires, and each point measures "does the whole
                   # working set fit in RAM" rather than the CRS/prove tradeoff.
                   # Same ceiling at every K so all points share one policy.
                   "HECATE_SCHED_HOST_GB": os.environ.get("SWEEP_HOST_GB", "300"),
                   "HECATE_PER_GPU_SERVERS": PER_GPU,
                   "HECATE_PROOF_TIMING": "1", "HECATE_PROVE_GPUS": "8"})
    w("")
    for rep in range(REPS):
        for K in KS:
            rc, _ = compile_at(K)
            if rc != 0:
                w("  compile failed K=%d" % K); continue
            env = dict(runenv)
            caps = plan_caps()          # the compiler's ladder -> prover
            if caps:
                env["HECATE_VFHE_MAINT_CAPS"] = caps
            t0 = time.time()
            rc, log = run([PY, os.path.join("tests", "%s.py" % CIRCUIT),
                           "dacapo", WATERLINE, "LATTIGO", "CPU"],
                          env=env, cwd=EXAMPLES, feed=True)
            outer = time.time() - t0
            open(os.path.join(OUT, "K%d_r%d.log" % (K, rep + 1)), "w").write(log)
            d = parse(log); d["outer"] = outer
            res[K].append(d)
            w("  rep%d K=%d %-12s proof_wall=%7.2fs  prove=%7.1fs verify=%5.1fs "
              "load=%6.1fs  keys=%2d (%5.0f GB)  relin=%d/%6.1fs  PASS=%d FAIL=%d%s"
              % (rep + 1, K, "caps=[%s]" % caps, d["proof_wall"], d["prove_cum"],
                 d["verify_cum"],
                 d["load_cum"], d["keys_loaded"], d["bytes_loaded"] / 1e9,
                 d["relin_n"], d["relin_pv"], d["npass"], d["nfail"],
                 "  [baked %d inline]" % d["baked_inline"] if d["baked_inline"] else ""))

    # ---- report ----
    w("\n" + "-" * 84)
    w("%-3s %-22s %-9s %-9s %-9s %-14s %s"
      % ("K", "proof wall s (min/med/max)", "prove s", "verify s", "load s",
         "working set", "vs K=1"))
    base = None
    for K in KS:
        r = res[K]
        if not r:
            continue
        wl = [x["proof_wall"] for x in r]
        med = st.median(wl)
        if base is None:
            base = med
        w("%-3d %-22s %-9.1f %-9.1f %-9.1f %-14s %+.1f%%"
          % (K, "%.1f / %.1f / %.1f" % (min(wl), med, max(wl)),
             st.median([x["prove_cum"] for x in r]),
             st.median([x["verify_cum"] for x in r]),
             st.median([x["load_cum"] for x in r]),
             "%d keys %.0fGB" % (r[0]["keys_loaded"], r[0]["bytes_loaded"] / 1e9),
             100 * (med / base - 1)))
    json.dump({str(K): res[K] for K in KS},
              open(os.path.join(OUT, "sweep.json"), "w"), indent=1)
    w("\nverify is reported separately so it can be excluded; proof_wall is the "
      "hevm.run() wall (CRS load + witness gen + prove + verify, all inclusive).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
