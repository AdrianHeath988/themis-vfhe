#!/usr/bin/env python3
"""region_ablation.py -- proof-section wall with and without region unification.

Ablates BuildVFHERegions: arm `off` compiles with --enable-vfhe only, so every
pointwise op proves against its own per-op board; arm `on` adds --vfhe-regions, so
a maximal pointwise run is unified onto ONE region board and its interior wires
never leave it.

METHOD. The two arms need different boards, but their crs_ids are disjoint, so both
key sets can live in one cache and the arms can be interleaved rep-by-rep off a
single warm store. That matters: a null experiment on this box (byte-identical key
sets) once measured 22% apart when the points were run blocked instead of
interleaved. Loading is on demand by crs_id, so an arm never pays for the other
arm's keys.

K IS PINNED in both arms (--vfhe-maint-force-k) so the key-switch ladder cannot
move underneath the comparison -- the relin/rescale families are common to both
arms and are not what is being ablated.

  ./venv/bin/python3 tools/region_ablation.py            # bake both arms, 3 reps
  ABL_REPS=5 ABL_K=2 ./venv/bin/python3 tools/region_ablation.py
  ABL_SKIP_BAKE=1 ...                                    # cache already holds both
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
OUT = os.path.join(HECATE, "results", "region_ablation")
PY = sys.executable

CIRCUIT = os.environ.get("ABL_CIRCUIT", "ToyRegionOnly")
WATERLINE = os.environ.get("ABL_WATERLINE", "30")
REPS = int(os.environ.get("ABL_REPS", "3"))
K = int(os.environ.get("ABL_K", "2"))
SKIP_BAKE = os.environ.get("ABL_SKIP_BAKE", "") not in ("", "0")
PER_GPU = os.environ.get("ABL_PER_GPU_SERVERS", "3")
ARMS = ["off", "on"]

# 8-limb provable chain at N=2^14. MUST match the compiled ActiveConfig.
CHAIN = {"HECATE_LATTIGO_LOGN": "14", "HECATE_LATTIGO_QCOUNT": "8",
         "HECATE_LATTIGO_QBITS": "28", "HECATE_LATTIGO_Q0BITS": "28",
         "HECATE_LATTIGO_PCOUNT": "1", "HECATE_LATTIGO_SCALE": "30"}

_p = subprocess.run(["bash", "-c", "source %s >/dev/null 2>&1 && env -0" % ENVSH],
                    text=True, capture_output=True)
TENV = dict(c.split("=", 1) for c in _p.stdout.split("\0") if "=" in c)


def run(cmd, env=None, cwd=None, feed=False, timeout=14400):
    e = dict(TENV)
    e["LD_LIBRARY_PATH"] = os.pathsep.join([LIBDIR, SYSROOT_LIB,
                                            e.get("LD_LIBRARY_PATH", "")])
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=e, input=("\n" if feed else None),
                       text=True, capture_output=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def compile_arm(arm):
    """Both arms mark and assign maintenance keys identically; only the region
    builder differs. Output path is fixed -- the run harness derives it."""
    cmd = [HOPT, "--dacapo", "--enable-vfhe", "--vfhe-maint-force-k=%d" % K,
           "--ckks-config=%s" % PROFILE, "--waterline=%s" % WATERLINE]
    if arm == "on":
        cmd.append("--vfhe-regions")
    cmd += [os.path.join("traced", "%s.mlir" % CIRCUIT), "-o",
            os.path.join(EXAMPLES, "optimized", "dacapo",
                         "%s.%s.mlir" % (CIRCUIT, WATERLINE))]
    return run(cmd, cwd=EXAMPLES)


def plan_caps():
    """The compiler's ladder -> the prover. It cannot be re-derived there."""
    mp = os.path.join(EXAMPLES, "optimized", "dacapo",
                      "%s.%s.maintenance_plan.json" % (CIRCUIT, WATERLINE))
    if not os.path.exists(mp):
        return ""
    return ",".join(str(c) for c in (json.load(open(mp)).get("caps") or []))


def region_plan():
    rp = os.path.join(EXAMPLES, "optimized", "dacapo",
                      "%s.%s.region_plan.json" % (CIRCUIT, WATERLINE))
    if not os.path.exists(rp):
        return {}
    d = json.load(open(rp))
    return {"regions": d["num_regions"], "shapes": d["num_distinct_shapes"],
            "keys": d["group_count"], "ops": d["num_ops_region"],
            "gb": d["admitted_footprint_bytes"] / 1e9}


def sidecar_stats():
    """What the arms actually differ in: how many marks are region members."""
    sc = os.path.join(EXAMPLES, "optimized", "dacapo",
                      "%s.%s._hecate_%s.hevm.sidecar.json"
                      % (CIRCUIT, WATERLINE, CIRCUIT))
    e = json.load(open(sc))["entries"]
    memb = [x for x in e if x["rgn_id"] >= 0]
    return {"limb_entries": len(e), "members": len(memb),
            "instances": len({x["rgn_id"] for x in memb})}


def parse(log):
    d = {}
    m = re.search(r"latency \(s\): ([0-9.]+)", log)
    d["proof_wall"] = float(m.group(1)) if m else float("nan")
    d["prove_cum"] = sum(int(x) for x in re.findall(
        r"prove/verify split: prove=(\d+)ms", log)) / 1000.0
    d["verify_cum"] = sum(int(x) for x in re.findall(
        r"prove/verify split: prove=\d+ms verify=(\d+)ms", log)) / 1000.0
    loads = re.findall(r"crs_load\(mmap\) = (\d+) ms  (\S+\.crs)", log)
    d["load_cum"] = sum(int(t) for t, _ in loads) / 1000.0
    files = {f for _t, f in loads}
    d["keys_loaded"] = len(files)
    d["bytes_loaded"] = sum(os.path.getsize(f) for f in files if os.path.exists(f))
    d["npass"] = len(re.findall(r"verify=PASS|proof=OK", log))
    d["nfail"] = len(re.findall(r"verify=FAIL|proof=FAIL|not satisfied|missing CRS", log))
    d["baked_inline"] = len(re.findall(r"\[crs-cache\] saved", log))
    return d


def runenv(caps):
    e = dict(CHAIN)
    e.update({"HECATE_VFHE_SINK": "lattice", "HECATE_CRS_CACHE": "1",
              "HECATE_CRS_GPU": "1", "HECATE_QAP_GPU": "1",
              "HECATE_SCHED": "1", "HECATE_SCHED_PREFETCH": "1",
              "HECATE_SCHED_KEYS": os.environ.get("ABL_SCHED_KEYS", "1"),
              "HECATE_SCHED_EVICT_OPS": "8",
              # Batching packs N witnesses into one batched multi-exp whose device
              # buffers are indexed d_pi_all + b*index; at relin dimensions (34.9M
              # rows) the default of 8 intermittently faults with an illegal memory
              # access in r1cs_lattice_snark.hpp:784. 1 = every job goes out as a
              # plain PROVE. Same setting in both arms, so the comparison is fair.
              "HECATE_SCHED_BATCH": os.environ.get("ABL_SCHED_BATCH", "1"),
              # The resident A-matrix device cache (a_matrix_acquire) is keyed on
              # (keys, mask, rows, coeffs) and REUSES its allocation across proofs
              # when the new A fits the old buffer. Region and relin boards have very
              # different dimensions, so a relin proof scheduled after a region proof
              # hits that path and dies with an illegal memory access in the GPU
              # response (r1cs_lattice_snark.hpp:784). Verified: cache on -> fault
              # every run; cache off -> 95/95 PASS. Off in BOTH arms, so the
              # comparison is unaffected.
              "HECATE_A_CACHE": os.environ.get("ABL_A_CACHE", "0"),
              "HECATE_SCHED_HOST_GB": os.environ.get("ABL_HOST_GB", "300"),
              "HECATE_PER_GPU_SERVERS": PER_GPU,
              "HECATE_PROOF_TIMING": "1", "HECATE_PROVE_GPUS": "8"})
    if caps:
        e["HECATE_VFHE_MAINT_CAPS"] = caps
    return e


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "ablation.log"), "a")

    def w(s):
        logf.write(s + "\n"); logf.flush(); print(s, flush=True)

    w("\n" + "=" * 88)
    w("region unification ablation  circuit=%s  K=%d (pinned)  reps=%d" % (CIRCUIT, K, REPS))
    w("chain: N=2^14 q_count=8  per_gpu_servers=%s" % PER_GPU)
    w("=" * 88)

    rc, out = run([PY, os.path.join(EXAMPLES, "benchmarks", "%s.py" % CIRCUIT)],
                  cwd=EXAMPLES)
    if rc != 0:
        w("TRACE FAILED\n%s" % out[-600:]); return 1

    # ---- what the two compiles differ in, on paper ----
    plans = {}
    for arm in ARMS:
        rc, out = compile_arm(arm)
        if rc != 0:
            w("COMPILE FAILED arm=%s\n%s" % (arm, out[-600:])); return 1
        plans[arm] = {"caps": plan_caps(), "sidecar": sidecar_stats(),
                      "region_plan": region_plan() if arm == "on" else {}}
        w("  arm=%-3s caps=[%s] sidecar=%s %s"
          % (arm, plans[arm]["caps"], plans[arm]["sidecar"],
             plans[arm]["region_plan"] or ""))

    # ---- phase 1: bake each arm's boards (disjoint crs_ids, one shared cache) ----
    if not SKIP_BAKE:
        for arm in ARMS:
            rc, _ = compile_arm(arm)
            genenv = dict(CHAIN)
            genenv.update({"HECATE_VFHE_SINK": "lattice", "HECATE_CRS_GENONLY": "1",
                           "HECATE_CRS_CACHE": "1", "HECATE_CRS_GPU": "1",
                           "HECATE_QAP_GEN_GPU": "1", "HECATE_PROVE_GPUS": "8"})
            caps = plan_caps()
            if caps:
                genenv["HECATE_VFHE_MAINT_CAPS"] = caps
            t0 = time.time()
            rc, glog = run([PY, os.path.join("tests", "%s.py" % CIRCUIT),
                            "dacapo", WATERLINE, "LATTIGO", "CPU"],
                           env=genenv, cwd=EXAMPLES, feed=True)
            open(os.path.join(OUT, "bake_%s.log" % arm), "w").write(glog)
            files = glob.glob(os.path.join(CACHE, "*.crs"))
            w("[bake] arm=%-3s wall=%.0fs -> cache %d keys, %.0f GB (rc=%d)"
              % (arm, time.time() - t0, len(files),
                 sum(os.path.getsize(f) for f in files) / 1e9, rc))

    # ---- phase 2: interleaved runs ----
    res = {a: [] for a in ARMS}
    w("")
    for rep in range(REPS):
        for arm in ARMS:
            rc, _ = compile_arm(arm)
            caps = plan_caps()
            t0 = time.time()
            rc, log = run([PY, os.path.join("tests", "%s.py" % CIRCUIT),
                           "dacapo", WATERLINE, "LATTIGO", "CPU"],
                          env=runenv(caps), cwd=EXAMPLES, feed=True)
            open(os.path.join(OUT, "%s_r%d.log" % (arm, rep + 1)), "w").write(log)
            d = parse(log); d["outer"] = time.time() - t0
            res[arm].append(d)
            w("  rep%d regions=%-3s proof_wall=%7.2fs  prove=%7.1fs verify=%5.1fs "
              "load=%6.1fs  keys=%2d (%5.0f GB)  proofs PASS=%d FAIL=%d%s"
              % (rep + 1, arm.upper(), d["proof_wall"], d["prove_cum"], d["verify_cum"],
                 d["load_cum"], d["keys_loaded"], d["bytes_loaded"] / 1e9,
                 d["npass"], d["nfail"],
                 "  [baked %d inline]" % d["baked_inline"] if d["baked_inline"] else ""))

    # ---- report ----
    w("\n" + "-" * 88)
    w("%-8s %-24s %-9s %-9s %-9s %-8s %s"
      % ("regions", "proof wall s (min/med/max)", "prove s", "verify s", "load s",
         "proofs", "vs OFF"))
    base = None
    for arm in ARMS:
        r = res[arm]
        if not r:
            continue
        wl = [x["proof_wall"] for x in r]
        med = st.median(wl)
        if base is None:
            base = med
        w("%-8s %-24s %-9.1f %-9.1f %-9.1f %-8d %+.1f%%"
          % (arm.upper(), "%.1f / %.1f / %.1f" % (min(wl), med, max(wl)),
             st.median([x["prove_cum"] for x in r]),
             st.median([x["verify_cum"] for x in r]),
             st.median([x["load_cum"] for x in r]),
             r[0]["npass"], 100 * (med / base - 1)))
    json.dump({"plans": plans, "runs": res},
              open(os.path.join(OUT, "ablation.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
