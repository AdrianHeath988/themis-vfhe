#!/usr/bin/env python3
"""maint_benchmark.py -- A/B the key-switch blueprint bucketing.

For each K in KS: recompile the circuit with the rung count PINNED to K, bake every
CRS key it needs (gen-only pass), then run prove+verify on the resident-key
scheduler with all the runtime optimizations on, and record key inventory + timing.

K=1 is the historical single top-of-chain blueprint (every relin proves a level-L
board); K=2 splits the level range into two buckets so low-level relins prove a
smaller board. What we are measuring is whether that trades CRS bytes for prover
wall-clock the way the cost model says it should.

Nothing else pins K: a normal compile derives it from the cost model
(include/vfhe/MaintenanceCostModel.h), and --vfhe-maint-force-k exists so this
benchmark can hold the model still and check it against measurement. The ladder the
compiler chose is read back out of the maintenance plan and forwarded to the prover
(HECATE_VFHE_MAINT_CAPS) -- it is program-aware, so the prover cannot re-derive it,
and a mismatch means proving against a board no key was generated for.

The key cache is cleared between points, so each K bakes its own keys from scratch
and the reported sizes/timings are not contaminated by the other run.

    ./venv/bin/python3 tools/maint_benchmark.py            # ToyRegionOnly, K=1,2
    REGION_CIRCUIT=ToyBoot ./venv/bin/python3 tools/maint_benchmark.py
"""

import os
import re
import sys
import glob
import json
import time
import shutil
import subprocess
from collections import defaultdict

HECATE = os.path.expanduser("~/v-hecate-compiler")
EXAMPLES = os.path.join(HECATE, "examples")
CACHE = os.path.expanduser("~/.hevm/vfhe-crs")
CTXDIR = os.path.expanduser("~/.hevm/LATTIGO")
HOPT = os.path.join(HECATE, "build", "bin", "hecate-opt")
LIBDIR = os.path.join(HECATE, "build", "lib")
SYSROOT_LIB = os.path.expanduser("~/toolchain/sysroot/usr/lib/x86_64-linux-gnu")
PROFILE = os.path.join(HECATE, "profiled_LATTIGO_CPU.json")
ENVSH = os.path.expanduser("~/toolchain/env.sh")

CIRCUIT = os.environ.get("REGION_CIRCUIT", "ToyRegionOnly")
KS = [int(x) for x in os.environ.get("MAINT_KS", "1,2").split(",")]
WATERLINE = os.environ.get("MAINT_WATERLINE", "30")
REPS = int(os.environ.get("MAINT_REPS", "3"))
LOGFILE = os.path.join(HECATE, "maint_benchmark_%s.log" % CIRCUIT)
PY = sys.executable

# Runtime chain env -- MUST match the compiled ActiveConfig (N=2^14, 8-limb chain:
# 8 prover-bound 28-bit Q primes, which is the shortest chain that lets the
# depth-5 circuit compile with NO bootstrap).
CHAIN = {
    "HECATE_LATTIGO_LOGN":   "14",
    "HECATE_LATTIGO_QCOUNT": "8",
    "HECATE_LATTIGO_QBITS":  "28",
    "HECATE_LATTIGO_Q0BITS": "28",
    "HECATE_LATTIGO_PCOUNT": "1",
    "HECATE_LATTIGO_SCALE":  "30",
}


def _capture_toolchain_env():
    p = subprocess.run(["bash", "-c",
                        "source %s >/dev/null 2>&1 && env -0" % ENVSH],
                       text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("could not source %s:\n%s" % (ENVSH, p.stderr))
    out = {}
    for chunk in p.stdout.split("\0"):
        if "=" in chunk:
            k, v = chunk.split("=", 1)
            out[k] = v
    return out


TOOLCHAIN_ENV = _capture_toolchain_env()


def run(cmd, env=None, cwd=None, feed_newline=False, timeout=None):
    e = dict(TOOLCHAIN_ENV)
    e["LD_LIBRARY_PATH"] = os.pathsep.join(
        [LIBDIR, SYSROOT_LIB, e.get("LD_LIBRARY_PATH", "")])
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, cwd=cwd, env=e,
                           input=("\n" if feed_newline else None),
                           text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as t:
        return 124, ((t.stdout or "") + (t.stderr or "")
                     if isinstance(t.stdout, str) else "TIMEOUT")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def clear_cache():
    for f in glob.glob(os.path.join(CACHE, "*.crs")) + glob.glob(os.path.join(CACHE, "*.vk")):
        try:
            os.remove(f)
        except OSError:
            pass
    shutil.rmtree(CTXDIR, ignore_errors=True)   # force a fresh Lattigo context


def key_sizes():
    files = glob.glob(os.path.join(CACHE, "*.crs"))
    sizes = {os.path.basename(f): os.path.getsize(f) for f in files}
    return files, sizes, sum(sizes.values())


def map_saved_to_crsid(log):
    """Pair each '[crs-cache] saved <file>' with the crs_id / topology reported
    around it, so cached .crs files (named by FNV, not crs_id) can be attributed."""
    out = {}
    last = None
    for line in log.splitlines():
        m = re.search(r"\[crs-cache\] saved (\S+\.crs)", line)
        if m:
            last = os.path.basename(m.group(1))
            continue
        m = re.search(r"crs_id=(\S+)", line)
        if m and last:
            out[last] = m.group(1)
            last = None
            continue
        m = re.search(r"crs-ready ([A-Za-z0-9_]+)", line)
        if m and last:
            out[last] = m.group(1)
            last = None
    return out


def median(v):
    v = sorted(v)
    n = len(v)
    return 0.0 if n == 0 else (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2)


def relin_prove_total(log):
    """Cumulative prove+verify over the RELIN limb-proofs only. This is the
    apples-to-apples number across K: the SAME 16 real relin proofs run every
    time, and the only thing that changes is the blueprint board they prove
    against. 0ms entries are over-emitted limbs the runtime skipped."""
    rows = re.findall(
        r"\[proof-timing\] (RELIN\S*) +crs_load=\d+ms crs_gen=\d+ms "
        r"prove\+verify=(\d+)ms", log)
    return sum(int(p) for _t, p in rows) / 1000.0


def parse_timing(log):
    """prove/verify are summed across the parallel prover processes (cumulative,
    they overlap in wall clock)."""
    prove = sum(int(x) for x in
                re.findall(r"prove/verify split: prove=(\d+)ms", log))
    verify = sum(int(x) for x in
                 re.findall(r"prove/verify split: prove=\d+ms verify=(\d+)ms", log))
    npass = len(re.findall(r"verify=PASS|proof=OK", log))
    nfail = len(re.findall(r"verify=FAIL|proof=FAIL|not satisfied|missing CRS", log))
    return prove / 1000.0, verify / 1000.0, npass, nfail


def main():
    log = open(LOGFILE, "a")

    def w(s):
        log.write(s + "\n")
        log.flush()
        print(s, flush=True)

    w("\n" + "=" * 78)
    w("maintenance-key A/B   circuit=%s  K=%s  waterline=%s" %
      (CIRCUIT, KS, WATERLINE))
    w("chain: N=2^14 q_count=6 qbits=28 scale=30")
    w("=" * 78)

    # Trace once: the Earth IR is K-independent.
    rc, out = run([PY, os.path.join(EXAMPLES, "benchmarks", "%s.py" % CIRCUIT)],
                  cwd=EXAMPLES)
    if rc != 0:
        w("TRACE FAILED rc=%d\n%s" % (rc, out[-800:]))
        return 1

    results = {}
    for K in KS:
        w("\n### blueprint rungs (pinned) = %d ###" % K)
        t_k = time.time()
        clear_cache()

        # 1. compile
        out_mlir = os.path.join(EXAMPLES, "optimized", "dacapo",
                                "%s.%s.mlir" % (CIRCUIT, WATERLINE))
        rc, out = run([HOPT, "--dacapo", "--enable-vfhe", "--vfhe-regions",
                       "--vfhe-maint-force-k=%d" % K,
                       "--ckks-config=%s" % PROFILE,
                       "--waterline=%s" % WATERLINE,
                       os.path.join("traced", "%s.mlir" % CIRCUIT),
                       "-o", out_mlir], cwd=EXAMPLES)
        if rc != 0:
            w("  COMPILE FAILED rc=%d\n%s" % (rc, out[-800:]))
            continue
        mp = os.path.join(EXAMPLES, "optimized", "dacapo",
                          "%s.%s.maintenance_plan.json" % (CIRCUIT, WATERLINE))
        plan = json.load(open(mp)) if os.path.exists(mp) else {}
        w("  caps=%s  predicted board work %s -> %s"
          % (plan.get("caps"), plan.get("board_work_units_single_blueprint"),
             plan.get("board_work_units")))
        # The one channel the prover has for the ladder. Empty only if the program
        # has no key-switch ops at all, in which case there is nothing to forward.
        caps_env = ",".join(str(c) for c in (plan.get("caps") or []))

        # 2. bake every CRS key this build needs (gen-only, GPU keygen)
        gen_env = dict(CHAIN)
        gen_env.update({
            "HECATE_VFHE_SINK":       "lattice",
            # The prover must build the same boards the compile-time crs_ids name.
            "HECATE_VFHE_MAINT_CAPS": caps_env,
            "HECATE_CRS_GENONLY":     "1",
            "HECATE_CRS_CACHE":       "1",
            "HECATE_CRS_GPU":         "1",      # GPU CRS keygen
            "HECATE_QAP_GEN_GPU":     "1",      # GPU QAP instance map (keygen side)
            "HECATE_PROVE_GPUS":      "8",
        })
        t0 = time.time()
        rc, gen_log = run([PY, os.path.join("tests", "%s.py" % CIRCUIT),
                           "dacapo", WATERLINE, "LATTIGO", "CPU"],
                          env=gen_env, cwd=EXAMPLES, feed_newline=True,
                          timeout=7200)
        gen_wall = time.time() - t0
        open(os.path.join(HECATE, "maint_gen_K%d.log" % K), "w").write(gen_log)
        if rc != 0:
            w("  KEYGEN FAILED rc=%d (see maint_gen_K%d.log)\n%s"
              % (rc, K, gen_log[-1500:]))
            continue

        files, sizes, total = key_sizes()
        # Full per-key inventory, dumped BEFORE the next point clears the cache.
        # Board size is the direct evidence for which blueprint lengths this K
        # actually had to bake: a relin board grows with its cap, so an inventory
        # with no ~14 GB entries proves the top-of-chain board was never needed.
        inv = os.path.join(HECATE, "maint_keys_K%d.json" % K)
        json.dump({"K": K, "caps": plan.get("caps"), "total_bytes": total,
                   "keys": sorted(({"file": f, "bytes": b}
                                   for f, b in sizes.items()),
                                  key=lambda d: -d["bytes"])},
                  open(inv, "w"), indent=1)
        hist = defaultdict(int)
        for b in sizes.values():
            hist[round(b / 1e9, 1)] += 1
        w("  size classes: " + "  ".join(
            "%.1fGB x%d" % (g, n) for g, n in sorted(hist.items(), reverse=True)))
        attrib = map_saved_to_crsid(gen_log)
        by_kind = defaultdict(int)
        for base, sz in sizes.items():
            tag = attrib.get(base, "?")
            kind = tag.split("__")[0] if "__" in tag else tag
            by_kind[kind] += sz
        w("  keygen wall=%.1fs  keys=%d  total=%.2f GB"
          % (gen_wall, len(files), total / 1e9))
        for kind in sorted(by_kind, key=lambda k: -by_kind[k]):
            w("    %-24s %.2f GB" % (kind, by_kind[kind] / 1e9))

        # 3. prove + verify on the resident-key scheduler, all optimizations on.
        # Repeated REPS times off the now-warm cache: a single sample does not
        # separate the board-size effect from scheduler/page-cache noise.
        run_env = dict(CHAIN)
        run_env.update({
            "HECATE_VFHE_SINK":       "lattice",
            "HECATE_VFHE_MAINT_CAPS": caps_env,
            "HECATE_CRS_CACHE":       "1",      # reuse the keys baked above
            "HECATE_CRS_GPU":         "1",
            "HECATE_QAP_GPU":         "1",      # GPU QAP witness map (prove side)
            "HECATE_SCHED":           "1",      # resident-key scheduler (per-op proofs)
            "HECATE_SCHED_PREFETCH":  "1",      # read-ahead soonest-needed keys onto idle GPUs
            "HECATE_SCHED_KEYS":      "4",      # resident CRS keys per server (README default)
            "HECATE_SCHED_EVICT_OPS": "8",      # eviction horizon in ops (README default)
            "HECATE_PER_GPU_SERVERS": "1",      # catalog per_gpu_servers
            "HECATE_PROOF_TIMING":    "1",      # per-proof load/gen/prove breakdown
            "HECATE_PROVE_GPUS":      "8",
        })
        walls, proves, verifies, relins = [], [], [], []
        npass = nfail = 0
        for rep in range(REPS):
            t0 = time.time()
            rc, run_log = run([PY, os.path.join("tests", "%s.py" % CIRCUIT),
                               "dacapo", WATERLINE, "LATTIGO", "CPU"],
                              env=run_env, cwd=EXAMPLES, feed_newline=True,
                              timeout=7200)
            wall = time.time() - t0
            open(os.path.join(HECATE, "maint_run_K%d_r%d.log" % (K, rep + 1)),
                 "w").write(run_log)
            prove_s, verify_s, np_, nf_ = parse_timing(run_log)
            walls.append(wall); proves.append(prove_s); verifies.append(verify_s)
            relins.append(relin_prove_total(run_log))
            npass, nfail = np_, nf_
            w("    rep%d: wall=%6.2fs prove(cum)=%7.2fs relin_pv=%6.2fs "
              "PASS=%d FAIL=%d%s"
              % (rep + 1, wall, prove_s, relins[-1], np_, nf_,
                 "" if rc == 0 else "  rc=%d" % rc))

        results[K] = dict(caps=plan.get("caps"), keys=len(files), bytes=total,
                          gen_wall=gen_wall, walls=walls, proves=proves,
                          verifies=verifies, relins=relins,
                          npass=npass, nfail=nfail,
                          work=plan.get("board_work_units"))
        w("  medians: wall=%.1fs prove(cum)=%.1fs relin_pv=%.1fs"
          % (median(walls), median(proves), median(relins)))
        w("  point wall=%.1fs" % (time.time() - t_k))

    w("\n" + "-" * 92)
    w("%-3s %-14s %5s %8s %8s %22s %22s" %
      ("K", "caps", "keys", "CRS GB", "keygen", "wall s (min/med/max)",
       "relin prove+verify s"))
    base = results.get(KS[0])
    for K in KS:
        r = results.get(K)
        if not r:
            continue
        w("%-3d %-14s %5d %8.2f %8.0f %22s %22s" % (
            K, str(r["caps"]), r["keys"], r["bytes"] / 1e9, r["gen_wall"],
            "%.1f / %.1f / %.1f" % (min(r["walls"]), median(r["walls"]),
                                    max(r["walls"])),
            "%.1f / %.1f / %.1f" % (min(r["relins"]), median(r["relins"]),
                                    max(r["relins"]))))
    if base:
        w("")
        for K in KS:
            r = results.get(K)
            if not r or K == KS[0]:
                continue
            w("K=%d vs K=%d:  CRS %+.1f%%   wall %+.1f%%   relin prove+verify %+.1f%%"
              % (K, KS[0],
                 100 * (r["bytes"] / max(1, base["bytes"]) - 1),
                 100 * (median(r["walls"]) / max(1e-9, median(base["walls"])) - 1),
                 100 * (median(r["relins"]) / max(1e-9, median(base["relins"])) - 1)))
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
