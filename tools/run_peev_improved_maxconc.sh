#!/usr/bin/env bash
# PEEV_Improved at maximum concurrency.
#
# WHY: the K=1024 circuit is rotate-dominated -- 90 of its 123 proofs -- and every
# rotate key is a distinct 29.6 GB CRS (80 distinct crs_ids over 90 proofs, so there is
# almost nothing to reuse). 2.60 TB therefore HAS to come off disk, and the run is
# bounded by how fast we can stream it, not by GPU math.
#
# The 2286 s baseline moved 2.60 TB in 2286 s = 1.14 GB/s. Measured ceiling on this
# array is 3.9 GB/s single-stream and 6.57 GB/s across 4 streams, so the baseline was
# using under a fifth of the available bandwidth: HECATE_SCHED_KEYS=2 left each server
# with one key resident and one prefetching, which serialises load behind prove.
#
# That 2 was chosen while 127 GB was leaking into tmpfs and every run was thrashing. It
# is not a property of the workload. With 968 GB free the residency can go up:
#
#   8 servers x 3 keys x 29.6 GB = 710 GB resident, inside HECATE_SCHED_HOST_GB=800.
#
# That arithmetic was WRONG and the run died at 44/123: actual AnonPages reached 891 GB,
# swap hit zero and a prover was killed. A resident CRS costs materially more than its
# key bytes (the expanded A matrix), and HECATE_SCHED_HOST_GB caps counted key bytes,
# not process RSS -- so 800 does not bound what the machine actually pays.
#
# It also bought nothing. Measured: KEYS=2 -> 1.14 GB/s, KEYS=3 -> 1.18 GB/s. The entire
# speedup came from block readahead (128 KB -> 8 MB = 1.14 -> 6.15 GB/s), which is free
# in memory terms. So residency goes back to the value that is known to fit, and the
# readahead does the work:
#
#   REQUIRED, and it does NOT survive reboot:
#     echo 8192 | sudo tee /sys/block/dm-0/queue/read_ahead_kb
#     echo 8192 | sudo tee /sys/block/nvme0n1/queue/read_ahead_kb
#
# Do not raise readahead further: 6.15 GB/s is ~78% of this drive's PCIe 4.0 x4 ceiling
# (Micron 7450), so it is device-bound now, and extra readahead only adds page-cache
# pressure -- which is what tipped the 891 GB run over.
#
# Artifact writing stays ON so this is comparable to the 2286 s baseline, which also
# wrote them -- concurrency is the only variable changed.
set -uo pipefail
export HECATE="${HECATE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ~/toolchain/env.sh >/dev/null 2>&1
export LD_LIBRARY_PATH=$HECATE/build/lib:$HOME/toolchain/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
source $HECATE/venv/bin/activate
export HECATE_LATTIGO_LOGN=14 HECATE_LATTIGO_QCOUNT=8 HECATE_LATTIGO_QBITS=28 \
       HECATE_LATTIGO_Q0BITS=28 HECATE_LATTIGO_PCOUNT=1 HECATE_LATTIGO_SCALE=30
# /tmp is tmpfs (RAM); keep the relin spills on disk.
export TMPDIR=$HOME/.hevm/tmp
mkdir -p "$TMPDIR"
cd $HECATE/examples

B=PEEV_Improved
OUT=$HECATE/results/peev/$B; mkdir -p "$OUT"
PDIR=$HECATE/results/peev/artifacts_${B}_maxconc; rm -rf "$PDIR"; mkdir -p "$PDIR"
CAPS=$(python3 -c "import json;print(','.join(map(str,json.load(open('optimized/dacapo/$B.30.maintenance_plan.json'))['caps'])))")

echo "=== $B K=1024 caps=[$CAPS] MAX CONCURRENCY"
echo "    8 GPUs x 1 server, 2 resident keys/server, 450 GB cap, 8 MB readahead"
t0=$(date +%s)
env PEEV_K=1024 HECATE_CRS_PLAN_DIR=$HOME/.hevm/vfhe-crs-plan HECATE_VFHE_PROOF_DIR=$PDIR \
HECATE_VFHE_SINK=lattice HECATE_VFHE_MAINT_CAPS=$CAPS \
HECATE_CRS_CACHE=1 HECATE_CRS_GPU=1 HECATE_QAP_GPU=1 HECATE_QAP_GEN_GPU=1 \
HECATE_SCHED=1 HECATE_SCHED_PREFETCH=1 HECATE_SCHED_KEYS=2 HECATE_SCHED_EVICT_OPS=32 \
HECATE_SCHED_HOST_GB=450 HECATE_A_CACHE=1 HECATE_SCHED_BATCH=16 \
HECATE_PROVE_GPUS=8 HECATE_PER_GPU_SERVERS=1 HECATE_PROOF_TIMING=1 \
  bash -c "printf '\n' | python3 tests/$B.py dacapo 30 LATTIGO CPU" > "$OUT/maxconc.log" 2>&1
wall=$(( $(date +%s) - t0 ))

lat=$(grep -oE "latency \(s\): [0-9.]+" "$OUT/maxconc.log" | grep -oE "[0-9.]+")
pass=$(grep -cE "verify=PASS|proof=OK" "$OUT/maxconc.log")
fail=$(grep -cE "verify=FAIL|proof=FAIL|not satisfied|missing CRS|PROOFS LOST|INCOMPLETE" "$OUT/maxconc.log")
ver=$(grep -oE "prove/verify split: prove=[0-9]+ms verify=[0-9]+ms" "$OUT/maxconc.log" \
      | grep -oE "verify=[0-9]+" | grep -oE "[0-9]+" | paste -sd+ | bc)
rms=$(grep -oE "rms: [0-9.e+-]+" "$OUT/maxconc.log" | cut -d' ' -f2)
gates=$(grep -E 'verify=PASS|proof=OK' "$OUT/maxconc.log" | grep -oE "constraints=[0-9]+" | cut -d= -f2 | paste -sd+ | bc)

echo "RESULT $B-maxconc proofs=$pass fail=$fail prove_wall=${lat}s wall=${wall}s verify=$(echo "scale=3;${ver:-0}/1000"|bc)s rms=$rms gates=${gates:-0}"
echo "PAYLOAD $B-maxconc total=$(du -sb "$PDIR" 2>/dev/null | cut -f1) bytes across $(find "$PDIR" -type f | wc -l) artifacts"
# 2.60 TB of rotate CRS is the fixed cost; report the rate so the next tuning step has a
# number to beat rather than a wall time to guess at.
echo "THROUGHPUT 2.60 TB of rotate CRS / ${lat}s = $(echo "scale=2; 2662 / ${lat:-1}" | bc) GB/s  (baseline 1.14, disk ceiling ~6.6)"
