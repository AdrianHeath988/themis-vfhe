#!/usr/bin/env python3
# Cascudo table, "comparable part": time inside the SNARK prover calls on one GPU, without
# key pinning and without CUDA copies. Cascudo et al. report commitments and sum-checks from
# micro-benchmarks and measure no loading or I/O, so those are left out on our side too.
#
#   python3 reproductions/cascudo_comparable.py <dir holding the four run directories>
#
# Reads prove.log of final_cascudo{,_1gpu} and final_cascudo_prof{,_1gpu}. cascudo_table.sh
# makes all four; the paper's came from camera_ready_final_tables.sh and
# camera_ready_cascudo_prof.sh. The copy time exists only in the
# profiled runs: the engine prints one total "[cuda-prof] memcpy" per server, with no
# host-to-device split, so the whole total is subtracted.
import collections, os, re, sys

def scan(d):
    c = collections.Counter()
    for raw in open(f'{d}/prove.log', errors='ignore'):
        for l in raw.replace('\r', '\n').split('\n'):
            m = re.search(r'\(leave\) ([A-Za-z0-9 ,()+_-]+?)\s*\[([0-9.]+)s', l)
            if m:
                k = m[1]
                if k.startswith('Call to r1cs lattice snark prover'): c['calls'] += float(m[2]); c['n_calls'] += 1
                elif k.startswith('Compute H'): c['H'] += float(m[2])
                elif k.startswith('Generating response'): c['resp'] += float(m[2])
            m = re.search(r'\[crs-pin\].* in ([0-9.]+) s', l)
            if m: c['pin'] += float(m[1]); c['n_pin'] += 1
            m = re.search(r'\[crs-load\] enc_qs=(\d+)ms matrices\+key=(\d+)ms', l)
            if m: c['load'] += (int(m[1]) + int(m[2])) / 1e3
            m = re.search(r'\[proof-timing\].*board\+witness=(\d+)ms', l)
            if m: c['board'] += int(m[1]) / 1e3
            m = re.search(r'\[cuda-prof\] threads=(\d+)\s+malloc ([0-9.]+)s/\d+ \(([0-9.]+) GB\)\s+free ([0-9.]+)s/\d+'
                          r'\s+memcpy ([0-9.]+)s/(\d+) \(([0-9.]+) GB\)', l)
            if m: c['prof_lines'] += 1; c['memcpy'] += float(m[5]); c['memcpy_GB'] += float(m[7])
            m = re.search(r'latency \(s\): ([0-9.]+)', l)
            if m: c['wall'] = float(m[1])
    return c

M = sys.argv[1]
for d in ('final_cascudo_1gpu', 'final_cascudo_prof_1gpu', 'final_cascudo', 'final_cascudo_prof'):
    if not os.path.exists(f'{M}/{d}/prove.log'): print(f"{d:24s} (no prove.log)"); continue
    c = scan(f'{M}/{d}')
    line = (f"{d:24s} wall {c['wall']:6.1f} s | prover calls {c['calls']:7.2f} s ({c['n_calls']}) "
            f"- key pinning {c['pin']:5.2f} s")
    if c['prof_lines']:
        line += (f" - CUDA copies {c['memcpy']:5.2f} s ({c['memcpy_GB']:.1f} GB)"
                 f" = {c['calls'] - c['pin'] - c['memcpy']:6.2f} s")
    else:
        line += f" = {c['calls'] - c['pin']:6.2f} s (copies not measured: unprofiled run)"
    print(line)
