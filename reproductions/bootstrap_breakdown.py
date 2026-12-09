#!/usr/bin/env python3
# Bootstrap table and text, from the work directory bootstrap.sh leaves behind:
#   - log2(QP) of the program chain and of the bootstrap chain (exact catalog primes);
#   - proofs and serial proving time per job family, and the share of the two key-switching
#     families (ctos_ks: rotations, evalmod_rl: relinearisations) quoted in the evaluation;
#   - serial / wall speed-up, if the proving wall time is given;
#   - the statistical soundness term (2D/(p-D))^rho per key, worst key first. D is the next
#     power of two >= constraints + stmt_size + 1 and p the proof field, both from .crs.meta.
#
#   python3 reproductions/bootstrap_breakdown.py [work dir] [prove wall seconds] [rho]
#
# Defaults: build/verify_gate_13q3d32, no wall time, rho = 12 (query_num of both SNARK
# parameter sets). Run from the repository root, after bootstrap.sh and before another
# reproduction regenerates include/vfhe/prime_catalog.json for its own chain. Needs the
# proof logs and .crs.meta files only, so it still works after the .crs files are deleted.
import collections, glob, json, math, os, re, sys

W = sys.argv[1] if len(sys.argv) > 1 else "build/verify_gate_13q3d32"
wall = float(sys.argv[2]) if len(sys.argv) > 2 else None
rho = int(sys.argv[3]) if len(sys.argv) > 3 else 12

# ---- chains -----------------------------------------------------------------------
v = {s["id"]: int(s["value"]) for s in json.load(open("include/vfhe/prime_catalog.json"))["slots"]}
lg = lambda ids: sum(math.log2(v[i]) for i in ids)
rq = ["Q0_60", "Q14_28", "Q15_28", "Q16_28"]
bq = rq + ["Q36_39", "Q37_39"] + [f"Q{i}_60" for i in range(1, 9)] + ["Q39_56", "Q40_56", "Q41_56"]
bp = ["P1_61", "P2_61", "P3_61", "P4_61"]
print("program chain  log2(QP) = %.3f  (limbs: %s)" % (lg(rq) + lg(["P1_61", "Q17_28"]),
      " ".join("%.2f" % math.log2(v[i]) for i in rq + ["P1_61", "Q17_28"])))
print("bootstrap      log2(QP) = %.3f  (Q %.1f over %d primes, P %.1f)" % (lg(bq) + lg(bp), lg(bq), len(bq), lg(bp)))

# ---- proofs and time per family ---------------------------------------------------
fam = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0]); n = 0; tot = 0.0
for f in glob.glob(W + "/dump/proof_logs/*.log"):
    name = re.sub(r'_[0-9]{5}.*$', '', os.path.basename(f))
    for line in open(f, errors='ignore').read().replace('\r', '\n').split('\n'):
        m = re.search(r'\[proof-timing\]\s+(\S+)\s+(.*)', line)
        if not m: continue
        d = dict(kv.split('=') for kv in m.group(2).split() if '=' in kv)
        g = lambda k: float(d.get(k, '0ms').replace('ms', '')) / 1000
        a = fam[name]; a[0] += 1; a[1] += g('total'); a[2] += g('prove'); a[3] += g('board+witness'); a[4] += g('crs_load')
        n += 1; tot += g('total')
print("\ntimed proofs %d, serial %.0f s" % (n, tot) + (", wall %.0f s, speed-up %.2fx" % (wall, tot / wall) if wall else ""))
for k, a in sorted(fam.items(), key=lambda x: -x[1][1]):
    print(f"  {k:14s} proofs {a[0]:5d} ({100*a[0]/n:5.1f}%)  time {a[1]:8.0f} s ({100*a[1]/tot:5.1f}%)"
          f"  prove {a[2]:7.0f}  board+witness {a[3]:6.0f}  crs_load {a[4]:6.0f}  mean {a[1]/a[0]:.1f} s")
ks, rl = fam['ctos_ks'], fam['evalmod_rl']
print("key switching (ctos_ks + evalmod_rl): %.1f%% of proofs, %.1f%% of proving time"
      % (100 * (ks[0] + rl[0]) / n, 100 * (ks[1] + rl[1]) / tot))

# ---- statistical term per key -----------------------------------------------------
rows = []
for f in glob.glob(W + "/keys/Lattigo/*.crs.meta"):
    d = {}
    for line in open(f):
        p = line.split()
        if len(p) >= 2 and p[0] in ('constraints', 'p_int', 'stmt_size', 'crs_id'): d[p[0]] = p[1]
    if 'constraints' in d and 'p_int' in d:
        c, p, s = int(d['constraints']), int(d['p_int']), int(d.get('stmt_size', 0))
        D = 1 << math.ceil(math.log2(c + s + 1))
        rows.append((rho * math.log2(2 * D / (p - D)), int(math.log2(D)), math.log2(p), c, d.get('crs_id', os.path.basename(f))))
rows.sort(reverse=True)
print("\n%d keys with metadata; statistical term (2D/(p-D))^%d, largest first:" % (len(rows), rho))
for e, ld, lp, c, cid in rows[:5]:
    print(f"  2^{e:.1f}  D=2^{ld}  log2(p)={lp:.2f}  constraints={c}  {cid}")
by = collections.defaultdict(list)
for r in rows: by[round(r[2])].append(r)
for bits in sorted(by):
    e, ld, lp, c, cid = max(by[bits])
    print(f"  fields of ~{bits} bits: {len(by[bits]):4d} keys, largest term 2^{e:.1f} at D=2^{ld}")
