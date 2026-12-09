#!/usr/bin/env python3
"""Analytic CKKS error bound B for a compiled HECATE program (Reviewer D, Q2).

Walks the DaCapo-compiled ckks-dialect MLIR in program order. For every value it
tracks the level, the exact scale Delta (a float, as Lattigo tracks it: rescale
divides by the actual dropped prime), the message m in every slot, and a bound on
the error's standard deviation in every slot, sd (scaled units).

The message comes from a plaintext replay of the program on the test harness's own
inputs (tools/capture_inputs.py). Replaying the program this way reproduces each
test's reference to < 5e-15 (Harris: its 7.0e-3 polynomial-approximation floor), so
the parser, operand order and rotation direction are checked end to end.

Per-operation error variances are the standard canonical-embedding ones (Cheon,
Kim, Kim, Song 2017; Costache, Curtis, Hales, Murphy, Ogilvie, Player 2022),
instantiated for this chain: ternary secret with Var(s_i) = rho = 2/3 (Lattigo
DefaultXs), sigma = 3.2 (DefaultXe), one special prime P, one prime per digit.
  encode rounding     N/12 for a general vector, 1/12 for a scalar (a constant
                      polynomial), 0 for DaCapo's scale-up constant 1 * 2^k
  pk encryption       Lattigo encrypts over QP and divides by P (encryptor.go:271):
                      sigma^2 N (2 rho N + 1) / P^2 + rounding of c0 + c1 s
  rescale, mod-down   rounding of c0 + c1 s:  N/12 (1 + rho N)
  key switch          N^2 sigma^2 / (12 P^2) * sum_{j<=l} q_j^2 + mod-down rounding
  product             (m1 D1)^2 V2 + (m2 D2)^2 V1 + 3 V1 V2, slot by slot
Errors of distinct operands add in variance (the independence heuristic of
average-case CKKS analyses); x + x and x * x add standard deviations instead.

B = c * sd / Delta at the output, c = 6 (the 6-sigma convention Lattigo also uses
for its noise bound). It bounds honest-evaluation error only: THEMIS admits no
prover-added term, and the program's own approximation error is excluded.
"""
import argparse, json, math, re, struct, zlib
from pathlib import Path
import numpy as np

SIGMA = 3.2
RHO = 2.0 / 3.0


def load_cst(path):
    raw = open(path, "rb").read()
    n, clen = struct.unpack_from("<QQ", raw, 0)
    buf = zlib.decompress(raw[16:16 + clen])
    assert len(buf) == n
    start, count = struct.unpack_from("<qq", buf, 0)
    off, arrs = 16, {}
    for i in range(count):
        (k,) = struct.unpack_from("<q", buf, off); off += 8
        arrs[start + i] = struct.unpack_from(f"<{k}d", buf, off) if k > 0 else ()
        off += 8 * k
    return arrs


OP_RE = re.compile(r'^\s*(%\w+) = "ckks\.(\w+)"\(([^)]*)\)\s*(\{.*?\})?\s*:')


def attr(a, name):
    m = re.search(name + r' = (?:array<i64: )?(-?\d+)', a or "")
    return int(m.group(1)) if m else None


def run(mlir, cst, Q, P, N, inputs, c=6.0, out_mult=1.0, valid=None):
    text = open(mlir).read()
    consts = load_cst(cst)
    head = re.search(r"func\.func @\w+\(([^)]*)\)[^{]*attributes \{([^}]*)\}", text, re.S)
    args = re.findall(r"(%arg\d+)", head.group(1))
    fa = head.group(2)
    lv = [int(x) for x in re.search(r"arg_level = array<i64: ([\d, ]+)>", fa).group(1).split(",")]
    sc = [int(x) for x in re.search(r"arg_scale = array<i64: ([\d, ]+)>", fa).group(1).split(",")]
    n = N // 2

    V_round = N / 12.0
    V_rs = N / 12.0 * (1 + RHO * N)
    V_fresh = SIGMA ** 2 * N * (2 * RHO * N + 1) / (P * P) + V_rs + V_round

    def V_ks(l):
        return N * N * SIGMA ** 2 / (12.0 * P * P) * sum(q * q for q in Q[: l + 1]) + V_rs

    # name -> [level, Delta, m (slots), sd (slots), is_plain]
    val = {}
    for i, a in enumerate(args):
        m = np.resize(np.asarray(inputs[i], dtype=float), n)
        val[a] = [lv[i], 2.0 ** sc[i], m, np.full(n, math.sqrt(V_fresh)), False]

    st = dict(ops=0, ks=0, rescale=0)
    last = None
    for line in text.splitlines():
        mt = OP_RE.match(line)
        if not mt:
            r = re.match(r"\s*return (%\w+)", line)
            if r: last = r.group(1)
            continue
        name, op, operands, attrs = mt.groups()
        src = [o.strip() for o in operands.split(",") if o.strip()][1:]  # [0] is the destination
        st["ops"] += 1
        if op == "encode":
            idx, dp = attr(attrs, "value"), 2.0 ** attr(attrs, "scale")
            if idx == -1:
                m, Vp = np.ones(n), 0.0
            else:
                vals = consts[idx]
                m = np.resize(np.asarray(vals, dtype=float), n)
                Vp = 1 / 12.0 if len(set(vals)) == 1 else V_round
            val[name] = [attr(attrs, "level"), dp, m, np.full(n, math.sqrt(Vp)), True]
            continue
        X = [val[s] for s in src]
        same = len(src) == 2 and src[0] == src[1]
        if op in ("addcc", "addcp"):
            (l1, d1, m1, s1, _), (l2, d2, m2, s2, p2) = X
            # A plaintext operand is re-encoded at the ciphertext's live scale
            # (vm.go reencodeAt); a ciphertext operand is taken to d1.
            s2 = s2 if p2 else s2 * d1 / d2
            sd = s1 + s2 if same else np.hypot(s1, s2)
            val[name] = [min(l1, l2), d1, m1 + m2, sd, False]
        elif op == "negatec":
            l, d, m, s, _ = X[0]
            val[name] = [l, d, -m, s, False]
        elif op in ("mulcp", "mulcc"):
            (l1, d1, m1, s1, _), (l2, d2, m2, s2, _) = X
            a, b = np.abs(m1) * d1 * s2, np.abs(m2) * d2 * s1
            sd = (a + b if same else np.hypot(a, b)) + math.sqrt(3) * s1 * s2
            l = min(l1, l2)
            if op == "mulcc":
                sd = np.hypot(sd, math.sqrt(V_ks(l))); st["ks"] += 1
            val[name] = [l, d1 * d2, m1 * m2, sd, False]
        elif op == "rescalec":
            l, d, m, s, _ = X[0]
            q = Q[l]
            val[name] = [l - 1, d / q, m, np.hypot(s / q, math.sqrt(V_rs)), False]
            st["rescale"] += 1
        elif op == "modswitchc":
            l, d, m, s, _ = X[0]
            val[name] = [l - attr(attrs, "downFactor"), d, m, s, False]
        elif op == "rotatec":
            l, d, m, s, _ = X[0]
            k = attr(attrs, "offset")
            val[name] = [l, d, np.roll(m, -k), np.hypot(np.roll(s, -k), math.sqrt(V_ks(l))), False]
            st["ks"] += 1
        else:
            raise SystemExit(f"unhandled op ckks.{op}")
    l, d, m, s, _ = val[last]
    v = slice(0, valid or n)
    err = s / d * out_mult
    return dict(out=m, B=c * float(err[v].max()), B_all=c * float(err.max()),
                sd=float(err[v].max()), M=float(np.abs(m[v]).max()) * out_mult,
                level=l, log2_delta=math.log2(d), **st)


ROWS = [  # label, mlir stem, cst function, N, limbs, output multiplier, slots the test reads, measured rms
    ("2-layer NN",   "Atapoor",               "VFHENeuralNet",           2**14, 6, 1,   None, 4.3e-6),
    ("LR Inference", "zkOpenFHE",             "StandardLogRegInference", 2**14, 8, 1,   None, 1.6e-6),
    ("LR Training",  "ZHE",                   "ZHE",                     2**14, 8, 1,   None, 4.1e-6),
    ("Sobel",        "SobelFilter",           "SobelFilter",             2**14, 8, 256, 4096, 8.4),
    ("Harris",       "HarrisCornerDetection", "HarrisCornerDetection",   2**14, 8, 1,   4096, 2.7e-2),
    ("LeNet-5",      "LeNetSq8",              "LeNetSq8",                2**14, 8, 1,   10,   3.8e-4),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", help="dir holding in_<stem>.npz from tools/capture_inputs.py")
    ap.add_argument("--c", type=float, default=6.0)
    ap.add_argument("--examples", help="examples dir holding traced/ and optimized/dacapo/ "
                    "(default: the repository's examples/)")
    a = ap.parse_args()
    H = Path(__file__).resolve().parent.parent
    cat = json.load(open(H / "include/vfhe/prime_catalog.json"))
    Qall = [int(s["value"]) for s in cat["slots"] if s["role"] == "Q" and s["bit_width"] == 28]
    P0 = int(next(s["value"] for s in cat["slots"] if s["id"] == "P0_28"))
    E = Path(a.examples) if a.examples else H / "examples"
    print(f"B = {a.c:g} x per-slot error sd at the output; sigma {SIGMA}, ternary rho 2/3, P = {P0}")
    print(f"{'workload':13s} {'N':>5s} {'ops':>4s} {'KS':>4s} {'RS':>3s} {'max|out|':>9s} {'B':>9s} "
          f"{'B, all slots':>12s} {'meas. rms':>11s} {'B/rms':>6s}")
    for nm, stem, fn, N, L, om, valid, meas in ROWS:
        z = np.load(Path(a.inputs) / f"in_{stem}.npz")
        r = run(E / f"optimized/dacapo/{stem}.30.mlir", E / f"traced/_hecate_{fn}.cst",
                Qall[:L], P0, N, [z[k] for k in sorted(z.files, key=int)], a.c, om, valid)
        print(f"{nm:13s} 2^{int(math.log2(N)):<3d} {r['ops']:4d} {r['ks']:4d} {r['rescale']:3d} "
              f"{r['M']:9.3g} {r['B']:9.2e} {r['B_all']:12.2e} {meas:11.2e} {r['B']/meas:6.1f}")
