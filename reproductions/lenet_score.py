#!/usr/bin/env python3
# Accuracy and error of encrypted LeNet-5 inference, from the records that
# examples/tests/LeNetSq8_mnist.py writes.
#
#   python3 reproductions/lenet_score.py '<dir>/s*.json'
#
# Prints the plaintext and encrypted test accuracy, how often the two predictions agree,
# and the error of the encrypted logits against the plaintext ones ("rms overall" is the
# figure in the LeNet-5 row of the precision table).
import glob, json, sys
import numpy as np

rows = {r["i"]: r for f in glob.glob(sys.argv[1]) for r in json.load(open(f))}
rows = [rows[i] for i in sorted(rows)]
if not rows:
    sys.exit(f"no records match {sys.argv[1]}")
y = np.array([r["y"] for r in rows])
he = np.array([r["he"] for r in rows])
pt = np.array([r["pt"] for r in rows])
t = np.array([r["t"] for r in rows])
err = he - pt
top2 = np.sort(pt, 1)[:, -2:]
margin = top2[:, 1] - top2[:, 0]
print("images %d" % len(y))
print("plaintext acc %.4f  encrypted acc %.4f  agreement %.4f  disagree %d" % (
    (pt.argmax(1) == y).mean(), (he.argmax(1) == y).mean(),
    (he.argmax(1) == pt.argmax(1)).mean(), (he.argmax(1) != pt.argmax(1)).sum()))
print("rms(per-image, mean) %.3e  rms overall %.3e  max abs err %.3e  p99.9 %.3e" % (
    np.sqrt((err ** 2).sum(1) / 10).mean(), np.sqrt((err ** 2).mean()),
    abs(err).max(), np.quantile(abs(err), .999)))
print("max |logit| %.1f  median margin %.2f  min margin %.4f" % (abs(pt).max(), np.median(margin), margin.min()))
print("time per image mean %.2f s" % t.mean())
