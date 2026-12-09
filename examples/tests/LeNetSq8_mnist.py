#!/usr/bin/env python
"""Encrypted LeNetSq8 inference over a range of MNIST test images.

    python3 tests/LeNetSq8_mnist.py dacapo <waterline> LATTIGO CPU <start> <end> <out.json> <mnist dir>

Run from an examples directory that holds traced/ and optimized/dacapo/ for LeNetSq8.
For every image in [start, end) it records the label, the encrypted logits, the logits
of the same PyTorch model in the clear, and the evaluation time. The records are
rewritten after each image, so an interrupted shard keeps what it finished.
reproductions/lenet_accuracy.sh runs this in shards and reproductions/lenet_score.py
turns the records into accuracy and error figures. MNIST is downloaded into
<mnist dir> if it is not there.
"""
import hecate as hc, sys, json, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
import poly
from poly.models.LeNet5 import *
from poly.MPCB import *
from torchvision import datasets

src = Path(__file__).resolve().parent
waterline = int(sys.argv[2])
start, end, out, mnist = int(sys.argv[5]), int(sys.argv[6]), sys.argv[7], sys.argv[8]

model = lenet5sq8()
model.load_state_dict(torch.load(src / "../data/leNet5sq8_square_avgpool_model", map_location="cpu"))
model = model.cpu().eval().double()
shapes = {"nt": 8192, "bb": 1, "ko": 1, "ho": 32, "wo": 32}
close = shapeClosure(**CascadeConv(shapes, model.Conv2d_1))

hc.setLibnHW(sys.argv)
hevm = hc.HEVM()
hevm.load("traced/_hecate_LeNetSq8.cst", f"optimized/dacapo/LeNetSq8.{waterline}._hecate_LeNetSq8.hevm")
d = datasets.MNIST(mnist, train=False, download=True)
rows = []
for i in range(start, end):
    # The training pipeline's input: zero-pad 28x28 to 32x32, standard-normalise.
    x = F.pad(d.data[i:i+1].double().div(255).unsqueeze(1), (2, 2, 2, 2))
    x = (x - 0.1307) / 0.3081
    ref = model(x).detach().numpy()[0]
    hevm.setInput(0, close["MPP"](x)[0])
    t = time.perf_counter(); hevm.run(); t = time.perf_counter() - t
    he = np.asarray(hevm.getOutput())[0, :10]
    rows.append(dict(i=i, y=int(d.targets[i]), he=he.tolist(), pt=ref.tolist(), t=t))
    Path(out).write_text(json.dumps(rows))
