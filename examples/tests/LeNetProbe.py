import hecate as hc
import sys, os, json, time
import poly
from poly.models.LeNet5 import *
from poly.MPCB import *
import torch
import numpy as np
from pathlib import Path

torch.manual_seed(100)
source_dir = Path(__file__).resolve().parent
STEM = "LeNetProbe"
STAGE = os.environ.get("PROBE_STAGE", "conv")

model = torch.nn.DataParallel(lenet5sq8())
model.module.load_state_dict(torch.load(str(source_dir) + "/../data/leNet5sq8_square_avgpool_model",
                                        map_location=torch.device('cpu')))
model = model.eval().type(torch.double)


def shapes():
    cfg = json.load(open(str(source_dir) + f"/../../profiled_{sys.argv[3]}_{sys.argv[4]}.json"))
    return {"nt": cfg['polynomialDegree'] >> 1, "bb": 1, "ko": 1, "ho": 32, "wo": 32}


if __name__ == "__main__":
    hc.setLibnHW(sys.argv)
    conv_1_shapes = CascadeConv(shapes(), model.module.Conv2d_1)
    close_conv = shapeClosure(**conv_1_shapes)

    x = torch.randn(1, 1, 32, 32, dtype=torch.double)
    m = model.module
    fmap = m.bn_1(m.Conv2d_1(x))
    out_shapes = conv_1_shapes
    if STAGE == "pool":
        fmap = m.avgpool_1(fmap)
        out_shapes = CascadeMax(conv_1_shapes, m.avgpool_1)
    close_out = shapeClosure(**out_shapes)

    hevm = hc.HEVM()
    hevm.load(f"traced/_hecate_{STEM}.cst",
              f"optimized/{sys.argv[1]}/{STEM}.{sys.argv[2]}._hecate_{STEM}.hevm")
    hevm.setInput(0, close_conv["MPP"](x)[0])
    hevm.run()
    res = hevm.getOutput()[0]

    ref = np.asarray(close_out["OP"](fmap.detach())[0], dtype=np.float64)
    n = min(len(ref), len(res))
    err = res[:n] - ref[:n]
    nz = np.abs(ref[:n]) > 1e-12
    print(f"  stage={STAGE}  slots compared={n}  nonzero ref slots={int(nz.sum())}")
    print(f"  max|err| over ALL slots      : {np.abs(err).max():.3e}")
    print(f"  max|err| over NONZERO ref    : {np.abs(err[nz]).max():.3e}")
    print(f"  rms over all slots           : {np.sqrt((err*err).mean()):.3e}")
    bad = np.argsort(-np.abs(err))[:5]
    for b in bad:
        print(f"    slot {b:>6}: he={res[b]: .6f}  ref={ref[b]: .6f}")
