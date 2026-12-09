#!/usr/bin/env python
# PROBE: conv+bn only, returned as the raw packed tensor. Compared slot-wise
# against OutPack(torch conv+bn) to test one MPCB stage in isolation.
import torch
import numpy as np
import poly
from poly.models.LeNet5 import *
from poly.MPCB import *
from poly.Func import *
import os


def getModel():
    from pathlib import Path
    source_dir = Path(__file__).resolve().parent
    model = torch.nn.DataParallel(lenet5sq8())
    model.module.load_state_dict(torch.load(
        str(source_dir) + "/../data/leNet5sq8_square_avgpool_model",
        map_location=torch.device('cpu')))
    return model.eval()


STAGE = os.environ.get("PROBE_STAGE", "conv")   # conv | pool


@hc.func("c")
def LeNetProbe(ctxt):
    model = getModel().type(torch.double).cpu()
    for p in model.parameters():
        p.requires_grad = False
    input_var = np.empty((1), dtype=object)
    input_var[0] = ctxt

    initial_shapes = {"nt": 2**13, "bb": 1, "ko": 1, "ho": 32, "wo": 32}

    conv_1_shapes = CascadeConv(initial_shapes, model.module.Conv2d_1)
    close = shapeClosure(**conv_1_shapes)
    out = HE_ConvBN(close, input_var, model.module.Conv2d_1, model.module.bn_1)

    if STAGE == "pool":
        avgpool_1_shapes = CascadeMax(conv_1_shapes, model.module.avgpool_1)
        close = shapeClosure(**avgpool_1_shapes)
        out = HE_Avg(close, out)

    return out


modName = hc.save("traced", "traced")
print(modName)
