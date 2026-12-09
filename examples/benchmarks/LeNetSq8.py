#!/usr/bin/env python
#
# One-conv LeNet, square activation, linear classifier -- sized for 8 limbs.
#
# The SiLU LeNet (Lenet5.py) has multiplicative depth 44 -- 32 of it in four
# degree-16 BSGS polynomials -- so it is a bootstrapping circuit and cannot be
# compiled leveled at any chain N=2^14 can hold. This variant keeps the trunk
# and pays 1 level per activation instead of 8.
#
#   conv+bn (2) -> x^2 (1) -> avgpool (1)
#   linear 2048->10 (2)                     = depth 6, i.e. 7 limbs.
#
# Weights (data/leNet5sq8_square_avgpool_model) are trained on MNIST: the seed-1
# checkpoint of tools/train_lenet_mnist.py, 98.42% test accuracy.
#
# Rotations go through the binary generating set (HECATE_ROT_BINARY, see poly/MPCB.py):
# 13 rotation offsets instead of 48, so the rotate-key store fits on one 14 TB disk
# (602 -> 260 rotate keys). Must be set before poly.MPCB is imported; an explicit
# value in the environment wins.

import os
os.environ.setdefault("HECATE_ROT_BINARY", str(2**13))  # = slot count at N=2^14

import torch
import numpy as np
import poly
from poly.models.LeNet5 import *
from poly.MPCB import *
from poly.Func import *


def getModel():
    from pathlib import Path
    source_dir = Path(__file__).resolve().parent
    model = torch.nn.DataParallel(lenet5sq8())
    model_dict = torch.load(str(source_dir) + "/../data/leNet5sq8_square_avgpool_model",
                            map_location=torch.device('cpu'))
    model.module.load_state_dict(model_dict)
    return model.eval()


@hc.func("c")
def LeNetSq8(ctxt):

    model = getModel().type(torch.double).cpu()
    for p in model.parameters():
        p.requires_grad = False
    input_var = np.empty((1), dtype=object)
    input_var[0] = ctxt

    def act(x):
        return x * x

    initial_shapes = {
        # nt is the SLOT count, i.e. polynomialDegree >> 1. At N = 2^14 that is
        # 8192 -- the tests/ harness reads it from the profile, and a benchmark
        # that hardcodes 2**15 is packing for N = 2^16.
        "nt": 2**13,
        # bb = 1, NOT AlexNet's 32. MultParPack packs the input as x/bb and every
        # conv adds its BN constant as H/bb, so a bb != 1 pipeline is only correct
        # while the network stays LINEAR: the first x^2 squares the input term to
        # x^2/bb^2 while the next conv still adds H/bb, and the two no longer share
        # a scale. Square activations therefore require bb = 1 (and scale = 1.0 on
        # the linear layers, which divide the bias by the same factor).
        "bb": 1,
        "ko": 1,
        "ho": 32,
        "wo": 32
    }

    print("Conv_1_BN")
    conv_1_shapes = CascadeConv(initial_shapes, model.module.Conv2d_1)
    close = shapeClosure(**conv_1_shapes)
    out = HE_ConvBN(close, input_var, model.module.Conv2d_1, model.module.bn_1)
    out = act(out)
    block_in = conv_1_shapes

    print("avgpool_1")
    avgpool_1_shapes = CascadeMax(block_in, model.module.avgpool_1)
    close = shapeClosure(**avgpool_1_shapes)
    out = HE_Avg(close, out)
    block_in = avgpool_1_shapes

    print("fc_1")
    out = HE_ReshapeLinear(close["OP"], out, model.module.fc_1,
                           initial_shapes["nt"], scale=1.0, reshape=block_in)

    return out


modName = hc.save("traced", "traced")
print(modName)
