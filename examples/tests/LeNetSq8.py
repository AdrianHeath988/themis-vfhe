import hecate as hc
import sys
import poly
from poly.models.LeNet5 import *
from poly.MPCB import *

import torch
import numpy as np
from random import *
from pathlib import Path

seed(100)
torch.manual_seed(100)
source_path = Path(__file__).resolve()
source_dir = source_path.parent

STEM = Path(__file__).stem
MODEL = {
    "LeNetSq":     ("leNet5sq_square_avgpool_model",     lambda: lenet5sq()),
    "LeNetSq8":    ("leNet5sq8_square_avgpool_model",    lambda: lenet5sq8()),
    "LeNetSqFull": ("leNet5sqfull_square_avgpool_model", lambda: lenet5sqfull()),
}[STEM]


def getModel():
    model = torch.nn.DataParallel(MODEL[1]())
    model_dict = torch.load(str(source_dir) + "/../data/" + MODEL[0],
                            map_location=torch.device('cpu'))
    model.module.load_state_dict(model_dict)
    return model.eval().type(torch.double)


model = getModel()


def initial_shapes():
    import json
    config_name = f"profiled_{sys.argv[3]}_{sys.argv[4]}.json"
    with open(str(source_dir) + "/../../" + config_name) as f:
        config = json.load(f)
    return {
        "nt": config['polynomialDegree'] >> 1,
        # MUST match the benchmark. bb != 1 is only correct for a linear network.
        "bb": 1,
        "ko": 1,
        "ho": 32,
        "wo": 32,
    }


def preprocess(x):
    conv1_shapes = CascadeConv(initial_shapes(), model.module.Conv2d_1)
    close = shapeClosure(**conv1_shapes)
    return close["MPP"](x)[0]


def process(x):
    # model.module, not the DataParallel wrapper: the wrapper insists on cuda:0
    # whenever a GPU is visible, and the reference is computed on CPU.
    return model.module(x).cpu().detach().numpy()[0]


def postprocess(res, torch_res):
    n = int(np.prod(torch_res.shape))
    # scale = 1.0 in the benchmark's linear layers and bb = 1, so no rescaling here.
    return res[0, :n].reshape(torch_res.shape)


if __name__ == "__main__":
    import time

    a_compile_type = sys.argv[1]
    a_compile_opt = int(sys.argv[2])
    hc.setLibnHW(sys.argv)

    hevm = hc.HEVM()
    hevm.load(f"traced/_hecate_{STEM}.cst",
              f"optimized/{a_compile_type}/{STEM}.{a_compile_opt}._hecate_{STEM}.hevm")

    # MNIST-shaped input: 1 x 32 x 32, standard-normalised. No dataset download --
    # rms compares the HE evaluation against torch on the SAME tensor, so the input
    # distribution only has to be representative, not a real digit.
    input_var = torch.randn(1, 1, 32, 32, dtype=torch.double)

    reference = process(input_var)
    [hevm.setInput(i, dat) for i, dat in enumerate([preprocess(input_var)])]
    timer = time.perf_counter_ns()
    hevm.run()
    timer = time.perf_counter_ns() - timer
    res = postprocess(hevm.getOutput(), reference)
    # Pin the client's own inputs and the returned outputs into the expectation
    # manifest (see Atapoor.py). Without it `verify` reports them UNPINNED and
    # rejects. No-op when HECATE_EXPECT_OUT is unset.
    hevm.pinInputsOutputs()

    err = res - reference
    rms = np.sqrt(np.sum(err * err) / res.shape[-1])
    print("  he   :", np.array2string(res, precision=5, max_line_width=200))
    print("  torch:", np.array2string(reference, precision=5, max_line_width=200))
    print("  ratio:", np.array2string(res / reference, precision=5, max_line_width=200))
    hevm.printer(timer / pow(10, 9), rms)
