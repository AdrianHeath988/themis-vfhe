#!/usr/bin/env python
"""Train the LeNet variants on MNIST and report test accuracy (Review B, USENIX Sec '27).

Writes <out>/<arch>_seed<k>.pt (state dict, same layout as examples/data/*_model) and
<out>/summary.json. Never touches examples/data: the lenet5sq8 weights there are this
script's seed-1 checkpoint.

Checkpoints are chosen on a 5,000-image validation split carved from the training set,
and the test set is read once per seed, after selection. Input is the HE harness's
1x32x32 shape: MNIST zero-padded by 2, standard-normalised.
"""
import argparse, importlib.util, json, pathlib, time
import torch, torch.nn.functional as F
from torchvision import datasets

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("lenet_models", ROOT / "python/poly/poly/models/LeNet5.py")
models = importlib.util.module_from_spec(spec); spec.loader.exec_module(models)
ARCHS = {"lenet5sq8": models.lenet5sq8, "lenet5sq": models.lenet5sq, "lenet5_silu": models.lenet5}
MEAN, STD = 0.1307, 0.3081


def load(root, train, dev):
    d = datasets.MNIST(root, train=train, download=True)
    x = F.pad(d.data.float().div(255).unsqueeze(1), (2, 2, 2, 2))
    return ((x - MEAN) / STD).to(dev), d.targets.to(dev)


@torch.no_grad()
def accuracy(m, x, y):
    m.eval()
    return sum((m(x[i:i + 2048]).argmax(1) == y[i:i + 2048]).sum().item() for i in range(0, len(x), 2048)) / len(x)


def train(arch, seed, data, a, dev):
    xtr, ytr, xva, yva, xte, yte = data
    torch.manual_seed(seed)
    m = ARCHS[arch]().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * (len(xtr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    best, best_sd, best_ep = -1.0, None, -1
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(len(xtr) // a.batch):
            b = perm[i * a.batch:(i + 1) * a.batch]
            loss = F.cross_entropy(m(xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward()
            # x^2 activations make the gradient scale with the input; clip so one batch can't diverge.
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step(); sched.step()
        va = accuracy(m, xva, yva)
        if va > best:
            best, best_ep = va, ep
            best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_sd)
    test = accuracy(m, xte, yte)
    torch.save(best_sd, a.out / f"{arch}_seed{seed}.pt")
    return dict(arch=arch, seed=seed, val=best, best_epoch=best_ep, test=test,
                params=sum(p.numel() for p in m.parameters()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "results/lenet_accuracy")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed0", type=int, default=0, help="first seed (rerun with fresh seeds)")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = load(a.out / "data", True, dev); xte, yte = load(a.out / "data", False, dev)
    split = torch.randperm(len(x), generator=torch.Generator().manual_seed(1234)).to(dev)
    va, tr = split[:5000], split[5000:]
    data = (x[tr], y[tr], x[va], y[va], xte, yte)
    rows = []
    for arch in ARCHS:
        for s in range(a.seed0, a.seed0 + a.seeds):
            t = time.time(); r = train(arch, s, data, a, dev); r["secs"] = round(time.time() - t, 1); rows.append(r)
            print(json.dumps(r), flush=True)
            (a.out / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
