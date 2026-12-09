#!/usr/bin/env python
"""Independent check of the LeNet MNIST accuracies.

Shares nothing with tools/train_lenet_mnist.py except the model classes: it parses the
raw IDX test files itself, does its own pad+normalise, scores every checkpoint given,
and reports per-class accuracy so a degenerate classifier would show. Also trains a
pixel-only logistic regression as a floor (MNIST linear models land near 92%).

    python tools/score_lenet_independent.py <data/MNIST/raw> ckpt.pt [ckpt.pt ...]
"""
import gzip, hashlib, importlib.util, pathlib, sys
import numpy as np, torch, torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("m", ROOT / "python/poly/poly/models/LeNet5.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ARCH = {"lenet5_silu": m.LeNet5, "lenet5sq8": m.LeNet5Sq8, "lenet5sq": m.LeNet5Sq}


def idx(path):
    raw = gzip.open(path).read() if str(path).endswith(".gz") else open(path, "rb").read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def find(raw, stem):
    for c in (raw / stem, raw / (stem + ".gz")):
        if c.exists():
            return c
    raise SystemExit(f"missing {stem} under {raw}")


def arch_of(sd, name):
    for k in ARCH:
        if name.startswith(k):
            return k
    # trained_seed1 file in examples/data: infer from shapes
    return "lenet5sq8" if sd["Conv2d_1.weight"].shape[0] == 8 else "lenet5_silu"


def main():
    raw = pathlib.Path(sys.argv[1])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xte = idx(find(raw, "t10k-images-idx3-ubyte")); yte = idx(find(raw, "t10k-labels-idx1-ubyte"))
    xtr = idx(find(raw, "train-images-idx3-ubyte")); ytr = idx(find(raw, "train-labels-idx1-ubyte"))
    assert xte.shape == (10000, 28, 28) and xtr.shape == (60000, 28, 28)
    # Train/test disjointness by exact image hash.
    h = lambda a: {hashlib.sha1(r.tobytes()).digest() for r in a}
    overlap = len(h(xte) & h(xtr))
    print(f"test 10000 images, labels/class {np.bincount(yte).tolist()}, exact train/test duplicates: {overlap}")

    def prep(a):
        x = torch.tensor(a, dtype=torch.float32).div(255).unsqueeze(1)
        x = F.pad(x, (2, 2, 2, 2))
        return ((x - 0.1307) / 0.3081).to(dev)
    X, Y = prep(xte), torch.tensor(yte.astype(np.int64), device=dev)

    for p in sys.argv[2:]:
        sd = torch.load(p, map_location="cpu")
        a = arch_of(sd, pathlib.Path(p).name)
        net = ARCH[a]().to(dev); net.load_state_dict(sd); net.eval()
        with torch.no_grad():
            pred = torch.cat([net(X[i:i + 2000]).argmax(1) for i in range(0, 10000, 2000)])
        acc = (pred == Y).float().mean().item()
        per = [round((pred[Y == c] == c).float().mean().item() * 100, 1) for c in range(10)]
        md5 = hashlib.md5(open(p, "rb").read()).hexdigest()[:10]
        print(f"{pathlib.Path(p).name:42s} {a:12s} test={acc*100:.2f}%  min-class={min(per):.1f}%  md5={md5}")

    # Floor: multinomial logistic regression on raw pixels.
    torch.manual_seed(0)
    Xtr = torch.tensor(xtr.reshape(60000, -1), dtype=torch.float32, device=dev) / 255
    Ytr = torch.tensor(ytr.astype(np.int64), device=dev)
    lin = torch.nn.Linear(784, 10).to(dev); opt = torch.optim.Adam(lin.parameters(), 1e-3)
    for ep in range(15):
        perm = torch.randperm(60000, device=dev)
        for i in range(0, 60000, 256):
            b = perm[i:i + 256]; loss = F.cross_entropy(lin(Xtr[b]), Ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (lin(torch.tensor(xte.reshape(10000, -1), dtype=torch.float32, device=dev) / 255).argmax(1)
               == torch.tensor(yte.astype(np.int64), device=dev)).float().mean().item()
    print(f"{'pixel logistic regression (floor)':42s} {'linear':12s} test={acc*100:.2f}%")


if __name__ == "__main__":
    main()
