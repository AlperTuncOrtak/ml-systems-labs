import os
import gzip
import io
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, RandomSampler, Subset, random_split
from torchvision import datasets, transforms

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
RESULTS = LAB / "results"
MODELS = LAB / "models"            # git-ignored
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
QUICK = os.environ.get("LAB07_QUICK") == "1"   # tiny smoke test, not for real results
CFG = yaml.safe_load((LAB / "config.yaml").read_text())
TRAIN_THREADS = os.cpu_count() or 1


def set_seeds(seed=CFG["seed"]):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if CFG["device"] == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(CFG["device"])


# ---------------- data ----------------
TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])


def get_loaders():
    root = REPO / CFG["data"]["root"]
    full = datasets.FashionMNIST(root=root, train=True, download=True, transform=TRANSFORM)
    test = datasets.FashionMNIST(root=root, train=False, download=True, transform=TRANSFORM)
    n_val = CFG["data"]["val_size"]
    train, val = random_split(full, [len(full) - n_val, n_val],
                              generator=torch.Generator().manual_seed(CFG["seed"]))
    if QUICK:
        train, val, test = Subset(train, range(2048)), Subset(val, range(512)), Subset(test, range(1024))
    bs, nw = CFG["data"]["batch_size"], CFG["data"]["num_workers"]
    g = torch.Generator().manual_seed(CFG["seed"])
    train_loader = DataLoader(train, batch_size=bs, sampler=RandomSampler(train, generator=g),
                              num_workers=nw, persistent_workers=nw > 0)
    val_loader = DataLoader(val, batch_size=1024)
    test_loader = DataLoader(test, batch_size=1024)
    return train_loader, val_loader, test_loader


# ---------------- model ----------------
class CNN(nn.Module):
    """3 conv layers (3x3, padding 1, two 2x2 max-pools) + 2 linear layers.
    channels=(32, 64, 128), hidden=144 -> 997,434 parameters (teacher / baseline)
    channels=(16, 32, 32),  hidden=56  -> 102,482 parameters (student)"""

    def __init__(self, channels=(32, 64, 128), hidden=144):
        super().__init__()
        c1, c2, c3 = channels
        self.channels, self.hidden = tuple(channels), hidden
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def weight_layers(model):
    return [model.conv1, model.conv2, model.conv3, model.fc1, model.fc2]


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero(model):
    return sum(int((p != 0).sum()) for p in model.parameters())


def flops(model):
    """Dense FLOPs per image (2 x multiply-adds), as in Lab 3."""
    c1, c2, c3 = model.channels
    h = model.hidden
    return 2 * (28 * 28 * 9 * 1 * c1 + 28 * 28 * 9 * c1 * c2 + 14 * 14 * 9 * c2 * c3
                + c3 * 49 * h + h * 10)


def effective_flops(model):
    """FLOPs that touch a non-zero weight: each weight is used 28x28, 28x28, 14x14, 1, 1 times."""
    uses = [28 * 28, 28 * 28, 14 * 14, 1, 1]
    return 2 * sum(int((m.weight != 0).sum()) * u for m, u in zip(weight_layers(model), uses))


def sparsity(model):
    w = [m.weight for m in weight_layers(model)]
    return sum(int((x == 0).sum()) for x in w) / sum(x.numel() for x in w)


def layer_sparsity(model):
    return {n: round(float((m.weight == 0).float().mean()), 4)
            for n, m in zip(["conv1", "conv2", "conv3", "fc1", "fc2"], weight_layers(model))}


# ---------------- training ----------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n


def train(model, loaders, epochs, lr, device, tag, teacher=None, T=4.0, alpha=0.5):
    """Adam + cross-entropy; with a teacher, the distillation loss
    alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T)."""
    torch.set_num_threads(TRAIN_THREADS)
    train_loader, val_loader, _ = loaders
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(1, (1 if QUICK else epochs) + 1):
        model.train()
        t0, loss_sum, n = time.perf_counter(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = F.cross_entropy(out, y)
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(x)
                kd = F.kl_div(F.log_softmax(out / T, dim=1), F.softmax(t_out / T, dim=1),
                              reduction="batchmean")
                loss = alpha * loss + (1 - alpha) * T * T * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        val_acc = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "val_acc": val_acc,
                        "epoch_s": time.perf_counter() - t0})
        print(f"[{tag}] epoch {epoch} | loss {loss_sum / n:.4f} | val acc {val_acc:.4f} | "
              f"{time.perf_counter() - t0:.1f} s")
    return history


# ---------------- deployment metrics (CPU) ----------------
@torch.inference_mode()
def latency_ms(model, batch, repeats):
    torch.set_num_threads(CFG["latency"]["threads"])
    model = model.to("cpu").eval()
    x = torch.randn(batch, 1, 28, 28)
    for _ in range(5):
        model(x)
    times = []
    for _ in range(5 if QUICK else repeats):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(TRAIN_THREADS)
    return statistics.median(times)


def dense_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def csr_bytes(model):
    """Weights stored in CSR (int32 indices, float32 values); biases stay dense."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith("weight"):
            csr = v.reshape(v.shape[0], -1).to_sparse_csr()
            sd[k] = {"shape": list(v.shape), "crow": csr.crow_indices().int(),
                     "col": csr.col_indices().int(), "values": csr.values()}
        else:
            sd[k] = v
    buf = io.BytesIO()
    torch.save(sd, buf)
    return len(buf.getvalue())


def model_metrics(model, test_acc):
    dense = dense_bytes(model)
    lat1 = latency_ms(model, 1, CFG["latency"]["repeats_b1"])
    lat128 = latency_ms(model, 128, CFG["latency"]["repeats_b128"])
    return {
        "test_acc": round(test_acc, 4),
        "params": count_params(model), "nonzero_params": count_nonzero(model),
        "sparsity": round(sparsity(model), 4),
        "size_dense_kb": round(len(dense) / 1024, 1),
        "size_csr_kb": round(csr_bytes(model) / 1024, 1),
        "size_gzip_kb": round(len(gzip.compress(dense)) / 1024, 1),
        "mflops_dense": round(flops(model) / 1e6, 2),
        "mflops_nonzero": round(effective_flops(model) / 1e6, 2),
        "latency_b1_ms": round(lat1, 4),
        "latency_b128_per_image_ms": round(lat128 / 128, 4),
        "energy_mj_per_image": round(lat128 / 128 * CFG["energy"]["assumed_cpu_watts"], 4),
    }


def save_metrics(name, metrics):
    path = RESULTS / "models.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = metrics
    path.write_text(json.dumps(data, indent=2))


def save_model(model, name):
    torch.save({"channels": model.channels, "hidden": model.hidden,
                "state_dict": model.to("cpu").state_dict()}, MODELS / f"{name}.pt")


def load_model(name):
    ck = torch.load(MODELS / f"{name}.pt", weights_only=False)
    model = CNN(ck["channels"], ck["hidden"])
    model.load_state_dict(ck["state_dict"])
    return model
