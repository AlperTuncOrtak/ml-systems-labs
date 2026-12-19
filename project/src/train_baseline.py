"""Train the float32 project baseline and write project/metrics.json.

    python3 project/src/data_pipeline.py
    python3 project/src/train_baseline.py
"""
import json
import os
import random
import statistics
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from data_pipeline import CFG, CLASSES, PROJECT, RESULTS, get_loaders
from model import FLOPS, ProjectCNN

QUICK = os.environ.get("LAB07_QUICK") == "1"


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(preds).numpy(), torch.cat(ys).numpy()


@torch.inference_mode()
def cpu_latency(model, runs):
    torch.set_num_threads(CFG["latency"]["threads"])
    model = model.to("cpu").eval()
    x = torch.randn(1, 1, 28, 28)
    for _ in range(20):
        model(x)
    t = []
    for _ in range(50 if QUICK else runs):
        t0 = time.perf_counter()
        model(x)
        t.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(os.cpu_count() or 1)
    return statistics.median(t), float(np.percentile(t, 95))


if __name__ == "__main__":
    set_seeds(CFG["seed"])
    device = torch.device("mps" if CFG["device"] == "auto" and torch.backends.mps.is_available()
                          else "cpu" if CFG["device"] == "auto" else CFG["device"])
    train_loader, val_loader, test_loader = get_loaders()
    model = ProjectCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    epochs = 1 if QUICK else CFG["train"]["epochs"]
    opt = torch.optim.Adam(model.parameters(), lr=CFG["train"]["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"device {device} | parameters {n_params:,} | MFLOPs {FLOPS / 1e6:.1f}")

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, loss_sum, n = time.perf_counter(), 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            if QUICK and i == 20:
                break
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        sched.step()
        p, y = predict(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "val_acc": float((p == y).mean()),
                        "epoch_s": time.perf_counter() - t0})
        print(f"epoch {epoch} | loss {loss_sum / n:.4f} | val acc {history[-1]['val_acc']:.4f} | "
              f"{history[-1]['epoch_s']:.1f} s")

    p, y = predict(model, test_loader, device)
    model_path = PROJECT / "models" / "baseline_fp32.pt"
    model_path.parent.mkdir(exist_ok=True)
    torch.save(model.to("cpu").state_dict(), model_path)
    size_mb = model_path.stat().st_size / 1e6
    lat_med, lat_p95 = cpu_latency(model, CFG["latency"]["runs"])
    cm = confusion_matrix(y, p)
    per_class = {c: round(float(cm[i, i] / cm[i].sum()), 4) for i, c in enumerate(CLASSES)}
    acc = float((p == y).mean())
    t = CFG["targets"]
    metrics = {
        "model": "ProjectCNN float32 baseline",
        "params": n_params, "mflops_per_image": round(FLOPS / 1e6, 2),
        "test_acc": round(acc, 4), "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
        "per_class_acc": per_class,
        "size_mb": round(size_mb, 3),
        "latency_b1_ms_median": round(lat_med, 4), "latency_b1_ms_p95": round(lat_p95, 4),
        "latency_setup": f"CPU, {CFG['latency']['threads']} thread, batch 1, {CFG['latency']['runs']} runs",
        "training": {"device": str(device), "epochs": epochs, "optimizer": "Adam",
                     "lr": CFG["train"]["lr"], "scheduler": "cosine",
                     "time_s": round(sum(h["epoch_s"] for h in history), 1)},
        "targets_met": {"test_acc >= 0.92": acc >= t["test_acc_min"],
                        "size <= 5 MB": size_mb <= t["size_mb_max"],
                        "latency p95 <= 50 ms": lat_p95 <= t["latency_ms_max"]},
    }
    (PROJECT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(history).to_csv(RESULTS / "baseline_history.csv", index=False)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(RESULTS / "confusion_matrix.csv")
    print(json.dumps(metrics, indent=2))
