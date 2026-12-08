"""YAML-driven training with checkpoints, resume and MLflow logging.

    python3 lab06/src/train.py
    python3 lab06/src/train.py --set train.batch_size=256 --set run_name=bs256
"""
import argparse
import json
import random
import shutil
import time

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from common import (CNN, LAB, RUNS, current_rss_mb, get_datasets, load_config,
                    make_loader, peak_rss_mb, set_seeds)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out.update(flatten(v, key + ".") if isinstance(v, dict) else {key: v})
    return out


def build_optimizer(model, t):
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"],
                               weight_decay=t["weight_decay"])
    if t["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    raise ValueError(t["optimizer"])


def build_scheduler(opt, t):
    s = t["scheduler"]
    if s == "none":
        return None
    if s == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=t["step_size"], gamma=t["gamma"])
    if s == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    if s == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=t["plateau_factor"], patience=t["plateau_patience"])
    raise ValueError(s)


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        out = model(x)
        total_loss += loss_fn(out, y).item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def run(cfg):
    t, c = cfg["train"], cfg["checkpoint"]
    set_seeds(cfg["seed"])
    train_ds, val_ds, test_ds = get_datasets(cfg)
    loader_rng = torch.Generator()
    loader_rng.manual_seed(cfg["seed"])
    train_loader = make_loader(train_ds, t["batch_size"], cfg["data"]["num_workers"],
                               shuffle=True, generator=loader_rng)
    val_loader = make_loader(val_ds, cfg["data"]["eval_batch_size"])
    test_loader = make_loader(test_ds, cfg["data"]["eval_batch_size"])

    model = CNN()
    opt = build_optimizer(model, t)
    sched = build_scheduler(opt, t)
    loss_fn = nn.CrossEntropyLoss()

    ckpt_dir = LAB / c["dir"] / cfg["run_name"]
    ckpt_path = ckpt_dir / "last.pt"
    history, start_epoch, run_id = [], 1, None
    if c["resume"]:
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if sched is not None:
            sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        loader_rng.set_state(ck["loader_rng"])
        history, start_epoch, run_id = ck["history"], ck["epoch"] + 1, ck["mlflow_run_id"]
        print(f"[{cfg['run_name']}] resumed from {ckpt_path.name} at epoch {start_epoch}")
    elif ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri((LAB / "mlruns").as_uri())
    mlflow.set_experiment(cfg["experiment"])
    if run_id is None:
        active = mlflow.start_run(run_name=cfg["run_name"])
        mlflow.log_params(flatten(cfg))
        mlflow.log_dict(cfg, "config.yaml")
    else:
        active = mlflow.start_run(run_id=run_id)

    base_rss = current_rss_mb()
    accum, n_batches = t["accum_steps"], len(train_loader)
    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum, n_seen = 0.0, 0
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(train_loader):
            loss = loss_fn(model(x), y)
            (loss / accum).backward()                 # gradients add up over micro-batches
            if (i + 1) % accum == 0 or i + 1 == n_batches:
                opt.step()
                opt.zero_grad(set_to_none=True)
            loss_sum += loss.item() * len(y)
            n_seen += len(y)
        train_s = time.perf_counter() - t0

        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        lr = opt.param_groups[0]["lr"]
        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sched.step(val_loss)
        elif sched is not None:
            sched.step()

        row = {"epoch": epoch, "train_loss": loss_sum / n_seen, "val_loss": val_loss,
               "val_acc": val_acc, "lr": lr, "train_time_s": train_s,
               "samples_per_s": n_seen / train_s}
        history.append(row)
        mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        print(f"[{cfg['run_name']}] epoch {epoch} | train loss {row['train_loss']:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_acc:.4f} | lr {lr:.2e} | "
              f"{row['samples_per_s']:.0f} samples/s")

        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict() if sched is not None else None,
                    "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                    "python_rng": random.getstate(), "loader_rng": loader_rng.get_state(),
                    "history": history, "mlflow_run_id": active.info.run_id}, ckpt_path)

        if c["stop_after_epoch"] is not None and epoch == c["stop_after_epoch"]:
            print(f"[{cfg['run_name']}] simulated interruption after epoch {epoch}")
            mlflow.end_run(status="KILLED")
            return {"run_name": cfg["run_name"], "interrupted_after": epoch, "history": history}

    test_loss, test_acc = evaluate(model, test_loader, loss_fn)
    hist = pd.DataFrame(history)
    summary = {
        "run_name": cfg["run_name"], "batch_size": t["batch_size"],
        "accum_steps": accum, "optimizer": t["optimizer"], "scheduler": t["scheduler"],
        "num_workers": cfg["data"]["num_workers"], "epochs": t["epochs"],
        "final_val_acc": round(history[-1]["val_acc"], 4),
        "best_val_acc": round(hist["val_acc"].max(), 4),
        "test_acc": round(test_acc, 4), "test_loss": round(test_loss, 4),
        "mean_samples_per_s": round(hist["samples_per_s"].mean(), 1),
        "total_train_time_s": round(hist["train_time_s"].sum(), 1),
        "baseline_rss_mb": round(base_rss, 1), "peak_rss_mb": round(peak_rss_mb(), 1),
        "mlflow_run_id": active.info.run_id,
    }
    mlflow.log_metrics({"test_acc": test_acc, "test_loss": test_loss,
                        "peak_rss_mb": summary["peak_rss_mb"]})
    hist_path = RUNS / f"{cfg['run_name']}_history.csv"
    hist.to_csv(hist_path, index=False)
    torch.save(model.state_dict(), ckpt_dir / "model.pt")
    mlflow.log_artifact(str(hist_path))
    mlflow.log_artifact(str(ckpt_dir / "model.pt"))
    mlflow.end_run()
    (RUNS / f"{cfg['run_name']}.json").write_text(json.dumps(summary, indent=2))
    print(f"[{cfg['run_name']}] TEST ACC {test_acc:.4f} | "
          f"{summary['mean_samples_per_s']:.0f} samples/s | peak RSS {summary['peak_rss_mb']} MB")
    summary["history"] = history
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    run(load_config(args.config, args.set))
