"""Step 3: vary DataLoader num_workers and find the bottleneck.

For each worker count we time one data-only pass (just reading batches) and one
full training epoch. A third number, the model's pure compute time, comes from
training on batches already held in memory, so no data loading is involved."""
import argparse
import gc
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from common import CNN, RESULTS, get_datasets, load_config, make_loader, set_seeds
from train import build_optimizer

WORKERS = [0, 1, 2, 4, 8]


def train_epoch(model, opt, loss_fn, batches):
    t0 = time.perf_counter()
    n = 0
    for x, y in batches:
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n += len(y)
    return n, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    cfg = load_config(overrides=ap.parse_args().set)
    set_seeds(cfg["seed"])
    train_ds, _, _ = get_datasets(cfg)
    bs = cfg["train"]["batch_size"]
    model = CNN()
    opt = build_optimizer(model, cfg["train"])
    loss_fn = nn.CrossEntropyLoss()

    # model compute only: batches pre-loaded into memory
    cached = list(make_loader(train_ds, bs, 0))
    train_epoch(model, opt, loss_fn, cached[:20])          # warm-up
    n, compute_s = train_epoch(model, opt, loss_fn, cached)
    del cached
    compute_rate = n / compute_s
    print(f"model compute only: {compute_s:.2f} s per epoch, {compute_rate:.0f} samples/s")

    rows = []
    for nw in WORKERS:
        g = torch.Generator()
        g.manual_seed(cfg["seed"])
        loader = make_loader(train_ds, bs, nw, shuffle=True, generator=g)
        t0 = time.perf_counter()
        first = None
        n_data = 0
        for x, y in loader:                                  # data only
            first = first or time.perf_counter() - t0
            n_data += len(y)
        data_s = time.perf_counter() - t0
        n_train, train_s = train_epoch(model, opt, loss_fn, loader)   # workers already started
        rows.append({
            "num_workers": nw, "first_batch_s": round(first, 3),
            "data_only_s": round(data_s, 2), "data_only_samples_per_s": round(n_data / data_s),
            "train_epoch_s": round(train_s, 2), "train_samples_per_s": round(n_train / train_s),
            "compute_only_s": round(compute_s, 2),
            "bottleneck": "data loading" if (data_s - first) > compute_s else "model compute",
        })
        print(rows[-1])
        del loader
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "workers_study.csv", index=False)
    print("\n" + df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(df["num_workers"], df["data_only_samples_per_s"], "o-", label="data loading only")
    ax.plot(df["num_workers"], df["train_samples_per_s"], "s-", label="full training epoch")
    ax.axhline(compute_rate, color="gray", ls="--", label="model compute only (upper bound)")
    ax.set_xticks(WORKERS)
    ax.set_xlabel("DataLoader num_workers")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title(f"Effect of num_workers (batch {bs}, 1 compute thread)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "workers_study.png", dpi=150)
