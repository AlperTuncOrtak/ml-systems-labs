"""Step 2: profile one training epoch and split its time into data loading,
forward pass, backward pass and optimizer step."""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from common import CNN, RESULTS, get_datasets, load_config, make_loader, set_seeds
from train import build_optimizer

PHASES = ["data_loading", "forward", "backward", "optimizer_step"]
CHUNK = 50   # profiler results are collected every 50 steps, so memory stays small


class Collector:
    """Sums profiler results over the chunks of one epoch."""

    def __init__(self):
        self.phase = dict.fromkeys(PHASES, 0.0)
        self.ops = {}

    def __call__(self, prof):
        for e in prof.key_averages():
            if e.key in PHASES:
                self.phase[e.key] += e.cpu_time_total / 1e6
            else:
                n, t = self.ops.get(e.key, (0, 0.0))
                self.ops[e.key] = (n + e.count, t + e.self_cpu_time_total / 1e6)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    cfg = load_config(overrides=ap.parse_args().set)
    set_seeds(cfg["seed"])
    train_ds, _, _ = get_datasets(cfg)
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    loader = make_loader(train_ds, cfg["train"]["batch_size"], cfg["data"]["num_workers"],
                         shuffle=True, generator=g)
    model = CNN().train()
    opt = build_optimizer(model, cfg["train"])
    loss_fn = nn.CrossEntropyLoss()

    wall = dict.fromkeys(PHASES, 0.0)
    epoch_t0 = time.perf_counter()
    collector = Collector()
    with profile(activities=[ProfilerActivity.CPU],
                 schedule=schedule(wait=0, warmup=0, active=CHUNK),
                 on_trace_ready=collector) as prof:
        it = iter(loader)
        while True:
            t0 = time.perf_counter()
            with record_function("data_loading"):
                batch = next(it, None)
            t1 = time.perf_counter()
            if batch is None:
                break
            x, y = batch
            with record_function("forward"):
                loss = loss_fn(model(x), y)
            t2 = time.perf_counter()
            with record_function("backward"):
                loss.backward()
            t3 = time.perf_counter()
            with record_function("optimizer_step"):
                opt.step()
                opt.zero_grad(set_to_none=True)
            t4 = time.perf_counter()
            for p, dt in zip(PHASES, [t1 - t0, t2 - t1, t3 - t2, t4 - t3]):
                wall[p] += dt
            prof.step()
    epoch_s = time.perf_counter() - epoch_t0

    events = collector.phase
    total_prof, total_wall = sum(events.values()), sum(wall.values())
    table = pd.DataFrame({
        "phase": PHASES,
        "profiler_cpu_s": [round(events.get(p, 0.0), 3) for p in PHASES],
        "profiler_share_pct": [round(100 * events.get(p, 0.0) / total_prof, 1) for p in PHASES],
        "wall_clock_s": [round(wall[p], 3) for p in PHASES],
        "wall_share_pct": [round(100 * wall[p] / total_wall, 1) for p in PHASES],
    })
    table.to_csv(RESULTS / "profile_breakdown.csv", index=False)
    top = (pd.DataFrame([(k, n, t) for k, (n, t) in collector.ops.items()],
                        columns=["operator", "calls", "self_cpu_s"])
           .sort_values("self_cpu_s", ascending=False).head(15).round(3))
    top.to_csv(RESULTS / "profile_top_ops.csv", index=False)
    print(f"batch {cfg['train']['batch_size']}, num_workers {cfg['data']['num_workers']}, "
          f"{len(loader)} batches, epoch wall time with profiler {epoch_s:.2f} s")
    print(table.to_string(index=False))
    print("\nTop operators by self CPU time:\n" + top.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(table["phase"][::-1], table["wall_share_pct"][::-1], color="C0")
    for i, v in enumerate(table["wall_share_pct"][::-1]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center")
    ax.set_xlabel("Share of one training epoch (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Where one training epoch spends its time")
    fig.tight_layout()
    fig.savefig(RESULTS / "profile_breakdown.png", dpi=150)
