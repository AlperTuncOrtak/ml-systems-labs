"""Step 6: emulate batch 256 with batch 64 and 4 accumulation steps."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from common import CNN, RESULTS, get_datasets, load_config, set_seeds
from train import build_optimizer, run


def one_step_check(cfg):
    """One optimizer step on the same 256 samples: batch 256 vs 4 x 64 accumulated."""
    train_ds, _, _ = get_datasets(cfg)
    x = torch.stack([train_ds[i][0] for i in range(256)])
    y = torch.tensor([train_ds[i][1] for i in range(256)])
    loss_fn = nn.CrossEntropyLoss()
    models = []
    for micro in [256, 64]:
        set_seeds(cfg["seed"])
        model = CNN()
        opt = build_optimizer(model, cfg["train"])
        steps = 256 // micro
        for k in range(steps):
            xb, yb = x[k * micro:(k + 1) * micro], y[k * micro:(k + 1) * micro]
            (loss_fn(model(xb), yb) / steps).backward()
        opt.step()
        models.append(model)
    return max((p1 - p2).abs().max().item()
               for p1, p2 in zip(models[0].parameters(), models[1].parameters()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    extra = ap.parse_args().set

    step_diff = one_step_check(load_config(overrides=extra))
    print(f"max weight difference after one step (256 vs 4 x 64): {step_diff:.2e}")

    runs = {}
    for name, bs, acc in [("accum_b256", 256, 1), ("accum_b64x4", 64, 4)]:
        cfg = load_config(overrides=[f"run_name={name}", f"train.batch_size={bs}",
                                     f"train.accum_steps={acc}", *extra])
        runs[name] = run(cfg)

    a, b = (pd.DataFrame(runs[n]["history"]) for n in ["accum_b256", "accum_b64x4"])
    table = pd.DataFrame({
        "epoch": a["epoch"],
        "b256_train_loss": a["train_loss"], "b64x4_train_loss": b["train_loss"],
        "b256_val_acc": a["val_acc"], "b64x4_val_acc": b["val_acc"],
        "b256_samples_per_s": a["samples_per_s"].round(0),
        "b64x4_samples_per_s": b["samples_per_s"].round(0),
    })
    table.to_csv(RESULTS / "grad_accum.csv", index=False)
    print(table.to_string(index=False))
    print(f"test acc: batch 256 {runs['accum_b256']['test_acc']} | "
          f"64 x 4 {runs['accum_b64x4']['test_acc']}")
    print(f"max |train loss diff| {(a['train_loss'] - b['train_loss']).abs().max():.2e}, "
          f"max |val acc diff| {(a['val_acc'] - b['val_acc']).abs().max():.4f}")
    with open(RESULTS / "grad_accum.csv", "a") as f:
        f.write(f"# max weight difference after one step: {step_diff:.2e}\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ["train_loss", "val_acc"]):
        ax.plot(a["epoch"], a[col], "o-", lw=3, alpha=0.4, label="batch 256")
        ax.plot(b["epoch"], b[col], "s--", label="batch 64 x 4 accumulation")
        ax.set_xlabel("Epoch")
        ax.set_title(col)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Gradient accumulation vs a real batch of 256")
    fig.tight_layout()
    fig.savefig(RESULTS / "grad_accum.png", dpi=150)
