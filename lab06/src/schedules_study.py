"""Step 5: StepLR vs CosineAnnealingLR vs ReduceLROnPlateau, for SGD+momentum and
Adam, each with the same 10-epoch budget."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS, load_config
from train import run

OPTIMIZERS = {"sgd": 0.05, "adam": 0.001}          # base learning rates
SCHEDULERS = ["step", "cosine", "plateau"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    extra = ap.parse_args().set

    rows, curves = [], {}
    for opt_name, lr in OPTIMIZERS.items():
        for sched in SCHEDULERS:
            name = f"{opt_name}_{sched}"
            cfg = load_config(overrides=[f"run_name={name}", "train.epochs=10",
                                         f"train.optimizer={opt_name}", f"train.lr={lr}",
                                         f"train.scheduler={sched}", *extra])
            s = run(cfg)
            curves[name] = pd.DataFrame(s["history"])
            rows.append({"optimizer": opt_name, "base_lr": lr, "scheduler": sched,
                         "final_train_loss": round(s["history"][-1]["train_loss"], 4),
                         "final_val_acc": s["final_val_acc"], "best_val_acc": s["best_val_acc"],
                         "test_acc": s["test_acc"], "final_lr": s["history"][-1]["lr"]})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "schedules_study.csv", index=False)
    print("\n" + df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, h in curves.items():
        style = "-" if name.startswith("adam") else "--"
        axes[0].plot(h["epoch"], h["val_acc"], style, marker="o", ms=3, label=name)
        axes[1].plot(h["epoch"], h["train_loss"], style, marker="o", ms=3, label=name)
        axes[2].plot(h["epoch"], h["lr"] / h["lr"].iloc[0], style, marker="o", ms=3, label=name)
    for ax, title in zip(axes, ["Validation accuracy", "Training loss",
                                "Learning rate / base learning rate"]):
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=8)
    fig.suptitle("Schedules and optimizers, 10 epochs each (solid = Adam, dashed = SGD+momentum)")
    fig.tight_layout()
    fig.savefig(RESULTS / "schedules_study.png", dpi=150)
