"""Step 7: interrupt training after epoch 3, resume from the checkpoint and
compare with an uninterrupted run of the same config."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS, load_config
from train import run

STOP = 3

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    extra = ap.parse_args().set

    ref = run(load_config(overrides=["run_name=resume_reference", *extra]))
    run(load_config(overrides=["run_name=resume_test", f"checkpoint.stop_after_epoch={STOP}", *extra]))
    resumed = run(load_config(overrides=["run_name=resume_test", "checkpoint.resume=true", *extra]))

    a, b = pd.DataFrame(ref["history"]), pd.DataFrame(resumed["history"])
    cols = ["train_loss", "val_loss", "val_acc"]
    diff = (a[cols] - b[cols]).abs()
    table = pd.DataFrame({"epoch": a["epoch"],
                          "uninterrupted_val_loss": a["val_loss"], "resumed_val_loss": b["val_loss"],
                          "uninterrupted_val_acc": a["val_acc"], "resumed_val_acc": b["val_acc"],
                          "max_abs_diff": diff.max(axis=1)})
    table.to_csv(RESULTS / "resume_check.csv", index=False)
    print(table.to_string(index=False))
    print(f"test acc: uninterrupted {ref['test_acc']} | resumed {resumed['test_acc']}")
    print(f"max abs difference over all epochs and metrics: {diff.values.max():.2e}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ["val_loss", "val_acc"]):
        ax.plot(a["epoch"], a[col], "o-", lw=3, alpha=0.35, label="uninterrupted")
        ax.plot(b["epoch"][:STOP], b[col][:STOP], "s-", color="C1", label="run until interruption")
        ax.plot(b["epoch"][STOP - 1:], b[col][STOP - 1:], "s--", color="C3", label="resumed from checkpoint")
        ax.axvline(STOP, color="gray", ls=":", lw=1)
        ax.set_xlabel("Epoch")
        ax.set_title(col)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"Interrupted after epoch {STOP} and resumed vs uninterrupted")
    fig.tight_layout()
    fig.savefig(RESULTS / "resume_curves.png", dpi=150)
