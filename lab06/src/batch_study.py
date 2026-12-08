"""Step 4: batch sizes 32-512, 5 epochs each. Every run is a separate process,
so its peak memory is measured on its own."""
import argparse
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import LAB, RESULTS, RUNS

SIZES = [32, 64, 128, 256, 512]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    extra = ap.parse_args().set

    rows = []
    for bs in SIZES:
        overrides = [f"train.batch_size={bs}", "train.epochs=5", f"run_name=batch_{bs}", *extra]
        cmd = [sys.executable, str(LAB / "src" / "train.py")]
        for o in overrides:
            cmd += ["--set", o]
        subprocess.run(cmd, check=True)
        s = json.loads((RUNS / f"batch_{bs}.json").read_text())
        rows.append({"batch_size": bs, "samples_per_s": s["mean_samples_per_s"],
                     "train_time_5_epochs_s": s["total_train_time_s"],
                     "peak_rss_mb": s["peak_rss_mb"],
                     "rss_before_training_mb": s["baseline_rss_mb"],
                     "final_val_acc": s["final_val_acc"], "test_acc": s["test_acc"]})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "batch_study.csv", index=False)
    print("\n" + df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, label in zip(axes, ["samples_per_s", "peak_rss_mb", "test_acc"],
                              ["Throughput (samples/s)", "Peak process memory (MB)",
                               "Test accuracy after 5 epochs"]):
        ax.plot(df["batch_size"], df[col], "o-")
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES)
        ax.set_xticklabels(SIZES)
        ax.set_xlabel("Batch size")
        ax.set_title(label)
        ax.grid(alpha=0.3)
    fig.suptitle("Batch-size study (Adam, lr 1e-3, 5 epochs)")
    fig.tight_layout()
    fig.savefig(RESULTS / "batch_study.png", dpi=150)
