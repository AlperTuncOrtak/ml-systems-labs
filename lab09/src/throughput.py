"""Step 3: throughput (images/s) against batch size, with 1 thread and with all threads."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import MAX_THREADS, RESULTS, load_baseline, measure, pct, sample_input, set_seeds

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
set_seeds()
model = load_baseline()
rows = []
with torch.inference_mode():
    for threads in sorted({1, MAX_THREADS}):
        torch.set_num_threads(threads)
        for b in BATCHES:
            x = sample_input(b)
            _, reps = measure(lambda: model(x))
            p50 = pct(reps, 50)
            rows.append({"threads": threads, "batch": b, "p50_ms": round(p50, 4),
                         "p95_ms": round(pct(reps, 95), 4),
                         "images_per_s": round(b * 1000 / p50, 1),
                         "per_image_ms": round(p50 / b, 4)})
            print(rows[-1])
df = pd.DataFrame(rows)
for t, d in df.groupby("threads"):
    ips = d.images_per_s.to_numpy()
    df.loc[d.index, "gain_vs_previous"] = np.r_[np.nan, ips[1:] / ips[:-1]].round(3)
df.to_csv(RESULTS / "throughput.csv", index=False)

print()
for t, d in df.groupby("threads"):
    best = d.images_per_s.max()
    plateau = d[d.images_per_s >= 0.9 * best].batch.min()
    print(f"{t} thread(s): peak {best:.0f} images/s at batch {d.loc[d.images_per_s.idxmax(), 'batch']}; "
          f"reaches 90 % of peak at batch {plateau}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for t, d in df.groupby("threads"):
    ax[0].plot(d.batch, d.images_per_s, marker="o", label=f"{t} thread(s)")
    ax[1].plot(d.batch, d.p50_ms, marker="o", label=f"{t} thread(s)")
ax[0].set(xscale="log", xlabel="Batch size", ylabel="Throughput (images/s)",
          title="Throughput vs batch size (p50 per batch)")
ax[1].set(xscale="log", yscale="log", xlabel="Batch size", ylabel="Latency per batch, p50 (ms)",
          title="Latency of one batch")
for a in ax:
    a.set_xticks(BATCHES, [str(b) for b in BATCHES])
    a.grid(alpha=0.3)
    a.legend()
fig.tight_layout()
fig.savefig(RESULTS / "throughput.png", dpi=150)
print("saved throughput.png")
