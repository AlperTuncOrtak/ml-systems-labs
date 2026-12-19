"""Step 4: speedup against CPU thread count, compared with ideal linear speedup."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import MAX_THREADS, RESULTS, load_baseline, measure, pct, sample_input, set_seeds

THREADS = sorted({t for t in [1, 2, 4, 8] if t <= MAX_THREADS} | {MAX_THREADS})
set_seeds()
model = load_baseline()
rows = []
with torch.inference_mode():
    for b in [1, 128]:
        x = sample_input(b)
        for t in THREADS:
            torch.set_num_threads(t)
            _, reps = measure(lambda: model(x))
            rows.append({"batch": b, "threads": t, "p50_ms": round(pct(reps, 50), 4),
                         "p95_ms": round(pct(reps, 95), 4)})
df = pd.DataFrame(rows)
for b, d in df.groupby("batch"):
    base = d[d.threads == 1].p50_ms.iloc[0]
    df.loc[d.index, "speedup"] = (base / d.p50_ms).round(3)
    df.loc[d.index, "efficiency"] = (base / d.p50_ms / d.threads).round(3)
df.to_csv(RESULTS / "threads.csv", index=False)
print(df.to_string(index=False))

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(THREADS, THREADS, "k--", label="ideal (linear)")
for b, d in df.groupby("batch"):
    ax.plot(d.threads, d.speedup, marker="o", label=f"batch {b}")
ax.set(xlabel="CPU threads", ylabel="Speedup vs 1 thread (p50)",
       title=f"Thread scaling ({MAX_THREADS} logical CPUs)")
ax.set_xticks(THREADS)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "threads.png", dpi=150)
print("saved threads.png")
