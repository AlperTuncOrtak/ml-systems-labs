"""Step 2: single-sample latency, p50/p95/p99, histogram, cold start.
Each trial runs in a new Python process, so the first call really is a cold start."""
import json
import os
import subprocess
import sys
import time

T_START = time.perf_counter()

if len(sys.argv) > 1 and sys.argv[1] == "--trial":
    # ---------- one trial (child process) ----------
    import torch
    from common import load_baseline, measure, sample_input, set_seeds
    t_import = (time.perf_counter() - T_START) * 1000
    torch.set_num_threads(1)
    set_seeds()
    t0 = time.perf_counter()
    model = load_baseline()
    t_load = (time.perf_counter() - t0) * 1000
    x = sample_input(1)
    with torch.inference_mode():
        warm, reps = measure(lambda: model(x))
    print(json.dumps({"import_ms": t_import, "load_ms": t_load, "warmup_ms": warm, "reps_ms": reps}))
    sys.exit(0)

# ---------- driver ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import QUICK, RESULTS, REPS, WARMUP, pct, save_json

N_TRIALS = 2 if QUICK else 5
env = dict(os.environ, OMP_NUM_THREADS="1")
trials = []
for k in range(N_TRIALS):
    out = subprocess.run([sys.executable, __file__, "--trial"], capture_output=True, text=True, env=env)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if not line:
        sys.exit(out.stderr)
    trials.append(json.loads(line[-1]))
    t = trials[-1]
    print(f"trial {k + 1}: first call {t['warmup_ms'][0]:.3f} ms, "
          f"p50 {pct(t['reps_ms'], 50):.4f} ms, p99 {pct(t['reps_ms'], 99):.4f} ms")

rows = []
for k, t in enumerate(trials):
    for i, v in enumerate(t["warmup_ms"] + t["reps_ms"]):
        rows.append({"trial": k + 1, "call": i + 1, "phase": "warm-up" if i < WARMUP else "timed", "ms": v})
df = pd.DataFrame(rows)
df.to_csv(RESULTS / "latency_calls.csv", index=False)

timed = df[df.phase == "timed"].ms.to_numpy()
per_trial = df[df.phase == "timed"].groupby("trial").ms
first = [t["warmup_ms"][0] for t in trials]
summary = {
    "setup": f"batch 1, CPU, 1 thread, {N_TRIALS} trials in new processes x ({WARMUP} warm-up + {REPS} timed calls)",
    "p50_ms": round(pct(timed, 50), 4), "p95_ms": round(pct(timed, 95), 4),
    "p99_ms": round(pct(timed, 99), 4), "max_ms": round(float(timed.max()), 4),
    "mean_ms": round(float(timed.mean()), 4), "std_ms": round(float(timed.std(ddof=1)), 4),
    "trial_p50_ms": [round(float(v), 4) for v in per_trial.median()],
    "trial_p99_ms": [round(float(v), 4) for v in per_trial.quantile(0.99)],
    "cold_start": {
        "first_call_ms_per_trial": [round(v, 3) for v in first],
        "first_call_over_p50": round(float(np.median(first)) / pct(timed, 50), 1),
        "second_call_ms_median": round(float(np.median([t["warmup_ms"][1] for t in trials])), 4),
        "warmup_calls_2_to_10_median_ms": round(float(np.median(
            [v for t in trials for v in t["warmup_ms"][1:]])), 4),
        "python_and_torch_import_ms_median": round(float(np.median([t["import_ms"] for t in trials])), 1),
        "model_load_ms_median": round(float(np.median([t["load_ms"] for t in trials])), 2),
    },
}
save_json("latency_summary.json", summary)
print(json.dumps(summary, indent=2))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
lo, hi = timed.min() * 0.95, np.percentile(timed, 99.9) * 1.3
ax[0].hist(timed, bins=np.linspace(lo, hi, 60), color="#4C72B0")
over = (timed > hi).sum()
for q, c in [(50, "black"), (95, "#DD8452"), (99, "#C44E52")]:
    ax[0].axvline(pct(timed, q), color=c, ls="--", label=f"p{q} = {pct(timed, q):.3f} ms")
ax[0].set(xlabel="Latency (ms)", ylabel="Calls",
          title=f"{len(timed)} timed calls (warm-up excluded)" + (f"; {over} above axis" if over else ""))
ax[0].legend()
for k in range(N_TRIALS):
    d = df[df.trial == k + 1]
    ax[1].plot(d.call, d.ms, lw=0.8, marker=".", ms=3, label=f"trial {k + 1}")
ax[1].axvspan(0.5, WARMUP + 0.5, color="grey", alpha=0.15, label="warm-up calls")
ax[1].set(yscale="log", xlabel="Call number in a new process", ylabel="Latency (ms, log)",
          title="Cold start: the first calls are slower")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "latency.png", dpi=150)
print("saved latency.png")
