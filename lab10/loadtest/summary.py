"""Load-test table: Locust (client-side, end-to-end) percentiles per concurrency level, the
server-side model time from the request log, and the Lab 9 offline numbers for comparison."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "structured_50"
USERS = [1, 10, 50, 100]

rows = []
for u in USERS:
    st = pd.read_csv(LAB / "results" / f"locust_{MODEL}_u{u}_stats.csv")
    agg = st[st["Name"] == "Aggregated"].iloc[0]
    log = [json.loads(l) for l in (LAB / "logs" / "loadtest" / f"{MODEL}_u{u}.jsonl").read_text().splitlines()]
    model_ms = np.array([r["latency_ms"] for r in log if r["status"] == 200])
    handler_ms = np.array([r["total_ms"] for r in log if r["status"] == 200])
    t = np.load(LAB / "results" / f"locust_{MODEL}_u{u}_times.npy")
    rows.append({"users": u, "requests": int(agg["Request Count"]), "failures": int(agg["Failure Count"]),
                 "throughput_rps": round(float(agg["Requests/s"]), 1),
                 "p50_ms": round(float(np.percentile(t, 50)), 3), "p95_ms": round(float(np.percentile(t, 95)), 3),
                 "p99_ms": round(float(np.percentile(t, 99)), 3),
                 "server_model_p50_ms": round(float(np.percentile(model_ms, 50)), 4),
                 "server_model_p99_ms": round(float(np.percentile(model_ms, 99)), 4),
                 "server_handler_p50_ms": round(float(np.percentile(handler_ms, 50)), 4)})
df = pd.DataFrame(rows)

offline = None
rc = REPO / "lab09" / "results" / "runtime_compare.csv"
if MODEL == "structured_50" and rc.exists():
    r = pd.read_csv(rc).set_index("model").loc["structured_50"]
    offline = {"p50": r.pytorch_p50_mean_ms, "p95": r.pytorch_p95_ms, "p99": r.pytorch_p99_ms}
    df["offline_lab9_p50_ms"] = round(offline["p50"], 4)
    df["online_over_offline_p50"] = (df.p50_ms / offline["p50"]).round(1)
df.to_csv(LAB / "results" / f"loadtest_{MODEL}.csv", index=False)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
if offline:
    print(f"\nLab 9 offline (batch 1, CPU, 1 thread, no HTTP): p50 {offline['p50']:.4f} ms, "
          f"p95 {offline['p95']:.4f} ms, p99 {offline['p99']:.4f} ms")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for q, m in [("p50", "o"), ("p95", "s"), ("p99", "^")]:
    ax[0].plot(df.users, df[f"{q}_ms"], marker=m, label=f"end-to-end {q} (Locust)")
ax[0].plot(df.users, df.server_model_p50_ms, "k--", marker=".", label="model forward pass p50 (server log)")
if offline:
    ax[0].axhline(offline["p50"], color="grey", ls=":", label=f"Lab 9 offline p50 ({offline['p50']:.3f} ms)")
ax[0].set(xscale="log", yscale="log", xlabel="Concurrent users", ylabel="Latency (ms, log)",
          title=f"Online latency under load ({MODEL})")
ax[1].plot(df.users, df.throughput_rps, marker="o")
ax[1].set(xscale="log", xlabel="Concurrent users", ylabel="Requests/s", title="Throughput")
for a in ax:
    a.set_xticks(USERS, [str(u) for u in USERS])
    a.grid(alpha=0.3, which="both")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(LAB / "results" / f"loadtest_{MODEL}.png", dpi=150)
print(f"saved results/loadtest_{MODEL}.csv and .png")
