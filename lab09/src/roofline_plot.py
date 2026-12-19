"""Step 5 (analysis): roofline with the published peaks in ../hardware.yaml, classification of each
workload as compute-bound or memory-bound. Needs results/roofline.csv and results/throughput.csv."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from common import LAB, MAX_THREADS, RESULTS, lab07

hw = yaml.safe_load((LAB / "hardware.yaml").read_text())
PEAK = hw["peak_gflops_fp32"]            # all cores
PEAK1 = hw["peak_gflops_fp32_one_core"]
BW = hw["peak_bandwidth_gb_s"]
RIDGE = PEAK / BW                        # FLOP/byte where the roof bends

rl = pd.read_csv(RESULTS / "roofline.csv")
rl["share_of_peak"] = np.where(rl.kernel == "matmul",
                               rl.gflops / np.where(rl.threads == 1, PEAK1, PEAK),
                               rl.gb_per_s / BW)

# The CNN itself, from the throughput run with all threads (lower-bound memory traffic:
# weights read once per batch, every activation written once and read once)
model = lab07.CNN()
flop_img = lab07.flops(model)
weight_bytes = 4 * lab07.count_params(model)
act_floats = 784 + 32 * 784 + 64 * 784 + 64 * 196 + 128 * 196 + 128 * 49 + 144 + 10
act_bytes_img = 2 * 4 * act_floats
tp = pd.read_csv(RESULTS / "throughput.csv")
cnn = []
for b in [1, 128]:
    r = tp[(tp.threads == tp.threads.max()) & (tp.batch == b)].iloc[0]
    flop, nbytes = flop_img * b, weight_bytes + act_bytes_img * b
    cnn.append({"kernel": f"CNN batch {b}", "threads": int(r.threads), "size": b,
                "time_ms": r.p50_ms, "intensity_flop_per_byte": flop / nbytes,
                "gflops": flop / (r.p50_ms / 1000) / 1e9, "gb_per_s": nbytes / (r.p50_ms / 1000) / 1e9})
cnn = pd.DataFrame(cnn)

allw = pd.concat([rl[rl.threads == MAX_THREADS], cnn], ignore_index=True)
allw["roof_gflops"] = np.minimum(PEAK, BW * allw.intensity_flop_per_byte)
allw["bound_by_intensity"] = np.where(allw.intensity_flop_per_byte < RIDGE, "memory", "compute")
allw["share_of_roof"] = allw.gflops / allw.roof_gflops
cols = ["kernel", "size", "threads", "time_ms", "intensity_flop_per_byte", "gflops", "gb_per_s",
        "roof_gflops", "share_of_roof", "bound_by_intensity"]
allw[cols].round(4).to_csv(RESULTS / "roofline_classification.csv", index=False)
rl.round(4).to_csv(RESULTS / "roofline.csv", index=False)

print(f"{hw['chip']}: peak {PEAK} GFLOP/s (all cores), {PEAK1} GFLOP/s (1 core), "
      f"{BW} GB/s -> ridge point {RIDGE:.1f} FLOP/byte\n")
print(allw[cols].round(3).to_string(index=False))
best_mm = rl[(rl.kernel == "matmul") & (rl.threads == MAX_THREADS)].gflops.max()
dram_add = rl[(rl.kernel == "add") & (rl.threads == MAX_THREADS)].sort_values("size").iloc[-1]
summary = {"chip": hw["chip"], "ridge_flop_per_byte": round(RIDGE, 2),
           "best_matmul_gflops": round(float(best_mm), 1), "best_matmul_share_of_peak": round(float(best_mm / PEAK), 3),
           "largest_add_gb_s": round(float(dram_add.gb_per_s), 1),
           "largest_add_share_of_bandwidth": round(float(dram_add.gb_per_s / BW), 3)}
(RESULTS / "roofline_summary.json").write_text(json.dumps(summary, indent=2))
print("\n", summary)

# ---------------- plots ----------------
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
mm = rl[rl.kernel == "matmul"]
for t, d in mm.groupby("threads"):
    ax[0].plot(d["size"], d.gflops, marker="o", label=f"{t} thread(s)")
ax[0].axhline(PEAK, color="red", ls="--", label=f"published peak, all cores ({PEAK:g})")
ax[0].axhline(PEAK1, color="orange", ls="--", label=f"published peak, 1 core ({PEAK1:g})")
if hw.get("peak_gflops_neon_all_cores"):
    ax[0].axhline(hw["peak_gflops_neon_all_cores"], color="purple", ls=":",
                  label=f"vector (NEON) peak, all cores ({hw['peak_gflops_neon_all_cores']:g})")
ax[0].set(xscale="log", yscale="log", xlabel="Matrix size n (n x n)", ylabel="Achieved GFLOP/s",
          title="Matrix multiplication: 2n³ / time")
ax[0].set_xticks(sorted(mm["size"].unique()), [str(n) for n in sorted(mm["size"].unique())])

ad = rl[rl.kernel == "add"]
for t, d in ad.groupby("threads"):
    ax[1].plot(d.bytes / 2**20, d.gb_per_s, marker="o", label=f"{t} thread(s)")
ax[1].axhline(BW, color="red", ls="--", label=f"published memory bandwidth ({BW:g} GB/s)")
ax[1].set(xscale="log", xlabel="Data touched by one add (MiB, log)", ylabel="Achieved GB/s",
          title="Element-wise add: 3·4·N / time")

x = np.logspace(-2, 3, 200)
ax[2].plot(x, np.minimum(PEAK, BW * x), "r-", lw=2, label="roof: matrix units + bandwidth")
NEON = hw.get("peak_gflops_neon_all_cores")
if NEON:
    ax[2].plot(x, np.minimum(NEON, BW * x), color="purple", ls="--", lw=1.5,
               label=f"roof: vector (NEON) units only ({NEON:g})")
ax[2].axvline(RIDGE, color="grey", ls=":", label=f"ridge point {RIDGE:.1f} FLOP/B")
mk = {"matmul": "o", "add": "s"}
for kernel, d in allw.groupby("kernel"):
    if kernel == "add":
        d = d.sort_values("size").iloc[[0, -1]]          # smallest (in cache) and largest (DRAM)
    ax[2].scatter(d.intensity_flop_per_byte, d.gflops, marker=mk.get(kernel, "*"), s=70,
                  label=kernel, zorder=3)
    for _, r in d.iterrows():
        lab = f"n={r['size']:.0f}" if kernel == "matmul" else (
            f"N={r['size']:.0e}" if kernel == "add" else kernel)
        ax[2].annotate(lab, (r.intensity_flop_per_byte, r.gflops), fontsize=7,
                       xytext=(4, 4), textcoords="offset points")
ax[2].set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP/byte)",
          ylabel="GFLOP/s", title=f"Roofline, {hw['chip']}, {MAX_THREADS} threads")
for a in ax:
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "roofline.png", dpi=150)
print("saved roofline.png")
