"""Step 3: latency (CPU, 1 thread) and on-disk size, dense vs sparse format,
plus a kernel benchmark that shows why unstructured sparsity rarely speeds up a dense CPU kernel."""
import json
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F

from common import QUICK, RESULTS, load_model

MODELS = ["baseline", "unstructured_global_90", "unstructured_global_95",
          "unstructured_layer_90", "unstructured_layer_95",
          "structured_10", "structured_25", "structured_50"]


def time_ms(fn, repeats):
    for _ in range(5):
        fn()
    t = []
    for _ in range(5 if QUICK else repeats):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


if __name__ == "__main__":
    metrics = json.loads((RESULTS / "models.json").read_text())
    cols = ["test_acc", "params", "nonzero_params", "sparsity", "size_dense_kb", "size_csr_kb",
            "size_gzip_kb", "mflops_dense", "mflops_nonzero", "latency_b1_ms",
            "latency_b128_per_image_ms"]
    table = pd.DataFrame([{"model": m, **{c: metrics[m][c] for c in cols}} for m in MODELS if m in metrics])
    base = table.set_index("model").loc["baseline"]
    table["speedup_b1"] = (base["latency_b1_ms"] / table["latency_b1_ms"]).round(2)
    table["speedup_b128"] = (base["latency_b128_per_image_ms"] / table["latency_b128_per_image_ms"]).round(2)
    table.to_csv(RESULTS / "latency_size.csv", index=False)
    print(table.to_string(index=False))

    # kernel benchmark on fc1 (144 x 6272, 90% of the model's weights): dense matmul vs CSR sparse matmul
    torch.set_num_threads(1)
    W = load_model("baseline").fc1.weight.detach()
    rows = []
    for s in [0.0, 0.5, 0.75, 0.9, 0.95, 0.99]:
        Ws = W.clone()
        if s:
            Ws[Ws.abs() <= Ws.abs().flatten().kthvalue(int(s * Ws.numel())).values] = 0
        csr = Ws.to_sparse_csr()
        for batch in [1, 128]:
            x = torch.randn(batch, W.shape[1])
            xt = x.t().contiguous()
            dense = time_ms(lambda: F.linear(x, Ws), 300)
            try:
                sparse = time_ms(lambda: torch.sparse.mm(csr, xt), 300)
            except Exception as e:                      # backend without CSR matmul
                print(f"sparse matmul failed: {type(e).__name__}: {e}")
                sparse = float("nan")
            rows.append({"sparsity": s, "batch": batch, "dense_ms": round(dense, 4),
                         "csr_sparse_ms": round(sparse, 4),
                         "sparse_speedup": round(dense / sparse, 4)})
    kern = pd.DataFrame(rows)
    kern.to_csv(RESULTS / "sparse_kernel.csv", index=False)
    print("\nfc1 layer: dense vs CSR sparse matmul (1 thread)\n" + kern.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    x = range(len(table))
    axes[0].bar(x, table["latency_b1_ms"], color=["C7"] + ["C0"] * 4 + ["C2"] * 3)
    axes[0].set_title("Latency, batch 1 (ms, CPU, 1 thread)")
    w = 0.27
    axes[1].bar([i - w for i in x], table["size_dense_kb"], w, label="dense .pt")
    axes[1].bar(list(x), table["size_csr_kb"], w, label="CSR (int32 indices)")
    axes[1].bar([i + w for i in x], table["size_gzip_kb"], w, label="dense .pt, gzip")
    axes[1].set_title("On-disk size (KB)")
    axes[1].legend(fontsize=8)
    for ax in axes[:2]:
        ax.set_xticks(list(x))
        ax.set_xticklabels(table["model"], rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    for b, mk in [(1, "o"), (128, "s")]:
        d = kern[kern["batch"] == b]
        axes[2].plot(d["sparsity"], d["dense_ms"] / d["csr_sparse_ms"], marker=mk, label=f"batch {b}")
    axes[2].axhline(1, color="gray", ls="--", lw=1)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Sparsity of fc1")
    axes[2].set_title("CSR sparse matmul speed-up over dense (fc1)")
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_size.png", dpi=150)
