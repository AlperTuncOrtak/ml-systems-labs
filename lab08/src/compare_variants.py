"""Step 5: combine pruning / distillation with quantization, one table, plots,
and the variant that fits each deployment budget from Lab 1."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (ENGINE, RESULTS, calibration_images, dynamic_quantize, evaluate_cpu,
                    get_loaders, latency, load_model, save_variant, size_kb, static_quantize)

# Lab 1 budgets: (latency ms, model size KB); memory budgets need the runtime and are discussed in the report
BUDGETS = {"Cloud": (100, 500 * 1024), "Edge": (50, 50 * 1024), "Mobile": (20, 10 * 1024),
           "TinyML": (10, 100)}

if __name__ == "__main__":
    train_loader, _, test_loader = get_loaders()
    calib = calibration_images(train_loader.dataset, 500)
    rows = []

    def add(label, kind, model, params):
        lat1, lat128 = latency(model)
        r = {"variant": label, "kind": kind, "params": params,
             "test_acc": round(evaluate_cpu(model, test_loader), 4), "size_kb": round(size_kb(model), 1),
             "latency_b1_ms": lat1, "latency_b128_per_image_ms": lat128}
        rows.append(r)
        save_variant(label, {**r, "backend": ENGINE})
        print(r)

    base, pruned, distilled = (load_model(n).eval() for n in ["baseline", "structured_50", "student_distilled"])
    np_ = lambda m: sum(p.numel() for p in m.parameters())
    add("baseline", "float32", base, np_(base))
    add("pruned (structured 50 %)", "float32", pruned, np_(pruned))
    add("distilled student", "float32", distilled, np_(distilled))
    add("dynamic quant", "int8 dynamic", dynamic_quantize(base), np_(base))
    add("static quant", "int8 static", static_quantize(base, calib), np_(base))
    add("pruned + static quant", "int8 static", static_quantize(pruned, calib), np_(pruned))
    add("distilled + static quant", "int8 static", static_quantize(distilled, calib), np_(distilled))
    add("pruned + dynamic quant", "int8 dynamic", dynamic_quantize(pruned), np_(pruned))
    add("distilled + dynamic quant", "int8 dynamic", dynamic_quantize(distilled), np_(distilled))

    df = pd.DataFrame(rows)
    for target, (lat, size) in BUDGETS.items():
        df[f"fits_{target}"] = (df["latency_b1_ms"] <= lat) & (df["size_kb"] <= size)
    df.to_csv(RESULTS / "variants_table.csv", index=False)
    print("\n" + df.to_string(index=False))
    for target in BUDGETS:
        fit = df[df[f"fits_{target}"]]
        best = fit.sort_values(["test_acc", "size_kb"], ascending=[False, True]).iloc[0]["variant"] \
            if len(fit) else "none"
        print(f"{target}: {len(fit)} variants fit; most accurate: {best}")

    colors = {"float32": "C0", "int8 dynamic": "C1", "int8 static": "C2"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, col, label in [(axes[0], "latency_b1_ms", "Latency, batch 1 (ms, CPU, 1 thread)"),
                           (axes[1], "size_kb", "Model size on disk (KB, log scale)")]:
        for _, r in df.iterrows():
            ax.scatter(r[col], r["test_acc"], s=90, color=colors[r["kind"]], zorder=3)
            ax.annotate(r["variant"], (r[col], r["test_acc"]), textcoords="offset points",
                        xytext=(6, 4), fontsize=7.5)
        ax.set_xlabel(label)
        ax.grid(alpha=0.3, which="both")
        ax.margins(x=0.25)
    axes[1].set_xscale("log")
    axes[1].axvline(100, color="C3", ls=":", lw=1)
    axes[1].text(100, df["test_acc"].min(), " TinyML 100 KB", color="C3", fontsize=8)
    axes[0].set_ylabel("Test accuracy")
    for k, c in colors.items():
        axes[0].scatter([], [], color=c, label=k)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Compression variants (quantization backend: {ENGINE})")
    fig.tight_layout()
    fig.savefig(RESULTS / "variants.png", dpi=150)
