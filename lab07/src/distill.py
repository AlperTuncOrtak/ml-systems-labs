"""Step 4: train the ~100k-parameter student with and without the teacher (T=4, alpha=0.5)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (CFG, CNN, RESULTS, count_params, evaluate, get_device, get_loaders,
                    load_model, model_metrics, save_metrics, save_model, set_seeds, train)

if __name__ == "__main__":
    device = get_device()
    loaders = get_loaders()
    s = CFG["student"]
    teacher = load_model("baseline")
    histories = {}
    for name, use_teacher in [("student_plain", False), ("student_distilled", True)]:
        set_seeds()                                     # same initial weights and data order
        model = CNN(s["channels"], s["hidden"])
        hist = train(model, loaders, s["epochs"], s["lr"], device, name,
                     teacher=teacher if use_teacher else None, T=s["temperature"], alpha=s["alpha"])
        acc = evaluate(model, loaders[2], device)
        save_model(model, name)
        m = model_metrics(model, acc)
        m["train_time_s"] = round(sum(h["epoch_s"] for h in hist), 1)
        m["train_samples_seen"] = len(loaders[0].dataset) * len(hist)
        m["teacher_forward_passes"] = m["train_samples_seen"] if use_teacher else 0
        save_metrics(name, m)
        histories[name] = pd.DataFrame(hist)
        print(name, json.dumps(m))

    metrics = json.loads((RESULTS / "models.json").read_text())
    cols = ["test_acc", "params", "size_dense_kb", "mflops_dense", "latency_b1_ms",
            "latency_b128_per_image_ms", "train_time_s"]
    table = pd.DataFrame([{"model": n, **{c: metrics[n].get(c) for c in cols}}
                          for n in ["baseline", "student_plain", "student_distilled"]])
    table.to_csv(RESULTS / "distillation.csv", index=False)
    print("\n" + table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, h in histories.items():
        ax.plot(h["epoch"], h["val_acc"], marker="o", label=name.replace("_", " "))
    ax.axhline(metrics["baseline"]["test_acc"], color="gray", ls="--", lw=1,
               label=f"teacher test acc ({metrics['baseline']['test_acc']:.3f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title(f"Student ({count_params(model):,} params): with vs without the teacher")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "distillation.png", dpi=150)
