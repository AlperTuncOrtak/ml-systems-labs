"""Step 2: magnitude pruning of the baseline.
Unstructured: global and per-layer L1 masks at each sparsity, then 3 epochs of
fine-tuning with the mask fixed. Structured: remove whole conv filters by L2 norm
(the network is rebuilt smaller), then 3 epochs of fine-tuning."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.utils.prune as prune

from common import (CFG, CNN, RESULTS, count_params, evaluate, get_device, get_loaders,
                    layer_sparsity, load_model, model_metrics, save_metrics, save_model,
                    set_seeds, sparsity, train, weight_layers)


def unstructured(model, amount, scope):
    if amount == 0:
        return model
    targets = [(m, "weight") for m in weight_layers(model)]
    if scope == "global":
        prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=amount)
    else:
        for m, name in targets:
            prune.l1_unstructured(m, name, amount=amount)
    return model


def make_permanent(model):
    for m in weight_layers(model):
        if prune.is_pruned(m):
            prune.remove(m, "weight")
    return model


def structured(model, frac):
    """Keep the conv filters with the largest L2 norm and rebuild a smaller dense CNN."""
    convs = [model.conv1, model.conv2, model.conv3]
    keep = []
    for conv in convs:
        n = conv.out_channels
        k = n - int(round(frac * n))
        norms = conv.weight.detach().flatten(1).norm(dim=1)
        keep.append(norms.argsort(descending=True)[:k].sort().values)
    small = CNN(tuple(len(k) for k in keep), model.hidden)
    with torch.no_grad():
        small.conv1.weight.copy_(model.conv1.weight[keep[0]])
        small.conv1.bias.copy_(model.conv1.bias[keep[0]])
        small.conv2.weight.copy_(model.conv2.weight[keep[1]][:, keep[0]])
        small.conv2.bias.copy_(model.conv2.bias[keep[1]])
        small.conv3.weight.copy_(model.conv3.weight[keep[2]][:, keep[1]])
        small.conv3.bias.copy_(model.conv3.bias[keep[2]])
        w = model.fc1.weight.view(model.hidden, model.channels[2], 49)[:, keep[2]]
        small.fc1.weight.copy_(w.reshape(model.hidden, -1))
        small.fc1.bias.copy_(model.fc1.bias)
        small.fc2.load_state_dict(model.fc2.state_dict())
    return small


if __name__ == "__main__":
    set_seeds()
    device = get_device()
    loaders = get_loaders()
    p = CFG["pruning"]
    base_params = count_params(load_model("baseline"))
    rows = []

    def record(kind, level, model, acc_before, history, name=None):
        acc_after = evaluate(model, loaders[2], device)
        removed = 1 - count_params(model) / base_params if kind == "structured" else sparsity(model)
        rows.append({"method": kind, "level": level, "weights_removed": round(removed, 4),
                     "test_acc_before_ft": round(acc_before, 4), "test_acc_after_ft": round(acc_after, 4),
                     "params": count_params(model), "layer_sparsity": json.dumps(layer_sparsity(model))})
        print(rows[-1])
        if name:
            save_model(model, name)
            save_metrics(name, model_metrics(model, acc_after))
            model.to(device)
        pd.DataFrame(rows).to_csv(RESULTS / "pruning_curves.csv", index=False)

    for scope in ["global", "layer"]:
        for s in p["sparsities"]:
            if scope == "layer" and s == 0:
                continue                      # identical to global at 0
            set_seeds()
            model = unstructured(load_model("baseline").to(device), s, scope)
            before = evaluate(model, loaders[2], device)
            hist = train(model, loaders, p["finetune_epochs"], p["finetune_lr"], device, f"{scope} {s}")
            make_permanent(model)
            name = ("dense_finetuned" if s == 0 else
                    f"unstructured_{scope}_{round(s * 100)}" if s in (0.9, 0.95) else None)
            record("unstructured_" + scope if s else "dense_finetuned", s, model, before, hist, name)

    for frac in p["filter_fractions"]:
        set_seeds()
        model = structured(load_model("baseline"), frac).to(device)
        before = evaluate(model, loaders[2], device)
        hist = train(model, loaders, p["finetune_epochs"], p["finetune_lr"], device, f"structured {frac}")
        record("structured", frac, model, before, hist, f"structured_{round(frac * 100)}")

    df = pd.DataFrame(rows)
    print("\n" + df.drop(columns="layer_sparsity").to_string(index=False))

    base_acc = json.loads((RESULTS / "models.json").read_text())["baseline"]["test_acc"]
    dense_ft = df[df["method"] == "dense_finetuned"]
    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {"unstructured_global": ("o", "C0", "global unstructured"),
              "unstructured_layer": ("s", "C1", "layer-wise unstructured"),
              "structured": ("^", "C2", "structured (filters, L2)")}
    for method, (mk, col, label) in styles.items():
        d = pd.concat([dense_ft, df[df["method"] == method]]).sort_values("weights_removed")
        ax.plot(d["weights_removed"], d["test_acc_after_ft"], marker=mk, color=col,
                label=f"{label}, after 3-epoch fine-tune")
        ax.plot(d["weights_removed"], d["test_acc_before_ft"], marker=mk, color=col, ls=":",
                alpha=0.6, label=f"{label}, before fine-tune")
    for _, r in df[df["method"] == "structured"].iterrows():
        ax.annotate(f"{int(r['level'] * 100)}% filters", (r["weights_removed"], r["test_acc_after_ft"]),
                    textcoords="offset points", xytext=(5, -12), fontsize=8, color="C2")
    ax.axhline(base_acc, color="gray", ls="--", lw=1, label=f"baseline ({base_acc:.3f})")
    ax.set_xlabel("Fraction of weights removed")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs sparsity")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "pruning_curves.png", dpi=150)
