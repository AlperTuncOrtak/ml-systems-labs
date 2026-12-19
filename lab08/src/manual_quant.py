"""Step 1: quantize one weight tensor by hand (symmetric, zero-point 0) at 8, 4 and 2 bits,
per-tensor vs per-channel, and measure the reconstruction error. As an extra check, the same
weight-only quantization is applied to every layer and the model's test accuracy is measured."""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import RESULTS, evaluate_cpu, get_loaders, lab07, load_model

BITS = [8, 4, 2]


def quantize(w, bits, per_channel):
    """Symmetric quantization: scale = max|w| / qmax, zero-point 0, q = clamp(round(w / scale))."""
    qmax = 2 ** (bits - 1) - 1                     # 127, 7, 1
    if per_channel:                                # one scale per output channel (dim 0)
        max_abs = w.abs().flatten(1).max(dim=1).values.view(-1, *[1] * (w.dim() - 1))
    else:
        max_abs = w.abs().max()
    scale = max_abs / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale, q.float() * scale             # integers, scale(s), reconstruction


if __name__ == "__main__":
    model = load_model("baseline")
    W = model.conv3.weight.detach()                # 128 x 64 x 3 x 3 = 73,728 weights
    var = W.var().item()
    rows = []
    for bits in BITS:
        for per_channel in [False, True]:
            q, scale, W_hat = quantize(W, bits, per_channel)
            err = W - W_hat
            mse = err.pow(2).mean().item()
            rows.append({"bits": bits, "scaling": "per-channel" if per_channel else "per-tensor",
                         "levels_used": int(q.unique().numel()), "mse": mse,
                         "sqnr_db": round(10 * torch.log10(torch.tensor(var / mse)).item(), 2),
                         "max_abs_error": round(err.abs().max().item(), 6),
                         "weights_rounded_to_zero_pct": round(100 * (q == 0).float().mean().item(), 1)})
    tensor_df = pd.DataFrame(rows)
    tensor_df.to_csv(RESULTS / "manual_quant_tensor.csv", index=False)
    print(f"conv3.weight {tuple(W.shape)}, max|w| = {W.abs().max():.4f}, var = {var:.3e}")
    print(tensor_df.to_string(index=False))

    # same scheme on every conv/linear weight (weight-only), effect on test accuracy
    test_loader = get_loaders()[2]
    acc_rows = [{"bits": 32, "scaling": "float32", "test_acc": round(evaluate_cpu(model, test_loader), 4)}]
    for bits in BITS:
        for per_channel in [False, True]:
            m = copy.deepcopy(model)
            with torch.no_grad():
                for layer in lab07.weight_layers(m):
                    layer.weight.copy_(quantize(layer.weight, bits, per_channel)[2])
            acc_rows.append({"bits": bits, "scaling": "per-channel" if per_channel else "per-tensor",
                             "test_acc": round(evaluate_cpu(m, test_loader), 4)})
    acc_df = pd.DataFrame(acc_rows)
    acc_df.to_csv(RESULTS / "manual_quant_accuracy.csv", index=False)
    print("\nAll weights quantized (weight-only), test accuracy:\n" + acc_df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for scaling, mk in [("per-tensor", "o"), ("per-channel", "s")]:
        d = tensor_df[tensor_df["scaling"] == scaling]
        axes[0].plot(d["bits"], d["mse"], marker=mk, label=scaling)
        a = acc_df[acc_df["scaling"] == scaling]
        axes[1].plot(a["bits"], a["test_acc"], marker=mk, label=scaling)
    axes[0].set_yscale("log")
    axes[0].set_title("conv3 weight: reconstruction MSE")
    axes[1].axhline(acc_df.iloc[0]["test_acc"], color="gray", ls="--", lw=1, label="float32")
    axes[1].set_title("All weights quantized: test accuracy")
    for ax in axes[:2]:
        ax.set_xticks(BITS)
        ax.set_xlabel("Bits")
        ax.grid(alpha=0.3)
        ax.legend()
    w = W.flatten().numpy()
    axes[2].hist(w, bins=150, color="C7")
    s4 = W.abs().max().item() / 7
    for k in range(-7, 8):
        axes[2].axvline(k * s4, color="C3", lw=0.6, alpha=0.7)
    axes[2].set_yscale("log")
    axes[2].set_title("conv3 weights with the 15 per-tensor 4-bit levels")
    fig.tight_layout()
    fig.savefig(RESULTS / "manual_quant.png", dpi=150)
