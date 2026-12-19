"""Step 7: PyTorch vs ONNX Runtime under the same protocol (batch 1, CPU, 1 thread, 10 warm-up +
100 timed calls), 10 independent trials alternating which runtime goes first."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from scipy import stats

from common import QUICK, REPO, RESULTS, lab07, measure, pct, sample_input, set_seeds

MODELS = ["baseline", "structured_50", "student_distilled"]
N_TRIALS = 3 if QUICK else 10
ONNX_DIR = REPO / "lab08" / "onnx"
torch.set_num_threads(1)
set_seeds()
x = sample_input(1)
xn = x.numpy()


def onnx_session(name, model):
    path = ONNX_DIR / f"{name}.onnx"
    if not path.exists():                                    # lab08/onnx is git-ignored
        ONNX_DIR.mkdir(exist_ok=True)
        torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


trial_rows, calls = [], []
for name in MODELS:
    model = lab07.load_model(name).cpu().eval()
    sess = onnx_session(name, model)
    inp = sess.get_inputs()[0].name
    assert np.abs(sess.run(None, {inp: xn})[0] - model(x).detach().numpy()).max() < 1e-4
    fns = {"PyTorch": lambda: model(x), "ONNX Runtime": lambda: sess.run(None, {inp: xn})}
    with torch.inference_mode():
        for k in range(N_TRIALS):
            order = ["PyTorch", "ONNX Runtime"] if k % 2 == 0 else ["ONNX Runtime", "PyTorch"]
            for rt in order:
                _, reps = measure(fns[rt])
                trial_rows.append({"model": name, "trial": k + 1, "runtime": rt, "first": rt == order[0],
                                   "p50_ms": pct(reps, 50), "p95_ms": pct(reps, 95), "p99_ms": pct(reps, 99)})
                calls += [{"model": name, "runtime": rt, "trial": k + 1, "ms": v} for v in reps]
tr = pd.DataFrame(trial_rows)
tr.round(5).to_csv(RESULTS / "runtime_trials.csv", index=False)
calls = pd.DataFrame(calls)

summary = []
for name in MODELS:
    a = tr[(tr.model == name) & (tr.runtime == "PyTorch")].p50_ms.to_numpy()
    b = tr[(tr.model == name) & (tr.runtime == "ONNX Runtime")].p50_ms.to_numpy()
    ca = calls[(calls.model == name) & (calls.runtime == "PyTorch")].ms
    cb = calls[(calls.model == name) & (calls.runtime == "ONNX Runtime")].ms
    diff = b.mean() - a.mean()
    spread = max(a.std(ddof=1), b.std(ddof=1))
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    real = abs(diff) > 2 * spread and p < 0.05
    summary.append({
        "model": name,
        "pytorch_p50_mean_ms": a.mean(), "pytorch_p50_trial_std_ms": a.std(ddof=1),
        "ort_p50_mean_ms": b.mean(), "ort_p50_trial_std_ms": b.std(ddof=1),
        "pytorch_p95_ms": pct(ca, 95), "pytorch_p99_ms": pct(ca, 99),
        "ort_p95_ms": pct(cb, 95), "ort_p99_ms": pct(cb, 99),
        "ort_minus_pytorch_ms": diff, "ort_over_pytorch": b.mean() / a.mean(),
        "diff_over_2x_spread": abs(diff) / (2 * spread), "welch_p": p,
        "verdict": ("ONNX Runtime slower" if diff > 0 else "ONNX Runtime faster") if real
        else "no difference beyond run-to-run variation"})
sm = pd.DataFrame(summary)
sm.round(5).to_csv(RESULTS / "runtime_compare.csv", index=False)
pd.set_option("display.width", 250)
print(sm.round(4).to_string(index=False))

fig, ax = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 4.3))
for a_, name in zip(np.atleast_1d(ax), MODELS):
    d = tr[tr.model == name]
    for i, rt in enumerate(["PyTorch", "ONNX Runtime"]):
        v = d[d.runtime == rt].p50_ms
        a_.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.08, 0.08, len(v)), v,
                   alpha=0.7, label=rt)
        a_.errorbar(i + 0.25, v.mean(), yerr=v.std(ddof=1), fmt="k_", capsize=6, ms=14)
    verdict = sm[sm.model == name].verdict.iloc[0]
    a_.set(xticks=[0, 1], xticklabels=["PyTorch", "ONNX Runtime"], xlim=(-0.5, 1.6),
           ylabel="Trial median latency (ms)", title=f"{name}\n{verdict}")
    a_.title.set_fontsize(9)
    a_.grid(alpha=0.3, axis="y")
fig.suptitle(f"Batch 1, CPU, 1 thread, {N_TRIALS} trials x 100 calls (mean ± 1 std of trial medians)")
fig.tight_layout()
fig.savefig(RESULTS / "runtime_compare.png", dpi=150)
print("saved runtime_compare.png")
