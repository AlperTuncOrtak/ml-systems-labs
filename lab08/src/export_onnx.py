"""Step 4: export to ONNX, check the outputs match PyTorch within 1e-4, measure ONNX Runtime latency."""
import inspect

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from common import LAB, RESULTS, evaluate_cpu, get_loaders, latency, load_model, time_ms

TOL = 1e-4
MODELS = ["baseline", "structured_50", "student_distilled"]

if __name__ == "__main__":
    out_dir = LAB / "onnx"
    out_dir.mkdir(exist_ok=True)
    test_loader = get_loaders()[2]
    x_test = torch.cat([x for x, _ in test_loader])
    y_test = torch.cat([y for _, y in test_loader])
    rows = []
    for name in MODELS:
        model = load_model(name).eval()
        path = out_dir / f"{name}.onnx"
        kwargs = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), opset_version=17,
                          input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, **kwargs)
        onnx.checker.check_model(onnx.load(str(path)))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        run = lambda x: sess.run(None, {"input": x})[0]

        with torch.inference_mode():
            ref = model(x_test).numpy()
        got = np.concatenate([run(x_test[i:i + 1000].numpy()) for i in range(0, len(x_test), 1000)])
        max_diff = float(np.abs(ref - got).max())
        ort_acc = float((got.argmax(1) == y_test.numpy()).mean())
        pt_b1, pt_b128 = latency(model)
        ort_b1 = time_ms(run, np.random.randn(1, 1, 28, 28).astype(np.float32), 300)
        ort_b128 = time_ms(run, np.random.randn(128, 1, 28, 28).astype(np.float32), 30) / 128
        rows.append({"model": name, "onnx_kb": round(path.stat().st_size / 1024, 1),
                     "max_abs_diff_vs_pytorch": f"{max_diff:.2e}", "within_1e-4": max_diff < TOL,
                     "pytorch_test_acc": round(evaluate_cpu(model, test_loader), 4),
                     "onnx_test_acc": round(ort_acc, 4),
                     "pytorch_b1_ms": pt_b1, "onnxruntime_b1_ms": round(ort_b1, 4),
                     "pytorch_b128_per_image_ms": pt_b128,
                     "onnxruntime_b128_per_image_ms": round(ort_b128, 4)})
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "onnx_validation.csv", index=False)
    print("\n" + df.to_string(index=False))
