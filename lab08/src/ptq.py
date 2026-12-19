"""Steps 2 and 3: post-training dynamic and static quantization of the Lab 7 baseline,
plus static quantization calibrated on non-representative data."""
import json

import pandas as pd
import torch

from common import (ENGINE, RESULTS, calibration_images, dynamic_quantize, evaluate_cpu,
                    get_loaders, latency, load_model, save_variant, size_kb, static_quantize)


def describe(name, model, test_loader, **extra):
    lat1, lat128 = latency(model)
    d = {"test_acc": round(evaluate_cpu(model, test_loader), 4), "size_kb": round(size_kb(model), 1),
         "latency_b1_ms": lat1, "latency_b128_per_image_ms": lat128, "backend": ENGINE, **extra}
    save_variant(name, d)
    print(name, json.dumps(d))
    return d


if __name__ == "__main__":
    print(f"quantization backend: {ENGINE} (supported: {torch.backends.quantized.supported_engines})")
    train_loader, _, test_loader = get_loaders()
    base = load_model("baseline").eval()
    describe("baseline_fp32", base, test_loader)
    describe("baseline_dynamic", dynamic_quantize(base), test_loader)

    calib = calibration_images(train_loader.dataset, 500)
    describe("baseline_static", static_quantize(base, calib), test_loader,
             calibration="500 random training images")

    # what happens when the calibration data does not look like the real inputs
    labels = torch.tensor([train_loader.dataset[i][1] for i in range(min(5000, len(train_loader.dataset)))])
    one_class = torch.stack([train_loader.dataset[int(i)][0]
                             for i in (labels == 1).nonzero().flatten()[:500]])     # 500 trousers
    noise = torch.randn(500, 1, 28, 28) * 3                                          # wider than real data
    dark = torch.full((500, 1, 28, 28), -0.2860 / 0.3530)                            # all-black images
    rows = []
    for label, data in [("500 random training images", calib), ("500 images of one class (trouser)", one_class),
                        ("500 all-black images", dark), ("500 Gaussian-noise images (std 3)", noise)]:
        q = static_quantize(base, data)
        rows.append({"calibration_data": label, "test_acc": round(evaluate_cpu(q, test_loader), 4)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(RESULTS / "calibration_study.csv", index=False)
