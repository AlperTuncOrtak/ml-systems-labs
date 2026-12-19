"""Follow-up to step 3: is the throughput drop between batch 8 and 16 caused by PyTorch switching
its CPU convolution to NNPACK, which it only uses for batches of 16 or more?
Same protocol (10 warm-up + 100 timed calls, 1 thread), with NNPACK on (default) and off."""
import pandas as pd
import torch

from common import RESULTS, load_baseline, measure, pct, sample_input, set_seeds

set_seeds()
torch.set_num_threads(1)
model = load_baseline()
rows = []
with torch.inference_mode():
    for enabled in [True, False]:
        with torch.backends.nnpack.flags(enabled=enabled):
            for b in [8, 16, 32, 128]:
                x = sample_input(b)
                _, reps = measure(lambda: model(x))
                p50 = pct(reps, 50)
                rows.append({"nnpack": enabled, "batch": b, "p50_ms": round(p50, 4),
                             "images_per_s": round(b * 1000 / p50, 1)})
df = pd.DataFrame(rows)
df.to_csv(RESULTS / "nnpack_check.csv", index=False)
print("NNPACK available:", torch.backends.nnpack.is_available())
print(df.to_string(index=False))
