# Lab 8: Quantization and Export

## 1. Goal

Quantize a weight tensor by hand and measure the error at different bit widths; apply post-training dynamic and static quantization; export to ONNX and check numerical agreement; combine pruning and distillation from Lab 7 with quantization, choose a deployment variant for each target; and commit the first project milestone (data pipeline, trained baseline, `metrics.json`).

## 2. Method

- **Environment:** same pinned environment as Lab 1 (`results/versions.txt`), Apple Silicon MacBook Pro. All inference on CPU; latency = median of 300 runs at batch 1 and 30 runs at batch 128, 1 thread, after 10 warm-up calls. **Quantization backend: `qnnpack`** (Apple Silicon; the only engine available in this PyTorch build besides `none`).
- **Models:** from Lab 7: baseline CNN (997,434 parameters), structured-pruned CNN (50 % of filters removed, 476,474 parameters) and distilled student (102,482 parameters).
- **Manual quantization** (`src/manual_quant.py`): baseline `conv3.weight` (128 × 64 × 3 × 3 = 73,728 weights). Symmetric, zero-point 0: `scale = max|W| / qmax`, `q = clamp(round(W / scale), −qmax, qmax)`, `Ŵ = q · scale`, with qmax = 127 (8-bit), 7 (4-bit), 1 (2-bit). Per-tensor (one scale) vs per-channel (one scale per output filter). Error as MSE, SQNR = 10·log10(var(W) / MSE) and max absolute error. As an extra check, the same weight-only scheme was applied to every conv and linear layer and the model's test accuracy measured.
- **Dynamic quantization** (`src/ptq.py`): `torch.ao.quantization.quantize_dynamic` on `nn.Linear` layers (int8 weights, activations quantized at run time). PyTorch's dynamic quantization does not cover `Conv2d`, so the three convolutions stay float32.
- **Static quantization:** FX graph mode (`prepare_fx` / `convert_fx`) with the default `qnnpack` qconfig: int8 weights and activations everywhere. Calibrated on **500 random training images** (seed 42). For comparison it was also calibrated on 500 images of one class, 500 all-black images and 500 Gaussian-noise images.
- **ONNX** (`src/export_onnx.py`): `torch.onnx.export`, opset 17, dynamic batch axis, checked with `onnx.checker`, run with ONNX Runtime 1.18 (CPU, 1 thread). Agreement measured as the maximum absolute difference between PyTorch and ONNX Runtime logits on all 10,000 test images.
- **Variants** (`src/compare_variants.py`): 9 variants, checked against the Lab 1 latency and size budgets.

## 3. Results

### Manual quantization of conv3.weight (`results/manual_quant_tensor.csv`)

max|W| = 0.5145, var(W) = 4.42e-3.

| Bits | Scaling | Levels used | MSE | SQNR (dB) | Max abs error | Weights rounded to 0 |
|---|---|---|---|---|---|---|
| 8 | per-tensor | 164 | 1.37e-6 | 35.1 | 0.0020 | 2.6 % |
| 8 | per-channel | 251 | **3.46e-7** | **41.1** | 0.0020 | 1.2 % |
| 4 | per-tensor | 12 | 4.51e-4 | 9.9 | 0.0367 | 44.5 % |
| 4 | per-channel | 15 | **1.14e-4** | **15.9** | 0.0367 | 21.5 % |
| 2 | per-tensor | 3 | 4.55e-3 | −0.1 | 0.2569 | 99.8 % |
| 2 | per-channel | 3 | 3.45e-3 | 1.1 | 0.2499 | 91.6 % |

All weights of the model quantized the same way (`results/manual_quant_accuracy.csv`):

| Bits | float32 | Per-tensor | Per-channel |
|---|---|---|---|
| 8 | 91.97 % | 91.94 % | 91.94 % |
| 4 | | 91.14 % | 91.64 % |
| 2 | | 10.06 % | 29.75 % |

![Manual quantization](results/manual_quant.png)

### Post-training quantization of the baseline (`results/variants.json`, `results/calibration_study.csv`)

| Variant | Test acc | Size (KB) | Latency b1 (ms) | Per image at b128 (ms) |
|---|---|---|---|---|
| float32 | 91.97 % | 3,899 | 0.294 | 0.508 |
| Dynamic int8 (Linear only) | 91.97 % | 1,250 | 0.581 | 0.492 |
| Static int8 (500 training images) | 92.07 % | 982 | 1.041 | 0.528 |

| Calibration data for static quantization | Test acc |
|---|---|
| 500 random training images | **92.07 %** |
| 500 images of one class (trouser) | 92.05 % |
| 500 Gaussian-noise images (std 3) | 92.01 % |
| 500 all-black images | **74.08 %** |

### ONNX export (`results/onnx_validation.csv`)

| Model | ONNX file (KB) | Max abs diff vs PyTorch | Within 1e-4 | Test acc PyTorch / ONNX | Latency b1, PyTorch / ORT (ms) | Per image at b128, PyTorch / ORT (ms) |
|---|---|---|---|---|---|---|
| Baseline | 3,898 | 3.4e-5 | Yes | 91.97 / 91.97 % | 0.296 / 0.685 | 0.280 / 0.612 |
| Structured 50 % | 1,863 | 3.4e-5 | Yes | 92.44 / 92.44 % | 0.161 / 0.203 | 0.136 / 0.184 |
| Distilled student | 402 | 2.3e-5 | Yes | 91.33 / 91.33 % | 0.147 / 0.153 | 0.121 / 0.146 |

### Combined variants (`results/variants_table.csv`)

| Variant | Params | Test acc | Size (KB) | Latency b1 (ms) | Per image at b128 (ms) |
|---|---|---|---|---|---|
| Baseline (float32) | 997,434 | 91.97 % | 3,899 | 0.301 | 0.543 |
| Pruned (structured 50 %) | 476,474 | **92.44 %** | 1,864 | 0.175 | 0.187 |
| Distilled student | 102,482 | 91.33 % | 403 | **0.157** | 0.150 |
| Dynamic quant | 997,434 | 91.97 % | 1,250 | 0.599 | 0.503 |
| Static quant | 997,434 | 92.07 % | 982 | 1.152 | 0.529 |
| Pruned + static quant | 476,474 | 92.42 % | 473 | 0.666 | 0.146 |
| Distilled + static quant | 102,482 | 91.35 % | **108** | 0.561 | **0.115** |
| Pruned + dynamic quant | 476,474 | 92.43 % | 538 | 0.417 | 0.183 |
| Distilled + dynamic quant | 102,482 | 91.36 % | 146 | 0.347 | 0.149 |

Repeated latency measurements of the same model varied by up to about ±10 % at batch 1 and more at batch 128 (the float32 baseline gave 0.28–0.54 ms per image at batch 128 in different runs), so only large differences are meaningful.

![Variants](results/variants.png)

### Deployment choice (Lab 1 budgets)

| Target | Budget (latency / size) | Variants that fit | Choice |
|---|---|---|---|
| Cloud | ≤ 100 ms / ≤ 500 MB | all 9 | **Pruned + static quant**: lowest per-image time at batch 128 (0.146 ms) among the most accurate models, 92.42 %; throughput is what costs money in the cloud. |
| Edge | ≤ 50 ms / ≤ 50 MB | all 9 | **Pruned + static quant**: same accuracy, 4× smaller than the float32 pruned model (473 KB), fastest at batch processing. |
| Mobile | ≤ 20 ms / ≤ 10 MB | all 9 | **Pruned (structured 50 %), float32**: most accurate (92.44 %) and 0.175 ms at batch 1, which matters for one photo at a time; int8 is slower at batch 1 on this ARM CPU and 1.9 MB is well within budget. |
| TinyML | ≤ 10 ms / ≤ 100 KB, ≤ 256 KB RAM | none | **Distilled + static quant** is the closest: 107.7 KB as a PyTorch file, while its 102,482 int8 weights alone are 100.1 KB. It would need a microcontroller runtime (weights in flash, no Python) and a slightly smaller student or 4-bit weights to fit. |

## 4. Conclusions

1. **Per-channel scaling and 8 bits make weight quantization almost free; 2 bits destroy the model.** One scale for the whole tensor is set by its largest weight, so the many small weights fall into few levels: at 8 bits per-tensor used only 164 of 255 levels. Per-channel gives each filter its own scale: 4× lower MSE at 8 and 4 bits. At 8 bits the model lost 0.03 points, at 4 bits per-channel 0.33 points (per-tensor 0.83). At 2 bits there are only three levels (−s, 0, +s); per-tensor rounds 99.8 % of the weights to zero and the model drops to chance (10 %).
2. **Quantization shrinks the model as expected but did not speed it up on this CPU.** Static int8 is 4.0× smaller (982 vs 3,899 KB) and dynamic 3.1× (only the linear layers, which hold 90 % of the parameters, are quantized), with no accuracy loss. But at batch 1, dynamic was 2× and static 3.5× slower than float32. PyTorch's float32 path on Apple Silicon uses highly tuned kernels (Apple Accelerate / NNPACK), while `qnnpack` adds quantize, requantize and dequantize steps between layers and has fixed overhead per operator; for a model this small that overhead dominates. At batch 128 the int8 and float32 times were similar. A speed-up from int8 depends on the hardware and kernels (e.g. x86 `fbgemm` with VNNI, mobile NPUs, microcontrollers without a float unit), and it has to be measured, not assumed.
3. **The calibration set must look like real inputs, because it fixes the activation ranges.** Static quantization maps each activation to int8 with a scale chosen from the ranges seen during calibration. With all-black images, every activation is nearly constant, so the observed ranges are far too narrow; real images then saturate at the edges of the range, and accuracy fell to 74.08 %. One class or wide Gaussian noise still covered roughly the right ranges here, so the loss was small (0.02–0.06 points), but noise wastes resolution on values that never occur. Random training images represent the real distribution of inputs, including rare bright and dark regions, which is why they are the default.
4. **The ONNX export is numerically faithful.** All three models matched PyTorch within 3.4e-5 on every test image (requirement 1e-4) with identical accuracy. ONNX Runtime was not faster than PyTorch on this machine (2.3× slower for the baseline at batch 1, about equal for the small student), so the value of ONNX here is portability to other runtimes and hardware, not speed.
5. **Combining methods works best when each removes a different cost.** Structured pruning removes compute (fewer filters, 3.9× fewer FLOPs), quantization removes bytes (4× per weight), distillation gives a small architecture from the start. Pruned + static quant keeps the pruned model's 92.4 % at 473 KB; distilled + static quant is the smallest (108 KB) at 91.4 %. On this hardware, the lowest batch-1 latency still comes from the float32 small models.

## 5. Project milestone (`../project/`)

The project data pipeline (`project/src/data_pipeline.py`, following Lab 4) and the trained float32 baseline are committed:

- **Data pipeline:** ingestion of the raw arrays, 10 validation checks (all PASS: shapes, dtype, pixel range, labels, balanced classes with 6,000 / 1,000 images each, no blank images, no duplicates, no train/test overlap, no conflicting labels), the same seeded 55,000 / 5,000 split as the labs, normalisation computed on the training split only (mean 0.2856, std 0.3527), SHA256 manifest and data card.
- **Baseline** (`project/models/baseline_fp32.pt`, `project/metrics.json`): ProjectCNN, 1,676,650 parameters, 39.8 MFLOPs, trained 15 epochs (Adam, cosine schedule) on MPS in 124 s.

| Metric | Value | Target | Met |
|---|---|---|---|
| Test accuracy | 93.85 % | ≥ 92 % | Yes |
| Macro-F1 | 0.938 | | |
| Model size | 6.72 MB | ≤ 5 MB | **No** (expected; quantization is the next step) |
| Latency batch 1, median / p95 (CPU, 1 thread, 1,000 runs) | 0.36 / 0.52 ms | ≤ 50 ms | Yes |
| Weakest class | Shirt, 78.6 % | | |
