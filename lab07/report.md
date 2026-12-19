# Lab 7: Compression: Pruning and Distillation

## 1. Goal

Train an oversized CNN on Fashion-MNIST, compress it with unstructured (global and per-layer) and structured magnitude pruning, check whether the smaller or sparser models are actually faster and smaller on disk, train a ~100k-parameter student with and without knowledge distillation, and compare all models across the Chapter 9 efficiency pillars: data, model, compute and energy.

## 2. Method

- **Environment:** same pinned environment as Lab 1 (`results/versions.txt`). Training on the Apple GPU (MPS) to keep about 60 training epochs practical; all latency measurements on CPU with 1 thread (median of 200 runs at batch 1 and 30 runs at batch 128), as in Labs 1–3. Seed 42.
- **Data:** Fashion-MNIST, `ToTensor` + `Normalize((0.2860,), (0.3530,))`, seeded 55,000 / 5,000 / 10,000 train / validation / test split, batch 128, 1 DataLoader worker (Lab 6).
- **Models** (`src/common.py`): one CNN class, 3 × (3×3 conv, padding 1, two 2×2 max-pools) + 2 linear layers.
  - Baseline / teacher: channels 32-64-128, hidden 144: **997,434 parameters**, 60.1 MFLOPs per image. Adam, lr 1e-3, 8 epochs.
  - Student: channels 16-32-32, hidden 56: **102,482 parameters**, 11.2 MFLOPs. Adam, lr 1e-3, 8 epochs.
- **Unstructured pruning** (`src/prune.py`): `torch.nn.utils.prune` with L1 (absolute value) magnitude on all conv and linear weights, either **globally** (one threshold over all layers) or **per layer** (the same fraction in every layer), at sparsity 0, 0.25, 0.5, 0.75, 0.9, 0.95. Each pruned model is fine-tuned for 3 epochs (Adam, lr 5e-4) with the mask fixed, then the mask is made permanent. Sparsity 0 is the dense baseline fine-tuned the same way, as a control.
- **Structured pruning:** in each conv layer, the 10 %, 25 % or 50 % of filters with the smallest L2 norm are removed and the network is **rebuilt as a smaller dense CNN** (the matching input channels of the next layer and input columns of `fc1` are removed too), then fine-tuned for 3 epochs.
- **Size** (`src/latency_size.py`): `torch.save` of the dense state dict; the same weights in CSR format (int32 indices, float32 values); and the dense file compressed with gzip.
- **Sparse kernel benchmark:** the largest layer, `fc1` (144 × 6,272, 90 % of all weights), pruned to 0–99 % sparsity, timed as a dense matmul vs a CSR sparse matmul (`torch.sparse.mm`), 1 thread.
- **Distillation** (`src/distill.py`): loss = α · CE(student, labels) + (1 − α) · T² · KL, with T = 4 and α = 0.5. The KL term is implemented as `F.kl_div(log_softmax(student/T), softmax(teacher/T))`, i.e. the standard Hinton formulation with the teacher's softened distribution as the target. The plain and distilled students start from the same weights and see the data in the same order.
- **Energy:** estimated, not measured: per-image CPU time at batch 128 × an assumed 5 W for one active performance core. It is useful for comparing models, not as an absolute value.

## 3. Results

### Baseline (Step 1)

Test accuracy **91.97 %**, 997,434 parameters, 3,899 KB on disk, 60.1 MFLOPs, latency 0.281 ms at batch 1 and 0.512 ms per image at batch 128 (CPU, 1 thread). Training took 50.6 s on MPS.

### Pruning (Step 2, `results/pruning_curves.csv`)

| Method | Level | Weights removed | Test acc before fine-tune | Test acc after fine-tune |
|---|---|---|---|---|
| Dense, fine-tuned (control) | 0 | 0 % | 91.97 % | **92.85 %** |
| Global unstructured | 0.25 / 0.5 / 0.75 | 25 / 50 / 75 % | 91.98 / 91.99 / 91.09 % | 92.78 / 92.91 / 92.76 % |
| Global unstructured | 0.9 | 90 % | 85.77 % | 92.78 % |
| Global unstructured | 0.95 | 95 % | 76.76 % | 92.48 % |
| Layer-wise unstructured | 0.25 / 0.5 / 0.75 | 25 / 50 / 75 % | 91.03 / 86.37 / 75.60 % | 92.68 / 93.17 / 92.80 % |
| Layer-wise unstructured | 0.9 | 90 % | 16.98 % | 91.18 % |
| Layer-wise unstructured | 0.95 | 95 % | 17.42 % | 87.18 % |
| Structured (filters) | 10 % | 10.9 % | 91.42 % | 92.35 % |
| Structured (filters) | 25 % | 26.7 % | 90.16 % | 92.12 % |
| Structured (filters) | 50 % | 52.2 % | 82.08 % | 92.44 % |

At 90 % global sparsity, the per-layer sparsity was conv1 12.9 %, conv2 63.6 %, conv3 70.7 %, fc1 92.2 %, fc2 63.2 %.

![Accuracy vs sparsity](results/pruning_curves.png)

### Latency and size (Step 3, `results/latency_size.csv`, `results/sparse_kernel.csv`)

| Model | Test acc | Non-zero params | Dense .pt (KB) | CSR (KB) | gzip (KB) | MFLOPs executed / non-zero | Latency b1 (ms) | Per image at b128 (ms) | Speed-up b1 / b128 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 91.97 % | 997,434 | 3,899 | 7,798 | 3,623 | 60.1 / 60.1 | 0.281 | 0.512 | 1.00 / 1.00 |
| Global 90 % | 92.78 % | 100,084 | 3,899 | 787 | 663 | 60.1 / 19.5 | 0.297 | 0.510 | 0.95 / 1.00 |
| Global 95 % | 92.48 % | 50,231 | 3,899 | 398 | 451 | 60.1 / 12.1 | 0.298 | 0.516 | 0.94 / 0.99 |
| Layer-wise 90 % | 91.18 % | 100,084 | 3,899 | 787 | 673 | 60.1 / 6.0 | 0.299 | 0.521 | 0.94 / 0.98 |
| Layer-wise 95 % | 87.18 % | 50,230 | 3,899 | 398 | 457 | 60.1 / 3.0 | 0.293 | 0.518 | 0.96 / 0.99 |
| Structured 10 % | 92.35 % | 888,665 | 3,475 | 6,948 | 3,226 | 49.3 / 49.3 | 0.297 | 0.409 | 0.95 / 1.25 |
| Structured 25 % | 92.12 % | 731,194 | 2,859 | 5,718 | 2,656 | 34.2 / 34.2 | 0.225 | 0.328 | 1.25 / 1.56 |
| Structured 50 % | 92.44 % | 476,474 | 1,864 | 3,728 | 1,734 | 15.6 / 15.6 | 0.154 | 0.185 | **1.82 / 2.77** |

`fc1` alone, dense matmul vs CSR sparse matmul (1 thread):

| fc1 sparsity | Dense, b1 (ms) | CSR, b1 (ms) | Sparse speed-up, b1 | Dense, b128 (ms) | CSR, b128 (ms) | Sparse speed-up, b128 |
|---|---|---|---|---|---|---|
| 0 % | 0.0071 | 5.40 | 0.0013× | 0.202 | 12.39 | 0.016× |
| 50 % | 0.0074 | 2.56 | 0.0029× | 0.216 | 6.48 | 0.033× |
| 75 % | 0.0075 | 1.28 | 0.0058× | 0.191 | 3.40 | 0.056× |
| 90 % | 0.0073 | 0.51 | 0.014× | 0.192 | 1.39 | 0.14× |
| 95 % | 0.0074 | 0.26 | 0.029× | 0.190 | 0.71 | 0.27× |
| 99 % | 0.0072 | 0.16 | 0.045× | 0.277 | 0.15 | **1.85×** |

![Latency and size](results/latency_size.png)

### Distillation (Step 4, `results/distillation.csv`)

| Model | Test acc | Params | Size (KB) | MFLOPs | Latency b1 (ms) | Per image at b128 (ms) | Training time (s) |
|---|---|---|---|---|---|---|---|
| Teacher (baseline) | 91.97 % | 997,434 | 3,899 | 60.1 | 0.281 | 0.512 | 50.6 |
| Student, plain | **91.73 %** | 102,482 | 403 | 11.2 | 0.159 | 0.162 | 18.3 |
| Student, distilled | 91.33 % | 102,482 | 403 | 11.2 | 0.159 | 0.163 | 30.2 |

![Distillation](results/distillation.png)

### Efficiency pillars (Step 5, `results/pillars.csv`)

| Model | Test acc | Data: training sample passes | Model: params (non-zero) | Model: size dense / CSR (KB) | Compute: MFLOPs executed / non-zero | Compute: latency b1 (ms) | Compute: per image at b128 (ms) | Energy: est. mJ per image |
|---|---|---|---|---|---|---|---|---|
| Baseline (teacher) | 91.97 % | 440,000 | 997,434 | 3,899 / 7,798 | 60.1 / 60.1 | 0.281 | 0.512 | 2.56 |
| Global unstructured 90 % + FT | 92.78 % | 605,000 | 997,434 (100,084) | 3,899 / **787** | 60.1 / 19.5 | 0.297 | 0.510 | 2.55 |
| Structured 50 % filters + FT | 92.44 % | 605,000 | 476,474 | 1,864 / 3,728 | 15.6 / 15.6 | 0.154 | 0.185 | 0.92 |
| Student, plain | 91.73 % | 440,000 | 102,482 | **403** / 806 | **11.2** / 11.2 | 0.159 | **0.162** | **0.81** |
| Student, distilled | 91.33 % | 880,000 (incl. 440,000 teacher passes) | 102,482 | 403 / 806 | 11.2 / 11.2 | 0.159 | 0.163 | 0.82 |

Data passes for pruned models include the baseline's 8 epochs plus 3 fine-tuning epochs; for the distilled student they include the teacher's forward passes.

## 4. Conclusions

1. **The oversized model is heavily redundant.** Global magnitude pruning removed 90 % of the weights with no accuracy loss after fine-tuning (92.78 % vs 92.85 % for the dense model fine-tuned for the same 3 epochs) and 95 % with a 0.4-point loss. The fair reference is the fine-tuned dense model, not the original baseline: 3 extra epochs alone gained 0.9 points.
2. **Global beats layer-wise at high sparsity because layers are not equally important.** Global pruning keeps the small, important first conv layer almost intact (12.9 % pruned at 90 % overall) and takes most weights from `fc1`, which holds 90 % of the parameters. Layer-wise pruning forces 90 % sparsity onto every layer, including conv1's 320 weights: accuracy collapsed to 17 % before fine-tuning and recovered only to 91.2 % (87.2 % at 95 %).
3. **Unstructured sparsity reduces storage, not latency.** At 90 % sparsity the CSR file is 5× smaller (787 vs 3,899 KB) and gzip of the dense file almost as small (663 KB), but CSR is 2× larger than dense for a dense model, because each value needs a 4-byte index (break-even at 50 % sparsity). Latency did not change at all (0.94–1.00×): the pruned weights are still stored as zeros in dense tensors, and the dense CPU kernels multiply them like any other number. Even a real sparse kernel does not help on this CPU: CSR matmul on `fc1` is 70× slower than dense at 90 % sparsity at batch 1, and beats dense only at 99 % sparsity at batch 128 (1.85×). Dense kernels use the vector units, cache and memory bandwidth in long regular blocks (Apple's BLAS is very fast here: 7 µs for `fc1`), while sparse kernels read irregular indices, cannot vectorise well and have per-row overhead. The FLOP count also hides this: global pruning cuts non-zero FLOPs to 19.5 M, but 60 M are still executed.
4. **Structured pruning gives real speed-ups because the model really becomes smaller.** Removing 50 % of the filters halves the parameters and cuts executed FLOPs by 3.9× (60.1 → 15.6 M), giving 1.82× lower latency at batch 1 and 2.77× at batch 128, with 92.44 % accuracy. No sparse format or special kernel is needed.
5. **Distillation did not help in this setting, and the plain student was already enough.** The plain student reached 91.73 % with 10× fewer parameters, 5.3× fewer FLOPs and 1.8–3.2× lower latency than the teacher, only 0.24 points below it. The distilled student reached 91.33 %, slightly worse, at 1.65× the training time and double the data passes (the teacher runs on every batch). The likely reason is that the teacher is barely better than the student, so its soft targets carry little extra information; with only 8 epochs, the softened KD target also gives a weaker training signal than the hard labels. Distillation pays off when the teacher is clearly stronger than what the student can reach on its own.
6. **Across the four pillars, the plain student is the most efficient model here,** best on model size, compute and estimated energy, with the least training data. Structured pruning is the best way to compress an existing large model for speed; global unstructured pruning is the best for storage and accuracy but needs a sparse format on disk and gives no speed-up on a CPU.
