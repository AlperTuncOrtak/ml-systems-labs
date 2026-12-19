# Lab 9: Benchmarking and Acceleration Concepts

## 1. Goal

Measure the Lab 7 Fashion-MNIST CNN in a controlled, repeatable way: latency percentiles instead of a single number, throughput and thread scaling, a roofline-style check of what limits the CPU, energy and carbon estimates, and a PyTorch vs ONNX Runtime comparison judged against run-to-run variation.

## 2. Protocol

The protocol was written before measuring: [`protocol.md`](protocol.md). In short:

- **Workload:** single-sample inference of the Lab 7 baseline CNN (997,434 parameters, 60.1 MFLOPs per image).
- **Metrics:** latency p50, p95 and p99, plus throughput.
- **Measurement:** seed 42, 10 timed warm-up calls (kept, to show the cold start), then 100 timed calls. Timer is `time.perf_counter`. CPU, 1 thread unless the experiment varies threads, `inference_mode`.
- **Conditions:** laptop plugged in, Low Power Mode off, other apps closed. These are recorded by `src/check_conditions.py` in `results/system.json`.
- **Decision rule for comparisons (fixed in advance):** a difference counts only if it is larger than 2 × the larger trial-to-trial standard deviation **and** Welch's t-test gives p < 0.05.

**Hardware:** MacBook Pro (Mac17,2), **Apple M5**, 10-core CPU (4 performance + 6 efficiency cores), 16 GB unified memory, macOS 26.6.2. Software: PyTorch 2.3.1, ONNX Runtime 1.18.0, CodeCarbon 2.4.2 (`results/versions.txt`).

**The protocol was enforced once.** The first session was started with the CPU already 29.5 % busy (load average 7.6, 86 % RAM used). `check_conditions.py` flagged it, and thread scaling and bandwidth in that session were visibly noisy. All results below come from a second session after closing apps: CPU 12.2 % busy, on AC power, "CONDITIONS OK".

## 3. Results

### Step 2: single-sample latency (`results/latency_summary.json`, `latency_calls.csv`)

The run used 5 trials, each in a **new Python process**, with 10 warm-up calls and 100 timed calls per trial (500 timed calls in total).

| p50 | p95 | p99 | max | mean ± std |
|---|---|---|---|---|
| **0.278 ms** | **0.290 ms** | **0.321 ms** | 0.394 ms | 0.280 ± 0.009 ms |

The trial medians were 0.276–0.282 ms, so the median differs by at most 2 % between processes.

**Cold start:**

| | Value |
|---|---|
| `import torch` + helpers | 618 ms (median of 5) |
| Loading the model from disk | 2.4 ms |
| First forward pass | 8.04 ms in trial 1, 0.51–0.56 ms in trials 2–5 |
| Second call | 0.291 ms |
| Warm-up calls 2–10 | 0.281 ms (already at steady state) |

![Latency](results/latency.png)

### Step 3: throughput vs batch size (`results/throughput.csv`, `results/nnpack_check.csv`)

| Batch | 1 thread: images/s | 10 threads: images/s |
|---|---|---|
| 1 | 3,666 | **6,242** |
| 2 | 3,445 | 5,468 |
| 4 | 3,663 | 4,950 |
| 8 | **3,866** | 5,560 |
| 16 | 1,702 | 1,926 |
| 32 | 1,935 | 2,133 |
| 64 | 2,041 | 2,325 |
| 128 | 2,074 | 2,278 |

Throughput **stops improving at batch 1–8 and then drops by 2.3× at batch 16**. A follow-up (`src/nnpack_check.py`, same protocol, 1 thread) shows why. For batches of 16 or more, PyTorch switches its CPU convolution to the NNPACK library. On this chip NNPACK is slower than the default path:

| Batch | NNPACK on (default): images/s | NNPACK off: images/s |
|---|---|---|
| 8 | 3,896 | 3,919 |
| 16 | 1,754 | **3,817** |
| 32 | 2,011 | **3,668** |
| 128 | 2,136 | **3,739** |

With NNPACK off, throughput is flat at about 3,700–3,900 images/s from batch 1 to 128. Batching does not help this CPU because one image already keeps the compute units busy (see step 5).

![Throughput](results/throughput.png)

### Step 4: thread scaling (`results/threads.csv`)

| Threads | Batch 1: p50 (ms) | Speedup | Batch 128: p50 (ms) | Speedup |
|---|---|---|---|---|
| 1 | 0.275 | 1.00 | 60.8 | 1.00 |
| 2 | 0.236 | 1.17 | 54.0 | 1.13 |
| 4 | 0.245 | 1.12 | 56.1 | 1.09 |
| 8 | 0.265 | 1.04 | 57.2 | 1.06 |
| 10 | 0.171 | 1.61 | 57.0 | 1.07 |

Ideal speedup at 10 threads would be 10×. The best measured value is 1.6×, and at batch 128 it is 1.07× (parallel efficiency 11 %). The batch-1 values are not monotonic and their p95 doubles with more threads, so they depend on how macOS schedules the threads onto P- and E-cores.

![Threads](results/threads.png)

### Step 5: roofline (`results/roofline.csv`, `roofline_classification.csv`, `hardware.yaml`)

**Peaks.**

- **Memory bandwidth: 153 GB/s**, published by Apple for the M5.
- **Compute:** Apple publishes no CPU FLOP/s figure for the M5. I used the closest published measurements, Uni Jena's FP32 microbenchmarks of the M4, which has the same 4P + 6E layout:
  - one matrix unit (SME) per CPU cluster: P-cluster 2,008 GFLOP/s, E-cluster 357 GFLOP/s, **2,365 GFLOP/s** in total;
  - vector (NEON) units of all cores: 704 GFLOP/s.
- **Ridge point:** 2,365 / 153 = **15.5 FLOP/byte**.

Matrix multiplication of n × n float32, FLOP = 2n³:

| n | 1 thread: GFLOP/s | 10 threads: GFLOP/s | Share of peak (10 threads) |
|---|---|---|---|
| 128 | 899 | 891 | 38 % |
| 256 | 1,167 | 1,297 | 55 % |
| 512 | 1,407 | 1,515 | 64 % |
| 1024 | 1,915 | **1,890** | **80 %** |
| 2048 | 1,871 | 1,836 | 78 % |

Element-wise add, bandwidth = 3 · 4 · N / time:

| N (floats) | Data touched | 1 thread: GB/s | 10 threads: GB/s |
|---|---|---|---|
| 16 K | 0.2 MiB | 118 | 115 |
| 64 K | 0.8 MiB | 118 | 77 |
| 256 K | 3 MiB | 114 | **288** |
| 1 M | 12 MiB | 116 | 167 |
| 4 M | 48 MiB | 120 | 116 |
| 16 M | 192 MiB | 113 | 102 |
| 64 M | 768 MiB | 114 | **114 (74 % of 153)** |

**Classification:**

| Workload | Arithmetic intensity (FLOP/byte) | Side of the ridge (15.5) | Achieved | Bound by |
|---|---|---|---|---|
| matmul n ≥ 256 | 43–341 (n/6) | right | 55–80 % of compute peak | **compute** |
| matmul n = 128 | 21 | right | 38 % | compute, but too small to fill the unit (call overhead) |
| add, N ≥ 4 M | 0.083 | far left | 66–76 % of bandwidth, 9–10 GFLOP/s | **memory** |
| add, N = 256 K–1 M | 0.083 | far left | above DRAM bandwidth | memory, but served from cache |
| CNN, batch 1 | ≈ 12 | left | 375 GFLOP/s (16 % of peak) | memory-side; mostly overhead |
| CNN, batch 128 | ≈ 61 (lower bound) | right | 137 GFLOP/s (6 % of peak) | neither roof is reached (NNPACK path) |

The CNN's intensity counts each weight once and each activation written and read once. It ignores the im2col buffers that convolution creates, so the real intensity is lower.

![Roofline](results/roofline.png)

### Step 6: energy and carbon (`results/energy.csv`, `results/codecarbon/emissions.csv`)

Measurement setup:

- CodeCarbon in offline mode with Poland's grid (**633 g CO₂eq/kWh**).
- CPU and GPU power were read from macOS `powermetrics`, which requires administrator rights.
- **Training run:** the Lab 7 baseline, 8 epochs on the Apple GPU (MPS), 440,000 images, test accuracy 91.97 %; the model is not saved.
- **Inference run:** the 10,000 test images one at a time on the CPU with 1 thread.

| Run | Duration | Energy | CPU / GPU / RAM energy | Above idle | CO₂eq | Per image |
|---|---|---|---|---|---|---|
| Idle | 15.0 s | 0.085 Wh | 0.048 / 0.000 / 0.037 Wh | — | 0.054 g | — |
| Training | 47.0 s | **0.348 Wh** | 0.114 / 0.167 / 0.067 Wh | 0.081 Wh | **0.220 g** | 0.79 µWh per training image |
| Inference | 3.27 s | **0.034 Wh** | 0.018 / 0.000 / 0.015 Wh | 0.015 Wh | **0.021 g** | 3.4 µWh per image |

**Why these are estimates, not measurements:**

1. **RAM is not measured.** CodeCarbon assumes a fixed 3 W per 8 GB (6 W here), whatever the workload.
2. **CPU and GPU power come from `powermetrics`.** It reports the chip's own model-based estimates, sampled once per second. A 3-second run gets only about 3 samples.
3. **Screen, SSD, fans, Wi-Fi and charger losses are not included.**
4. **About 75 % of the training run's energy is the laptop's idle draw.** The part caused by the model alone (0.081 Wh) depends on how idle is defined.
5. **The grid factor is an annual average for Poland.** The real intensity depends on the hour and on the electricity contract.
6. **Training emissions do not include the earlier experiments** (Labs 6–8) or the energy to make the hardware (embodied carbon, Reddi §18.3).

**Training vs inference (Reddi §18.3.4):** one training run costs the same energy as about 100,000 single-image inferences (0.348 Wh / 3.4 µWh). A model served to many users passes that point quickly, after which inference dominates the footprint. Per image, batch-1 CPU inference used 4× more energy than one training image on the GPU in batches of 128.

### Step 7: PyTorch vs ONNX Runtime (`results/runtime_compare.csv`, `runtime_trials.csv`)

The run used the same protocol (batch 1, CPU, 1 thread, 10 warm-up + 100 timed calls), with 10 trials per runtime and alternating which runtime went first. The table shows the mean ± std of the 10 trial medians.

| Model | PyTorch p50 (ms) | ORT p50 (ms) | ORT / PyTorch | Difference / (2 × spread) | Welch p | Verdict |
|---|---|---|---|---|---|---|
| Baseline | 0.2763 ± 0.0018 | 0.6138 ± 0.0010 | 2.22 | 93.7 | < 0.001 | **ORT slower** |
| Structured 50 % | 0.1519 ± 0.0002 | 0.1920 ± 0.0002 | 1.26 | 89.6 | < 0.001 | **ORT slower** |
| Distilled student | 0.1350 ± 0.0010 | 0.1417 ± 0.0002 | 1.05 | 3.5 | < 0.001 | **ORT slower** (small) |

p95 and p99 follow the same order. For example, for the baseline: PyTorch 0.289 / 0.304 ms against ORT 0.634 / 0.652 ms.

![Runtime comparison](results/runtime_compare.png)

## 4. Conclusions

1. **The latency of this model is stable, and the cold start comes from Python, not the model.** p99 is only 15 % above p50 (0.321 vs 0.278 ms), and trial medians agree within 2 %. The first forward pass in a new process is about 2× slower. It was 29× slower in the very first process, probably because the library files were not yet in the OS file cache. From the second call on, every call is at steady state, so 10 warm-up calls are more than enough. The real cold-start cost is importing PyTorch (618 ms), more than 2,000 inferences. A deployed service should load once and stay running.
2. **Batching does not raise throughput on this CPU.** Throughput is highest at batch 1–8. It dropped by 2.3× at batch 16 because PyTorch switches to NNPACK for batches of 16 or more, and NNPACK is slower than the default path on the M5. Turning NNPACK off restored about 3,700 images/s at every batch size. This shows why a benchmark has to sweep its parameters: one value of the batch size would have given a misleading picture.
3. **More threads barely help (1.07× at batch 128), and the roofline explains why.**
   - **Memory:** one thread already reaches the full memory bandwidth (114 GB/s with 1 thread and with 10).
   - **Compute:** matrix multiplication runs on the cluster's single shared matrix unit, which one core can already keep busy (1,871 GFLOP/s with 1 thread vs 1,836 with 10).
   - Extra threads add neither memory bandwidth nor matrix throughput, only scheduling overhead. On a CPU with only vector units, thread scaling would look very different.
4. **Matrix multiplication is compute-bound and element-wise add is memory-bound.**
   - Large matmuls reach 78–80 % of the published compute peak; small ones (n = 128) only 38 %, because fixed per-call cost dominates.
   - The add does 1 FLOP per 12 bytes. It reaches 74 % of the published DRAM bandwidth when the data does not fit in cache. At 3–12 MiB the data stays in the on-chip cache and the measured "bandwidth" (up to 288 GB/s) exceeds the DRAM limit.
   - The CNN itself reaches only 6–16 % of its roof: at these sizes, per-layer overhead and NNPACK dominate, not the hardware limit.
5. **Energy numbers are useful for comparing runs on the same machine, not as absolute values.** One training run was about 0.35 Wh and 0.22 g CO₂eq, one pass over the test set 0.034 Wh and 0.021 g. Most of both is the laptop's idle draw, and RAM power is a fixed assumption. The comparison does hold: inference overtakes training after about 100,000 requests.
6. **ONNX Runtime was slower than PyTorch for all three models, and the difference is larger than run-to-run variation.** Even the smallest difference (5 %, distilled student) is 3.5 × the threshold of the rule written in advance, because the trial medians vary by less than 1 %. Lab 8 measured the same models once each and could not have told whether that 5 % was real. With 10 alternating trials it is. The likely cause is that this PyTorch build sends convolutions and linear layers to Apple's own math library (using the matrix unit), while ONNX Runtime's default CPU kernels do not use it.

## 5. Limitations

- One machine, one session. Results apply to the Apple M5 with these library versions.
- macOS decides which cores run each thread. Its scheduling, CPU temperature and clock speed could not be controlled or recorded.
- The published compute peak is not Apple's own number: it is an M4 microbenchmark used as the closest published figure. The M5's clocks may differ.
- The CNN's arithmetic intensity is a lower-bound traffic estimate, without im2col buffers or caches.
