# Lab 9 benchmark protocol

Written before any Lab 9 measurement was taken. Every script in `src/` follows it, and `src/check_conditions.py` records the conditions at the start of the session (`results/system.json`).

## 1. What is measured (Reddi Ch. 12.4 benchmark components)

| Component | Choice |
|---|---|
| **Task / workload** | Single-sample inference: classify one 28 × 28 Fashion-MNIST image. |
| **Model** | Lab 7 baseline CNN (`lab07/models/baseline.pt`): 3 conv + 2 linear layers, 997,434 parameters, 60.1 MFLOPs per image, 91.97 % test accuracy. Fixed weights, no retraining. |
| **Input data** | A fixed random tensor of shape (1, 1, 28, 28), seed 42. Latency of this CNN does not depend on pixel values (no data-dependent branches), so real images are not needed for timing. Accuracy is not re-measured here. |
| **Metrics** | Latency per call in ms: p50, p95, p99 (not a single run, not the mean). Throughput in images/s for batch sizes 1–128. Speedup against 1 thread. Achieved GFLOP/s and GB/s. Energy (kWh) and emissions (g CO₂eq), as estimates. |
| **Hardware** | The author's MacBook Pro (Apple Silicon, arm64), CPU only for all latency and throughput numbers. The chip, core counts and memory are read from the system and saved. Training for the energy estimate runs on the Apple GPU (MPS), as in Labs 6–8. |
| **Software** | Python 3.11.8, PyTorch 2.3.1, ONNX Runtime 1.18.0, CodeCarbon 2.4.2 (pinned in `requirements.txt`; versions saved in `results/versions.txt`). Quantization not used. |

## 2. How it is measured

| Rule | Value |
|---|---|
| Seed | 42 (`torch.manual_seed`, NumPy, Python `random`) |
| Warm-up | 10 calls before measuring. Warm-up calls are timed and saved, not thrown away, so the cold start can be shown. |
| Repetitions | 100 timed calls per measurement |
| Independent trials | Latency: 5 trials, each a **new Python process** (true cold start). Runtime comparison: 10 trials, alternating which runtime goes first. |
| Timer | `time.perf_counter()` around one call (one forward pass or one `session.run`), wall-clock |
| Threads | 1 intra-op thread for latency and the runtime comparison (same as Labs 7–8; `torch.set_num_threads(1)`, ORT `intra_op_num_threads=1`). Varied only in the thread and throughput experiments. |
| Gradients | Off (`torch.inference_mode()`), model in `eval()` |
| Reported statistic | Percentiles of all timed calls; for comparisons, the median of each trial and its spread across trials |

## 3. Controlled conditions

Before the session:

1. Laptop **plugged in** to its charger; Low Power Mode **off**.
2. All other apps **closed** (browser, IDE indexing, chat apps, cloud sync). Only one terminal open.
3. Laptop on a hard surface, not running hot from earlier work; wait about a minute after closing apps.
4. Do not use the laptop while scripts run.
5. Run the scripts one after another, not in parallel.

`check_conditions.py` records the power source, Low Power Mode, chip, cores, memory and current CPU load, and warns if a condition is not met. Conditions that cannot be fixed or measured (CPU temperature, macOS background tasks, frequency scaling, which cores the OS schedules on) are listed as limitations in the report.

## 4. Experiments

| Step | Script | What varies | Output |
|---|---|---|---|
| 2 | `latency.py` | nothing; 5 cold-start trials × (10 warm-up + 100 timed) | p50/p95/p99, histogram, cold-start plot |
| 3 | `throughput.py` | batch size 1, 2, 4, …, 128; 1 thread and all threads | images/s vs batch size |
| 4 | `threads.py` | 1, 2, 4, 8, max threads; batch 1 and batch 128 | speedup vs ideal linear |
| 5 | `roofline.py`, `roofline_plot.py` | matmul n = 128…2048; element-wise add N = 16 K…64 M floats | achieved GFLOP/s and GB/s, roofline, compute- vs memory-bound |
| 6 | `energy.py` | idle 15 s; one training run; one inference run | CodeCarbon energy and CO₂eq |
| 7 | `runtime_compare.py` | PyTorch vs ONNX Runtime, same protocol | trial medians, difference vs run-to-run variation |

## 5. Decision rule for comparisons (written in advance)

A difference between two runtimes counts as real only if **both** hold:

- the difference between the mean trial medians is larger than **2 × the larger trial-to-trial standard deviation** of the two runtimes, and
- Welch's t-test on the 10 trial medians gives p < 0.05.

Otherwise the result is reported as "no difference beyond run-to-run variation".
