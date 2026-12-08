# Lab 6: Training Pipelines and Project Proposal

Model: the best model from Lab 3, the CNN (Conv 16 → MaxPool → Conv 32 → MaxPool → Linear, 20,490 parameters), on Fashion-MNIST.

## 1. Goal

Turn training into a reproducible, config-driven pipeline with checkpoints and MLflow tracking, find where one training epoch spends its time, study how worker count, batch size, optimizer and learning-rate schedule affect speed, memory and accuracy, check gradient accumulation and checkpoint resume, and write the individual project proposal.

## 2. Method

- **Environment:** same pinned environment as Lab 1 (`results/versions.txt`), single compute thread (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`), Apple Silicon MacBook Pro, CPU.
- **Data:** Fashion-MNIST, `ToTensor` + `Normalize((0.2860,), (0.3530,))`, seeded 55,000 / 5,000 train / validation split, official 10,000 test set.
- **Pipeline** (`src/train.py`): every setting lives in one YAML object (`config.yaml`); single keys are overridden from the command line, e.g. `--set train.batch_size=256`. Each run sets the seed, saves a checkpoint after every epoch (model, optimizer, scheduler, all RNG states, history, MLflow run id) and logs to MLflow: all config values as params, train loss, val loss, val accuracy, learning rate and throughput per epoch as metrics, and the config, epoch history and final weights as artifacts. Gradient accumulation and resume are part of the same script.
- **Profiling** (`src/profile_epoch.py`): one full epoch (430 batches of 128, `num_workers=0`) under `torch.profiler`, with `record_function` ranges for data loading, forward, backward and optimizer step. Results are collected every 50 steps to keep profiler memory small; the same four phases are also timed with `time.perf_counter`.
- **num_workers** (`src/workers_study.py`): for 0, 1, 2, 4 and 8 workers, one data-only pass and one training epoch. The model's pure compute time is measured by training on batches already held in memory.
- **Batch size** (`src/batch_study.py`): 32, 64, 128, 256, 512; Adam, lr 1e-3, 5 epochs. Each run is a separate process, so its peak RSS is measured alone.
- **Schedules** (`src/schedules_study.py`): StepLR (step 4, γ 0.1), CosineAnnealingLR (T_max 10) and ReduceLROnPlateau (on val loss, factor 0.5, patience 1), each with SGD + momentum 0.9 (lr 0.05) and Adam (lr 1e-3), 10 epochs each.
- **Gradient accumulation** (`src/grad_accum.py`): batch 256 vs batch 64 with 4 accumulation steps (loss divided by 4 before `backward()`), 5 epochs, same seed and sample order; plus a single-step weight comparison.
- **Resume** (`src/resume_test.py`): an uninterrupted 5-epoch run vs a run stopped after epoch 3 and resumed from its checkpoint.
- Steps 4–7 use `num_workers=1`, the best value from Step 3.

## 3. Results

### MLflow runs (`mlruns/`, summary in `results/mlflow_runs.csv`)

16 runs in experiment `lab06`, each with params, per-epoch metrics and artifacts. Browse with `mlflow ui --backend-store-uri lab06/mlruns`. Baseline (Step 1, batch 128, Adam, 5 epochs): test accuracy **89.20 %**, 6,775 samples/s.

### Profile of one epoch (`results/profile_breakdown.csv`)

| Phase | Time (s) | Share |
|---|---|---|
| Data loading | 1.74 | 19.5 % |
| Forward pass | 2.90 | 32.3 % |
| Backward pass | 4.23 | 47.2 % |
| Optimizer step | 0.09 | 1.0 % |

Profiler and wall-clock timings agree to 0.01 s. The most expensive operator is `convolution_backward` (3.75 s), then the DataLoader's `__next__` (1.59 s) and the forward convolution (1.49 s). With the profiler on, the epoch took 101.5 s instead of about 8 s, so its overhead is large.

![Profile breakdown](results/profile_breakdown.png)

### num_workers (`results/workers_study.csv`)

| num_workers | Time to first batch (s) | Data-only throughput (samples/s) | Training throughput (samples/s) |
|---|---|---|---|
| 0 | 0.004 | 50,054 | 6,885 |
| 1 | 1.97 | 17,454 | **7,875** |
| 2 | 2.73 | 16,387 | 7,590 |
| 4 | 4.77 | 10,794 | 7,787 |
| 8 | 9.77 | 5,486 | 7,775 |

Model compute alone (no data loading): 8,004 samples/s.

![num_workers study](results/workers_study.png)

### Batch size (`results/batch_study.csv`)

| Batch | Steps per epoch | Throughput (samples/s) | Peak RSS (MB) | Val acc | Test acc |
|---|---|---|---|---|---|
| 32 | 1,719 | 6,756 | 553 | 0.9046 | **0.9035** |
| 64 | 860 | 7,522 | 493 | 0.8950 | 0.8903 |
| 128 | 430 | **7,620** | 546 | 0.8974 | 0.8906 |
| 256 | 215 | 7,385 | 535 | 0.8902 | 0.8879 |
| 512 | 108 | 7,153 | 544 | 0.8792 | 0.8714 |

RSS before training was 441–448 MB in every run.

![Batch-size study](results/batch_study.png)

### Optimizers and schedules, 10 epochs each (`results/schedules_study.csv`)

| Optimizer | Schedule | Final train loss | Best val acc | Test acc | Final lr |
|---|---|---|---|---|---|
| SGD + momentum | StepLR | 0.1779 | 0.9126 | 0.9121 | 5e-4 |
| SGD + momentum | Cosine | **0.1575** | **0.9128** | **0.9124** | 1.2e-3 |
| SGD + momentum | Plateau | 0.1806 | 0.9104 | 0.9065 | 2.5e-2 |
| Adam | StepLR | 0.2310 | 0.9036 | 0.8992 | 1e-5 |
| Adam | Cosine | 0.2140 | 0.9074 | 0.9020 | 2.4e-5 |
| Adam | Plateau | 0.2097 | 0.9052 | 0.9005 | 1e-3 |

![Schedules study](results/schedules_study.png)

### Gradient accumulation (`results/grad_accum.csv`)

After one optimizer step on the same 256 samples, the weights of the two variants differ by at most **2.2e-8**. Over 5 epochs the train loss differs by at most 1e-4 and validation accuracy by at most 0.1 percentage points; test accuracy is 88.79 % (batch 256) vs 88.82 % (64 × 4), at almost the same throughput (7,562 vs 7,635 samples/s).

![Gradient accumulation](results/grad_accum.png)

### Resume from checkpoint (`results/resume_check.csv`)

| Epoch | Val loss, uninterrupted | Val loss, resumed | Val acc, uninterrupted | Val acc, resumed |
|---|---|---|---|---|
| 1 | 0.4417 | 0.4417 | 0.8400 | 0.8400 |
| 2 | 0.3339 | 0.3339 | 0.8812 | 0.8812 |
| 3 | 0.3104 | 0.3104 | 0.8906 | 0.8906 |
| 4 (after resume) | 0.3001 | 0.3001 | 0.8972 | 0.8972 |
| 5 | 0.2956 | 0.2956 | 0.8952 | 0.8952 |

The resumed run matches the uninterrupted one exactly (maximum difference 0), with test accuracy 89.13 % in both.

**First attempt failed.** The first resume test (`results/resume_check_first_attempt.csv`) matched for epochs 1–3 but differed from epoch 4 (val acc 0.8952 vs 0.8918). Cause: with `num_workers > 0` and persistent workers, the DataLoader draws a worker seed from its generator once per loader. The uninterrupted run drew it only at epoch 1, the resumed run drew it again when its new loader started, so the shuffle generator was shifted and epoch 4 saw a different sample order. Fix: the shuffle order now comes from its own generator (`RandomSampler(generator=...)`), and worker seeds use a separate one. The two runs of the failed attempt are marked deleted in MLflow. Because of this fix, the resume runs use a different (but still seeded) sample order than the runs of Steps 4–6, so their numbers differ slightly from `batch_128`.

![Resume curves](results/resume_curves.png)

## 4. Conclusions

1. **The bottleneck is model compute, mainly the backward pass, not data loading.** Backward takes 47 % of an epoch and forward 32 %, mostly in convolutions; data loading takes 19.5 % and the optimizer step only 1 %. Reading the data alone runs at 50,000 samples/s, 7× faster than training. One worker removes data loading from the critical path and raises training throughput by 14 % (6,885 → 7,875 samples/s), within 2 % of the compute-only limit of 8,004 samples/s. More workers do not help: each new process on macOS needs about 2 s to start (9.8 s before the first batch with 8 workers) and adds inter-process transfer cost.
2. **Batch size trades steps for throughput.** Throughput peaks at batch 128 (7,620 samples/s); batch 32 is 11 % slower because of fixed per-step overhead. With a fixed lr and 5 epochs, accuracy falls as the batch grows (90.35 % at 32, 87.14 % at 512) because larger batches give far fewer updates (1,719 vs 108 per epoch). Peak memory showed no trend (493–553 MB): the activations of this small CNN, even at batch 512, are tens of MB against about 450 MB used by Python, PyTorch and the dataset, so measuring them needs a larger model or an allocator-level tool.
3. **SGD with momentum beat Adam under the same 10-epoch budget**, by about 1 percentage point in test accuracy (91.2 % vs 90.2 % at best), with lower training loss. Cosine annealing was best for both optimizers because it lowers the learning rate smoothly. StepLR cut the rate too early for Adam (to 1e-4 at epoch 5), after which it barely improved. ReduceLROnPlateau reacted to a noisy validation loss with patience 1: SGD's rate was halved once and Adam's never, so it behaved almost like a constant schedule.
4. **Gradient accumulation reproduces a larger batch** at the memory cost of the small one: weights after one step differ by 2e-8 and the 5-epoch curves are practically identical. It works here because the CNN has no batch normalisation; with batch norm the statistics would still come from 64 samples.
5. **Resuming exactly needs every source of randomness in the checkpoint, and a test that would catch a mistake.** Saving model, optimizer, scheduler and RNG states was not enough on its own: a hidden draw from the shuffle generator made the resumed run diverge after epoch 3. Giving the shuffle order its own generator made the resumed run identical to the uninterrupted one.

## 5. Project proposal

The one-page proposal is in `proposal.md` (PDF: `Ortak_79822_project_proposal.pdf`): an on-device Fashion-MNIST classifier that must meet ≤ 50 ms latency and ≤ 5 MB size, using post-training INT8 quantisation on a CNN that is 6.7 MB in float32.
