# Individual Project Proposal

**Student:** Alper Tunç Ortak  **Student ID:** 79822
**Course:** Machine Learning (CYI5SE039CY), Group 11
**Working title:** An on-device clothing classifier under a 5 MB / 50 ms budget

## Problem

Classify a single grayscale photo of a clothing item into one of 10 categories (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot) on a low-cost CPU-only device, for example a phone or a Raspberry-Pi-class board at a second-hand clothing sorting station. The model must run offline, one image at a time, without a GPU.

## Dataset

Fashion-MNIST, the course default (`torchvision.datasets.FashionMNIST`): 70,000 grayscale 28×28 images, 10 balanced classes, official 60,000 train / 10,000 test split. I use the same 55,000 / 5,000 / 10,000 train / validation / test split as in Labs 3 and 6. License: MIT. Known limitations: centred product photos on a plain background, low resolution and grayscale, so it does not represent real camera photos; some classes (shirt, T-shirt, pullover, coat) are visually close and account for most errors. No approval for a different dataset is needed.

## Model

A small VGG-style CNN: two blocks of two 3×3 convolutions with batch normalisation (32 and 64 channels), each followed by max-pooling, then a 512-unit fully connected layer with dropout and a 10-class output. About 1.68 M parameters and 40 MFLOPs per image. Stored in float32 it is about **6.7 MB, which breaks the 5 MB budget**; this is deliberate, so the optimisation step has a measurable job to do. The Lab 3 CNN (20 k parameters, 89.8 % test accuracy) is the accuracy baseline to beat.

## Success metrics

| Metric | Target |
|---|---|
| Test accuracy (float32 model) | ≥ 92 % |
| Accuracy drop after optimisation | ≤ 1 percentage point |
| Model file size after optimisation | ≤ 5 MB |
| Single-image CPU latency (batch 1, 1 thread, median and p95 of 1,000 runs) | ≤ 50 ms |
| Secondary | macro-F1 and per-class accuracy, especially for "shirt" |

## Deployment constraints

Latency ≤ 50 ms per image and model size ≤ 5 MB, CPU only, batch size 1, single thread, offline.

## Planned optimisation: quantisation

Post-training static INT8 quantisation in PyTorch (observers calibrated on 1,000 training images), which should make the model about 4× smaller (≈ 1.7 MB). If the accuracy drop exceeds 1 percentage point, I will switch to quantisation-aware training for a few epochs. The float32 and INT8 models will be compared on accuracy, file size and latency, measured with the same method as in Labs 1 and 3. Fallback if the PyTorch quantisation backend is not supported on my machine: export to ONNX and quantise with ONNX Runtime.

## Plan

Training uses the Lab 6 pipeline (YAML config, MLflow, checkpoints). Weeks of Labs 7–10: train the float32 model and record the baseline; quantise and evaluate; measure latency and size and write the final report with a trade-off table. Code and results will live in `project/` of this repository.
