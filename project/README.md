# Project: on-device clothing classifier under a 5 MB / 50 ms budget

Proposal: [`../lab06/proposal.md`](../lab06/proposal.md). Classify Fashion-MNIST clothing images on a CPU-only device with test accuracy ≥ 92 %, model size ≤ 5 MB and single-image latency ≤ 50 ms. The float32 baseline (1.68 M parameters, about 6.7 MB) is over the size budget; post-training INT8 quantisation is the planned fix.

## Run

```bash
python3 project/src/data_pipeline.py     # ingest, validate, split, hash, data card
python3 project/src/train_baseline.py    # train float32 baseline, write metrics.json
```

## Layout

| Path | Content |
|---|---|
| `config.yaml` | all settings and the deployment targets |
| `src/data_pipeline.py` | data pipeline from Lab 4: ingestion, validation, seeded split, train-only normalisation, SHA256 manifest |
| `src/model.py` | the project CNN |
| `src/train_baseline.py` | training and evaluation of the float32 baseline |
| `data_card.md` | dataset documentation |
| `results/validation_report.md`, `results/data_manifest.yaml` | data checks and hashes |
| `models/baseline_fp32.pt` | trained baseline weights |
| `metrics.json` | baseline accuracy, macro-F1, per-class accuracy, size, latency, targets met |

## Milestones

- Lab 6: proposal
- Lab 8: data pipeline, trained baseline, `metrics.json` (this commit)
- Next: INT8 quantisation and final comparison
