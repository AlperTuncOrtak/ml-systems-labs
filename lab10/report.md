# Lab 10: Deployment and MLOps

## 1. Goal

Serve the final model as a validated REST service, test it automatically in CI, measure it under concurrent load, and add request logging, drift detection, alerting and a retraining policy.

## 2. Final artifact and schema (step 1)

**Served model:** the Lab 7 CNN with 50 % of its filters removed (`structured_50`). Lab 8 chose it for Mobile because it was the most accurate variant and the fastest at batch 1.

- 476,474 parameters, 1.9 MB
- 92.44 % test accuracy (recomputed by `scripts/export_artifact.py`: 92.44 % on all 10,000 test images, 92.9 % on the fixed 1,000)
- `lab07/models/` is git-ignored, so the artifact is frozen into `model/structured_50.pt`. Its SHA-256 is recorded in `model/model_card.json` and returned by `/health`.

The same service also serves the individual-project model (`MODEL_NAME=project_baseline`, ProjectCNN, 93.85 %; see section 8).

| | Schema |
|---|---|
| **Input** | `{"image": [[28 numbers] × 28]}`: one 28 × 28 grayscale image as float32, normalised as `(pixel / 255 − mean) / std` with the artifact's own constants (structured_50: mean 0.2860, std 0.3530; valid range [−0.8102, 2.0227]). `/health` returns them. |
| **Output** | `probabilities` (10 floats, softmax, sum 1), `predicted_class`, `label`, `confidence`, `model`, `latency_ms` |

## 3. Service (step 2): `app/`

- `app/main.py` (FastAPI).
  - **The model is loaded once** in the lifespan handler at startup, followed by one warm-up call (Lab 9: the first call is about 2× slower).
  - `/health` reports the load count, which a test checks stays at 1.
- `POST /predict` runs `preprocess.validate_image`, which rejects four kinds of bad input with a **400 and a readable message**:

  | Bad input | Example of the message |
  |---|---|
  | Wrong shape | `image must have shape [28, 28], got [28, 27]` |
  | Ragged or non-numeric | `image must be a 28 x 28 array of numbers` |
  | NaN or infinity | `image contains NaN or infinite values` |
  | Not normalised (e.g. raw 0–255 pixels) | `values must be normalised pixels in [-0.8102, 2.0227], i.e. (pixel / 255 - 0.286) / 0.353; got min …` |

  Malformed JSON and a missing `image` field also return 400 instead of FastAPI's default 422.
- `GET /health` returns the status, model name, SHA-256, load count and time, and the input and output schema.
- Inference runs on the CPU with 1 thread, as in the Lab 9 protocol.

## 4. Tests (step 3): `tests/`, 39 tests

| File | What it checks |
|---|---|
| `test_preprocess.py` (14) | Normalisation constants and values, batch shape, rejection of bad raw pixels, every validation rule, brightness and contrast features |
| `test_api.py` (13) | `TestClient`: `/health`, a valid prediction (10 probabilities summing to 1, argmax = class), 8 kinds of invalid input → 400, **model loaded only once** over 20 requests, every request (200 and 400) written to the log |
| `test_regression.py` (2) | Accuracy on the **fixed 1,000 test images** (`tests/data/test_1000.npz`, seed 42) ≥ **Lab 8 accuracy − 0.02**: structured_50 ≥ 0.9044 (measured 0.929); project model ≥ 0.9185 (measured 0.938) |
| `test_monitoring.py` (10) | PSI on equal and shifted data, no alert on reference-like data, alert on a brightness shift, both retraining rules |

## 5. Continuous integration (step 5): `.github/workflows/lab10-ci.yml`

The workflow runs on every push and pull request on `ubuntu-latest` with Python 3.11:

1. Install CPU-only PyTorch 2.3.1 and `requirements-ci.txt`.
2. Run `pytest`.
3. Show the result as annotations.
4. Upload the JUnit report.

| Run | Commit | Result | Annotation |
|---|---|---|---|
| [50491221308](https://github.com/AlperTuncOrtak/ml-systems-labs/actions/runs/50491221308) | `e8b6da3` Lab 10 service and tests | ✅ success | 39 tests, 0 failed |
| [50491223410](https://github.com/AlperTuncOrtak/ml-systems-labs/actions/runs/50491223410) | `5ec75e3` **deliberate fault:** `std: 0.3530` → `1.0` in `config.yaml` | ❌ failure | `test_accuracy_not_below_threshold[structured_50]`: accuracy **0.6930** < threshold 0.9044; `test_predictions_mostly_correct`: 0.68 < 0.8 |
| [50491225839](https://github.com/AlperTuncOrtak/ml-systems-labs/actions/runs/50491225839) | `0468aa8` revert of the fault | ✅ success | 39 tests, 0 failed |

The deliberate fault is a realistic deployment bug: a wrong normalisation constant in the serving config. The service still starts and answers every request with valid probabilities, and 37 of 39 tests pass. Only the tests that check accuracy notice that a third of the predictions are now wrong.

The first three CI runs (`1ec10ce`, `6cd7e41`, `9c52e49`) all failed for an unplanned reason. The repo's `.gitignore` rule `data/` also matched `lab10/tests/data/`, so the test fixture was never committed. It passed on the laptop and failed in CI with `FileNotFoundError`. The fix is a `!lab10/tests/data/` exception, and the pass / fail / pass sequence was then repeated. This is an example of the hidden debt discussed in section 7.

## 6. Load test (step 4): `loadtest/`

Setup:

- Locust in closed loop with no wait time, so the number of users equals the requests in flight.
- 1, 10, 50 and 100 users, **30 s each after ramp-up** (`--reset-stats`), on a new server for each level (1 uvicorn worker, 1 torch thread).
- Requests are real test images (200 different ones). Percentiles are computed from the exact client-side response times.
- Locust runs on the same laptop as the server.

**structured_50** (`results/loadtest_structured_50.csv`):

| Users | Requests | Failures | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Server: model p50 (ms) | Server: handler p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 41,941 | 0 | 1,446 | **0.674** | 0.733 | 0.790 | 0.162 | 0.196 |
| 10 | 66,306 | 0 | 2,286 | 4.33 | 5.14 | 5.66 | 1.18 | 1.33 |
| 50 | 65,230 | 0 | 2,249 | 21.97 | 23.94 | 34.21 | 1.15 | 1.32 |
| 100 | 63,649 | 0 | 2,194 | 45.28 | 51.83 | 60.51 | 1.13 | 1.30 |

**Lab 9 offline** (same model, batch 1, CPU, 1 thread, no HTTP): p50 **0.152 ms**, p95 0.157 ms, p99 0.174 ms.

![Load test](results/loadtest_structured_50.png)

**Comparison with offline:**

- **1 user:** the forward pass inside the server takes 0.162 ms, the same as offline (0.152 ms). End to end it takes 0.674 ms (4.4× offline). The other 0.5 ms is HTTP and JSON work outside the model: the client encodes 784 numbers, the server parses and validates them, then the response is serialised. The model is less than a quarter of what a user waits for.
- **10 users and more:** the single worker is saturated at about **2,250 requests/s**. Adding users only makes them queue, so latency grows in proportion: by Little's law, latency ≈ users / throughput = 100 / 2,194 ≈ 45.6 ms, as measured.
- **Server-side model time** rises from 0.16 to about 1.15 ms under concurrency. FastAPI runs the forward passes of several requests at once in its thread pool, so they compete for the same core and for Python's global lock.
- **No request failed at any level.**
- Locust ran on the same machine and used part of the CPU, so the absolute throughput is a lower bound.

## 7. Monitoring (step 6)

### Logging

Every request, including rejected ones, is appended to `logs/requests.jsonl` with these fields:

- `time` (UTC)
- `input_hash` (SHA-256 of the input, first 16 hex characters)
- `prediction`, `confidence`
- `latency_ms` (forward pass) and `total_ms` (handler)
- `input_brightness` and `input_contrast` (mean and std of the raw pixels, used for drift)
- `model`, plus `status` and `error` for rejected requests

Example line:

```json
{"time": "2026-12-19T12:09:06.267271+00:00", "status": 200, "input_hash": "d918b64f17b5fc44", "prediction": 2, "confidence": 0.99629, "latency_ms": 0.2588, "total_ms": 0.3457, "input_brightness": 0.532, "input_contrast": 0.43402, "model": "structured_50"}
```

### Drift detection

- **Reference:** brightness and contrast of 10,000 training images (`model/reference.npz`).
- **Check:** the most recent window of requests is compared with the reference for each feature, using the **KS test** (`scipy.stats.ks_2samp`) and **PSI** (10 bins at the reference deciles).
- **Alert** if KS p < 0.01 **or** PSI > 0.2.
- `scripts/monitor.py` runs this check on the live log, meant to run daily. It exits with code 1 and appends to `logs/alerts.jsonl` when it raises an alert.

### Drift demonstration

`scripts/simulate_drift.py` sent 7 "days" × 500 real test images through the service (3,500 logged requests). From day 3 a brightness shift was added to the raw pixels, then clipped to [0, 1]. Accuracy was measured with the true labels, as delayed ground truth would allow.

| Day | Shift | Brightness (mean) | Brightness KS p | Brightness PSI | Contrast KS p | Contrast PSI | Accuracy | Alert | Retrain |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.291 | 0.43 | 0.028 | 0.90 | 0.013 | 0.930 | — | no |
| 2 | 0 | 0.285 | 0.73 | 0.013 | 0.24 | 0.033 | 0.930 | — | no |
| 3 | +0.03 | 0.320 | **2.2e-5** | 0.123 | 0.38 | 0.012 | 0.942 | **DRIFT** | no |
| 4 | +0.03 | 0.317 | **3.8e-4** | 0.103 | 0.86 | 0.008 | 0.906 | **DRIFT** | no |
| 5 | +0.03 | 0.311 | **2.4e-5** | 0.090 | 0.15 | 0.024 | 0.934 | **DRIFT** | **YES**: 3 consecutive drift days |
| 6 | +0.15 | 0.434 | **2.8e-85** | **2.385** | **3.6e-6** | **0.715** | 0.894 | **DRIFT** | YES |
| 7 | +0.15 | 0.431 | **2.1e-81** | **2.655** | **2.2e-6** | **0.720** | 0.890 | **DRIFT** | YES |

The alerts as logged in `logs/alerts.jsonl`:

```json
{"time": "2026-12-19T12:09:07.589074+00:00", "day": "day 3", "type": "DRIFT", "reasons": ["input_brightness: KS p = 2.23e-05 < 0.01"]}
{"time": "2026-12-19T12:09:08.021847+00:00", "day": "day 4", "type": "DRIFT", "reasons": ["input_brightness: KS p = 3.78e-04 < 0.01"]}
{"time": "2026-12-19T12:09:08.453958+00:00", "day": "day 5", "type": "DRIFT", "reasons": ["input_brightness: KS p = 2.42e-05 < 0.01"]}
```

Days 6 and 7 add alerts on all four checks (both features, KS and PSI). All checks are in `logs/drift_checks.jsonl` and the decisions in `logs/retraining_decisions.jsonl`.

![Drift](results/drift.png)

**What the demonstration shows:**

- **No false alarms on normal traffic** (days 1–2, p ≥ 0.24).
- **The mild shift (+0.03) was caught only by the KS test.** Its PSI stayed at 0.09–0.12, under 0.2. With 500 samples, KS is sensitive to a small but consistent shift of the whole distribution, while PSI with 10 bins needs a larger change.
- **The strong shift (+0.15) triggered both tests on both features**, because clipping at 1 also reduces contrast.
- **Accuracy hardly reacted to the mild shift.** Days 3–5 were 0.906–0.942. With 500 labels the standard error is about ±1.1 points, so this is within noise. In this case drift detection warns well before accuracy can show a problem.
- **The strong shift lowered accuracy to 0.890**, 3.4 points below the reference, which is still under the 5-point retraining limit.

### Retraining trigger policy

Implemented in `monitoring.should_retrain` and tested. The thresholds are in `config.yaml`.

1. **The drift check runs once a day** (`scripts/monitor.py`) on the last 500 requests.
2. **Retrain if a drift alert is raised on 3 consecutive days.** One alert alone only notifies. With 2 features × 2 tests at α = 0.01, a false alarm by chance is expected on roughly 4 % of days (about one every 25 days). Three in a row by chance is about 0.04³ ≈ 6 × 10⁻⁵ per day, while a real shift persists.
3. **Retrain immediately if measured accuracy drops by more than 5 percentage points** (absolute) below the reference accuracy (here < 0.8744). Accuracy is measured on labelled feedback or a regularly labelled sample of traffic.
4. **The retrained model must pass the same CI tests,** including the regression threshold, before it replaces the current artifact. The old artifact is kept for rollback, and its SHA-256 is in the model card.

In the demonstration the policy fired on **day 5** by rule 2. Rule 3 never fired, because the lowest accuracy was 3.4 points below the reference.

### Hidden technical debt in this system

1. **Configuration and glue-code debt: the same facts live in several places.**
   - The CNN definition exists three times: `lab07/src/common.py`, `project/src/model.py` and `app/architectures.py`.
   - The normalisation constants exist in training code, `config.yaml` and in every client, which must normalise its own images.
   - Nothing ties them together except a person keeping them equal. The CI demo shows the cost: one wrong number made a third of the predictions wrong, and **37 of 39 tests still passed** because the service kept working. Only the accuracy test caught it.
   - Mitigation: save the constants and the architecture inside the checkpoint (one model card produced by training), check the SHA-256 at load, and do the normalisation on the server so clients send raw pixels.
2. **Training–serving skew and limited monitoring.**
   - The input check only tests the *range*. A client that normalises with slightly wrong constants passes validation: the project model uses 0.2856 / 0.3527 and this model 0.2860 / 0.3530, which is easy to mix up. The model then receives slightly shifted inputs without any error.
   - The drift monitor watches only brightness and contrast. A change that keeps those the same (other garment types, rotated or cropped photos) would not raise an alert.
   - The accuracy rule depends on labels that a real deployment does not get automatically.
   - Mitigation: monitor the prediction distribution and confidence (already logged) as well as the inputs, and budget for labelling a sample of traffic.
3. **Data dependency debt (found by accident).** The repo-wide `.gitignore` rule `data/`, written in Lab 1 for the raw dataset, silently excluded the test fixture from version control. The tests passed locally and failed in CI. Rules written for one purpose affected a part of the system they were never meant to cover.

## 8. Project milestone: deployed prototype

The same service serves the individual-project model: `MODEL_NAME=project_baseline uvicorn app.main:app`, with ProjectCNN float32, 1.68 M parameters, 6.7 MB. The CI regression test also covers this artifact: 0.938 on the fixed 1,000 images, against a threshold of 0.9185.

**Load test of the prototype** (`results/loadtest_project_baseline.csv`):

| Users | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Server: model p50 (ms) |
|---|---|---|---|---|---|
| 1 | 1,133 | 0.855 | 0.927 | 1.056 | 0.304 |
| 10 | 1,696 | 5.84 | 7.10 | 7.85 | 2.34 |
| 50 | 1,698 | 29.35 | 32.28 | 43.31 | 2.34 |
| 100 | 1,664 | 60.59 | 68.79 | 82.36 | 2.29 |

**Against the project targets:**

- Accuracy ≥ 0.92: met.
- p95 latency ≤ 50 ms: met up to 50 concurrent users; not met at 100 users with one worker (68.8 ms). The time there is queueing, not the model, so a second worker or a batching endpoint would fix it.
- Size ≤ 5 MB: still not met (6.7 MB). INT8 quantization (Lab 8 method, about 4× smaller) is the next project milestone.

## 9. How to run

From the repo root, with the venv active:

```bash
python3 lab10/scripts/export_artifact.py              # freeze artifact, fixture, drift reference
cd lab10 && python3 -m pytest -q && cd ..             # 39 tests
cd lab10 && uvicorn app.main:app --port 8000          # serve (MODEL_NAME=project_baseline for the project)
python3 lab10/scripts/simulate_drift.py               # drift demonstration -> logs/, results/drift.png
python3 lab10/scripts/monitor.py lab10/logs/requests.jsonl   # daily drift check on a log
bash lab10/loadtest/run_loadtest.sh structured_50     # load test (about 2.5 min)
```

Docker (optional in the lab manual) was not used.
