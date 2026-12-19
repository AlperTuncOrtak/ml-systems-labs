"""Step 6: drift demonstration. Sends five "days" of real test images to the service (in-process
TestClient); from day 3 the images are made brighter. After each day the monitor compares the day's
logged inputs with the training reference (KS test + PSI), raises alerts, measures accuracy with the
(delayed) true labels and applies the retraining policy.
Run from the repo root: python3 lab10/scripts/simulate_drift.py"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
LOGS = LAB / "logs"
LOGS.mkdir(exist_ok=True)
for f in ["requests.jsonl", "drift_checks.jsonl", "alerts.jsonl", "retraining_decisions.jsonl"]:
    (LOGS / f).unlink(missing_ok=True)
os.environ["REQUEST_LOG"] = str(LOGS / "requests.jsonl")
os.environ.pop("MODEL_NAME", None)
sys.path.insert(0, str(LAB))

import matplotlib                                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402
import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402
from fastapi.testclient import TestClient                       # noqa: E402
from torchvision import datasets                                # noqa: E402

from app.main import CFG, app                                   # noqa: E402
from app.monitoring import (drift_check, features_from_log, load_reference,  # noqa: E402
                            read_requests, should_retrain)

M, SIM = CFG["monitoring"], CFG["simulation"]
spec = CFG["artifacts"][CFG["default_artifact"]]
reference = load_reference(REPO / M["reference"])
test = datasets.FashionMNIST(REPO / "data", train=False, download=True)
x_all, y_all = test.data.numpy(), test.targets.numpy()


def append(name, rec):
    with open(LOGS / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


daily, rows = [], []
with TestClient(app) as client:
    for d, day in enumerate(SIM["days"]):
        rng = np.random.default_rng(100 + d)
        idx = rng.choice(len(x_all), SIM["requests_per_day"], replace=False)
        raw = np.clip(x_all[idx] / 255.0 + day["shift"], 0, 1)
        norm = ((raw - spec["mean"]) / spec["std"]).astype(np.float32)
        preds = []
        for img in norm:
            r = client.post("/predict", json={"image": img.tolist()})
            assert r.status_code == 200, r.text
            preds.append(r.json()["predicted_class"])
        acc = float(np.mean(np.array(preds) == y_all[idx]))

        recent = read_requests(LOGS / "requests.jsonl", last_n=SIM["requests_per_day"])
        check = drift_check(reference, features_from_log(recent), M["ks_p_alert"], M["psi_alert"])
        check.update(day=day["name"], shift=day["shift"], accuracy=round(acc, 4),
                     time=datetime.now(timezone.utc).isoformat())
        append("drift_checks.jsonl", check)
        if check["alert"]:
            append("alerts.jsonl", {"time": check["time"], "day": day["name"], "type": "DRIFT",
                                    "reasons": check["reasons"]})
        daily.append({"drift_alert": check["alert"], "accuracy": acc})
        retrain, reasons = should_retrain(daily, spec["reference_acc"], M["retrain_consecutive_drift_days"],
                                          M["retrain_max_accuracy_drop"])
        append("retraining_decisions.jsonl", {"time": check["time"], "day": day["name"], "retrain": retrain,
                                              "reasons": reasons})
        fb, fc = check["features"]["input_brightness"], check["features"]["input_contrast"]
        rows.append({"day": day["name"], "shift": day["shift"], "requests": len(idx), "accuracy": round(acc, 4),
                     "brightness_mean": fb["current_mean"], "brightness_ks_p": fb["ks_p"],
                     "brightness_psi": fb["psi"], "contrast_ks_p": fc["ks_p"], "contrast_psi": fc["psi"],
                     "drift_alert": check["alert"], "retrain": retrain, "retrain_reasons": "; ".join(reasons)})
        print(f"{day['name']}: shift {day['shift']:+.2f} | acc {acc:.4f} | brightness KS p {fb['ks_p']:.2e} "
              f"PSI {fb['psi']:.3f} | contrast KS p {fc['ks_p']:.2e} PSI {fc['psi']:.3f} | "
              f"{'ALERT' if check['alert'] else 'ok   '} | retrain: {retrain} {reasons if reasons else ''}")

df = pd.DataFrame(rows)
(LAB / "results").mkdir(exist_ok=True)
df.to_csv(LAB / "results" / "drift_days.csv", index=False)

log = pd.DataFrame(read_requests(LOGS / "requests.jsonl"))
n = SIM["requests_per_day"]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
bins = np.linspace(0, 0.8, 60)
ax[0].hist(reference["input_brightness"], bins, density=True, alpha=0.5, color="grey", label="training reference")
for d, day in enumerate(SIM["days"]):
    if d in (0, 2, len(SIM["days"]) - 1):
        ax[0].hist(log.input_brightness[d * n:(d + 1) * n], bins, density=True, histtype="step", lw=2,
                   label=f"{day['name']} (shift {day['shift']:+.2f})")
ax[0].set(xlabel="Image brightness (mean pixel, 0..1)", ylabel="Density", title="Logged inputs vs training reference")
ax[0].legend()
x = np.arange(len(df))
ax[1].bar(x - 0.2, df.brightness_psi, 0.4, label="brightness PSI")
ax[1].bar(x + 0.2, df.contrast_psi, 0.4, label="contrast PSI")
ax[1].axhline(M["psi_alert"], color="red", ls="--", label=f"PSI alert ({M['psi_alert']})")
ax[1].set(xticks=x, xticklabels=df.day, ylabel="PSI", title="Daily drift check")
for i, r in df.iterrows():
    ax[1].text(i, max(r.brightness_psi, r.contrast_psi) * 1.02 + 0.01,
               ("ALERT" if r.drift_alert else "ok") + ("\nRETRAIN" if r.retrain else ""), ha="center", fontsize=8,
               color="red" if r.drift_alert else "green")
ax[1].legend(fontsize=8)
ax[2].plot(x, df.accuracy, marker="o", label="accuracy (delayed labels)")
ax[2].axhline(spec["reference_acc"], color="grey", ls=":", label=f"reference {spec['reference_acc']}")
ax[2].axhline(spec["reference_acc"] - M["retrain_max_accuracy_drop"], color="red", ls="--",
              label="retrain if below (-5 points)")
ax[2].set(xticks=x, xticklabels=df.day, ylabel="Accuracy", title="Accuracy per day")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(LAB / "results" / "drift.png", dpi=150)
print("\nsaved logs/requests.jsonl, logs/drift_checks.jsonl, logs/alerts.jsonl, "
      "logs/retraining_decisions.jsonl, results/drift_days.csv, results/drift.png")
