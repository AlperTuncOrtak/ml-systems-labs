"""Step 1: freeze the final artifact and the fixed data the tests and the monitor need.
- copies lab07/models/structured_50.pt to lab10/model/ (lab07/models is git-ignored)
- tests/data/test_1000.npz: 1,000 fixed test images (seed 42), raw uint8 + labels
- model/reference.npz: brightness/contrast of 10,000 training images (drift reference)
- model/model_card.json: hashes, schema, accuracy of every artifact on the full test set
Run from the repo root: python3 lab10/scripts/export_artifact.py"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision import datasets

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
sys.path.insert(0, str(LAB))
from app.architectures import build_model                       # noqa: E402
from app.monitoring import FEATURES, image_features              # noqa: E402
from app.preprocess import CLASSES, normalize_uint8, valid_range  # noqa: E402

CFG = yaml.safe_load((LAB / "config.yaml").read_text())
(LAB / "model").mkdir(exist_ok=True)
(LAB / "tests" / "data").mkdir(parents=True, exist_ok=True)

shutil.copy2(REPO / "lab07" / "models" / "structured_50.pt", LAB / "model" / "structured_50.pt")

root = REPO / "data"
train = datasets.FashionMNIST(root, train=True, download=True)
test = datasets.FashionMNIST(root, train=False, download=True)
xtr, xte, yte = train.data.numpy(), test.data.numpy(), test.targets.numpy()

g = np.random.default_rng(42)
idx = np.sort(g.choice(len(xte), 1000, replace=False))
np.savez_compressed(LAB / "tests" / "data" / "test_1000.npz", images=xte[idx],
                    labels=yte[idx], test_indices=idx)

ref_idx = g.choice(len(xtr), 10000, replace=False)
feats = image_features(xtr[ref_idx] / 255.0)
np.savez_compressed(LAB / "model" / "reference.npz", **feats, train_indices=ref_idx)

torch.set_num_threads(1)
card = {"input_schema": "28 x 28 grayscale float32, (pixel / 255 - mean) / std",
        "output_schema": "10 class probabilities (softmax)", "classes": CLASSES,
        "reference_features": {f: {"mean": round(float(feats[f].mean()), 4), "std": round(float(feats[f].std()), 4)}
                               for f in FEATURES},
        "artifacts": {}}
for name, spec in CFG["artifacts"].items():
    path = REPO / spec["path"]
    model = build_model(spec["arch"], path)
    with torch.inference_mode():
        full = (model(torch.from_numpy(normalize_uint8(xte, spec["mean"], spec["std"])).unsqueeze(1))
                .argmax(1).numpy() == yte).mean()
        fix = (model(torch.from_numpy(normalize_uint8(xte[idx], spec["mean"], spec["std"])).unsqueeze(1))
               .argmax(1).numpy() == yte[idx]).mean()
    lo, hi = valid_range(spec["mean"], spec["std"])
    card["artifacts"][name] = {
        "path": spec["path"], "arch": spec["arch"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_kb": round(path.stat().st_size / 1024, 1), "params": sum(p.numel() for p in model.parameters()),
        "normalisation": {"mean": spec["mean"], "std": spec["std"], "valid_min": round(lo, 4), "valid_max": round(hi, 4)},
        "reference_acc": spec["reference_acc"], "test_acc_10000": round(float(full), 4),
        "test_acc_fixture_1000": round(float(fix), 4),
        "regression_threshold": round(spec["reference_acc"] - CFG["regression"]["allowed_drop"], 4)}
    print(name, card["artifacts"][name])
(LAB / "model" / "model_card.json").write_text(json.dumps(card, indent=2))
print("saved model/structured_50.pt, model/reference.npz, model/model_card.json, tests/data/test_1000.npz")
