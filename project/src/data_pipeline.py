"""Project data pipeline, following Lab 4: ingest -> validate -> seeded split ->
statistics from the training split only -> SHA256 manifest -> data card.

    python3 project/src/data_pipeline.py
"""
import hashlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler, Subset, TensorDataset
from torchvision import datasets

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
RESULTS = PROJECT / "results"
RESULTS.mkdir(exist_ok=True)
CFG = yaml.safe_load((PROJECT / "config.yaml").read_text())
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def sha256(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def ingest():
    """Raw uint8 images and labels exactly as published."""
    root = REPO / CFG["data"]["root"]
    tr = datasets.FashionMNIST(root=root, train=True, download=True)
    te = datasets.FashionMNIST(root=root, train=False, download=True)
    return tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()


def validate(xtr, ytr, xte, yte):
    checks = []

    def add(name, ok, detail, warn=False):
        checks.append((name, "PASS" if ok else ("WARN" if warn else "FAIL"), detail))

    add("train shape", xtr.shape == (60000, 28, 28), str(xtr.shape))
    add("test shape", xte.shape == (10000, 28, 28), str(xte.shape))
    add("dtype", xtr.dtype == np.uint8 and xte.dtype == np.uint8, f"{xtr.dtype}, {xte.dtype}")
    add("pixel range", xtr.min() >= 0 and xtr.max() <= 255, f"[{xtr.min()}, {xtr.max()}]")
    add("labels in 0..9", set(np.unique(ytr)) <= set(range(10)) and set(np.unique(yte)) <= set(range(10)),
        f"{sorted(int(v) for v in np.unique(ytr))}")
    ctr, cte = np.bincount(ytr, minlength=10), np.bincount(yte, minlength=10)
    add("class balance", ctr.min() == ctr.max() and cte.min() == cte.max(),
        f"train {ctr.min()}-{ctr.max()} per class, test {cte.min()}-{cte.max()}", warn=True)
    blank = int((xtr.reshape(len(xtr), -1).max(1) == 0).sum() + (xte.reshape(len(xte), -1).max(1) == 0).sum())
    add("blank images", blank == 0, f"{blank} all-black images", warn=True)
    htr = [hashlib.md5(x.tobytes()).hexdigest() for x in xtr]
    hte = [hashlib.md5(x.tobytes()).hexdigest() for x in xte]
    dup = sum(c - 1 for c in Counter(htr).values() if c > 1)
    add("duplicates in train", dup == 0, f"{dup} exact duplicate images", warn=True)
    overlap = len(set(htr) & set(hte))
    add("train/test overlap (leakage)", overlap == 0, f"{overlap} test images also appear in train", warn=True)
    tr_label = {}
    for h, y in zip(htr, ytr):
        tr_label.setdefault(h, set()).add(int(y))
    conflicts = sum(1 for s in tr_label.values() if len(s) > 1)
    add("duplicates with conflicting labels", conflicts == 0, f"{conflicts} images with 2+ labels", warn=True)
    return checks


def split(n_train):
    """Seeded 55,000 / 5,000 split of the official training set (same seed as Labs 3-7)."""
    perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(CFG["seed"])).numpy()
    n_train_split = n_train - CFG["data"]["val_size"]
    return np.sort(perm[:n_train_split]), np.sort(perm[n_train_split:])   # same as random_split


def run():
    xtr, ytr, xte, yte = ingest()
    checks = validate(xtr, ytr, xte, yte)
    for c, s, d in checks:
        print(f"{s:4}  {c}: {d}")
    if any(s == "FAIL" for _, s, _ in checks):
        raise ValueError("validation failed")
    tr_idx, val_idx = split(len(xtr))
    pix = xtr[tr_idx].astype(np.float64) / 255.0           # statistics from the train split only
    mean, std = float(pix.mean()), float(pix.std())
    np.savez_compressed(RESULTS / "split_indices.npz", train=tr_idx.astype(np.int32), val=val_idx.astype(np.int32))
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "torchvision.datasets.FashionMNIST (Zalando Research), MIT license",
        "seed": CFG["seed"],
        "sha256": {"train_images": sha256(xtr), "train_labels": sha256(ytr),
                   "test_images": sha256(xte), "test_labels": sha256(yte),
                   "train_split_indices": sha256(tr_idx), "val_split_indices": sha256(val_idx)},
        "sizes": {"train": len(tr_idx), "val": len(val_idx), "test": len(xte)},
        "normalisation_from_train_split": {"mean": round(mean, 4), "std": round(std, 4)},
    }
    (RESULTS / "data_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    lines = ["# Data validation report", "", "| Check | Status | Detail |", "|---|---|---|"]
    lines += [f"| {c} | {s} | {d} |" for c, s, d in checks]
    (RESULTS / "validation_report.md").write_text("\n".join(lines) + "\n")
    write_data_card(checks, manifest, np.bincount(ytr, minlength=10))
    print(f"split {len(tr_idx)} / {len(val_idx)} / {len(xte)} | train-split mean {mean:.4f}, std {std:.4f}")
    return manifest


def write_data_card(checks, manifest, counts):
    detail = {c: d for c, _, d in checks}
    text = f"""# Data card: Fashion-MNIST (project)

- **Source:** Zalando Research, `torchvision.datasets.FashionMNIST`. License: MIT.
- **Content:** 70,000 grayscale 28×28 product photos of clothing, 10 classes ({", ".join(CLASSES)}), {counts[0]:,} training images per class.
- **Split used:** official test set (10,000) kept untouched; official training set split with seed {manifest['seed']} into {manifest['sizes']['train']:,} train / {manifest['sizes']['val']:,} validation.
- **Normalisation:** mean {manifest['normalisation_from_train_split']['mean']}, std {manifest['normalisation_from_train_split']['std']}, computed on the training split only (no leakage from validation or test).
- **Quality checks:** {detail['duplicates in train']} in the training set; {detail['train/test overlap (leakage)']}; {detail['duplicates with conflicting labels']}; {detail['blank images']}. Full report: `results/validation_report.md`.
- **Integrity:** SHA256 of raw arrays and split indices in `results/data_manifest.yaml`.
- **Known limitations:** centred product photos on a plain background, low resolution, grayscale; not representative of real camera photos. Shirt, T-shirt, pullover and coat look alike and cause most errors.
- **Intended use:** benchmarking small on-device classifiers. No personal data.
"""
    (PROJECT / "data_card.md").write_text(text)


def get_loaders():
    """Normalised tensors from the pipeline outputs (run the pipeline first)."""
    m = yaml.safe_load((RESULTS / "data_manifest.yaml").read_text())
    s = np.load(RESULTS / "split_indices.npz")
    xtr, ytr, xte, yte = ingest()
    mean, std = m["normalisation_from_train_split"]["mean"], m["normalisation_from_train_split"]["std"]
    to_t = lambda x: ((torch.from_numpy(x).float() / 255.0 - mean) / std).unsqueeze(1)
    full = TensorDataset(to_t(xtr), torch.from_numpy(ytr).long())
    test = TensorDataset(to_t(xte), torch.from_numpy(yte).long())
    train, val = Subset(full, s["train"].tolist()), Subset(full, s["val"].tolist())
    g = torch.Generator().manual_seed(CFG["seed"])
    bs = CFG["data"]["batch_size"]
    return (DataLoader(train, batch_size=bs, sampler=RandomSampler(train, generator=g)),
            DataLoader(val, batch_size=1024), DataLoader(test, batch_size=1024))


if __name__ == "__main__":
    run()
