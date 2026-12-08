import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid thread oversubscription (see Lab 1)
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # newer MLflow versions refuse ./mlruns without it

import random
import resource
import sys
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, RandomSampler, random_split
from torchvision import datasets, transforms

torch.set_num_threads(1)

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
RESULTS = LAB / "results"
RESULTS.mkdir(exist_ok=True)
RUNS = RESULTS / "runs"
RUNS.mkdir(exist_ok=True)


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path=None, overrides=()):
    """Read the YAML config, then apply 'a.b=value' overrides (value parsed as YAML)."""
    cfg = yaml.safe_load(Path(path or LAB / "config.yaml").read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = cfg
        for p in parents:
            node = node[p]
        if last not in node:
            raise KeyError(f"unknown config key: {key}")
        node[last] = yaml.safe_load(value)
    return cfg


class CNN(nn.Module):
    """Best model from Lab 3 (89.8% test accuracy, 20,490 parameters)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])


def get_datasets(cfg):
    root = REPO / cfg["data"]["root"]
    full = datasets.FashionMNIST(root=root, train=True, download=True, transform=TRANSFORM)
    test = datasets.FashionMNIST(root=root, train=False, download=True, transform=TRANSFORM)
    n_val = cfg["data"]["val_size"]
    train, val = random_split(full, [len(full) - n_val, n_val],
                              generator=torch.Generator().manual_seed(cfg["seed"]))
    return train, val, test


def make_loader(ds, batch_size, num_workers=0, shuffle=False, generator=None):
    """The shuffle order comes only from `generator`, so restoring its state on resume
    gives the exact same sample order. Worker seeds use a separate generator: with
    persistent workers, DataLoader draws a worker seed once per loader, and drawing it
    from the shuffle generator would shift the order after a resume."""
    sampler = RandomSampler(ds, generator=generator) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, sampler=sampler,
                      generator=torch.Generator().manual_seed(0),
                      num_workers=num_workers, persistent_workers=num_workers > 0)


def current_rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb():
    """Peak resident memory of this process (macOS reports bytes, Linux KiB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10
