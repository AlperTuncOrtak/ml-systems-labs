"""Shared helpers for Lab 8. Models and data loaders come from Lab 7."""
import copy
import importlib.util
import io
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
RESULTS = LAB / "results"
RESULTS.mkdir(exist_ok=True)
QUICK = os.environ.get("LAB07_QUICK") == "1"
THREADS = os.cpu_count() or 1

_spec = importlib.util.spec_from_file_location("lab07_common", REPO / "lab07" / "src" / "common.py")
lab07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab07)
CNN, load_model, get_loaders, set_seeds = lab07.CNN, lab07.load_model, lab07.get_loaders, lab07.set_seeds

# Apple Silicon -> qnnpack, Intel/AMD -> fbgemm (as the lab asks)
ENGINE = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
torch.backends.quantized.engine = ENGINE


@torch.inference_mode()
def evaluate_cpu(model, loader):
    torch.set_num_threads(THREADS)
    model.eval()
    correct = n = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n


def size_kb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / 1024


def time_ms(fn, x, repeats):
    """Median wall time of fn(x) in ms, 1 thread, after 10 warm-up calls."""
    torch.set_num_threads(1)
    for _ in range(10):
        fn(x)
    times = []
    for _ in range(5 if QUICK else repeats):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(THREADS)
    return statistics.median(times)


@torch.inference_mode()
def latency(model):
    model.eval()
    b1 = time_ms(model, torch.randn(1, 1, 28, 28), 300)
    b128 = time_ms(model, torch.randn(128, 1, 28, 28), 30)
    return round(b1, 4), round(b128 / 128, 4)


def calibration_images(dataset, n=500, seed=42):
    """n random training images, stacked into one tensor."""
    idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n]
    return torch.stack([dataset[int(i)][0] for i in idx])


def dynamic_quantize(model):
    """Weights of nn.Linear layers stored as int8; activations quantized on the fly.
    PyTorch dynamic quantization does not cover Conv2d, so convolutions stay float32."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).cpu().eval(),
                                                  {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, calib):
    """FX graph-mode post-training static quantization: int8 weights and activations,
    activation ranges observed on the calibration images."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    m = copy.deepcopy(model).cpu().eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(ENGINE), example_inputs=(calib[:1],))
    with torch.inference_mode():
        for i in range(0, len(calib), 100):
            prepared(calib[i:i + 100])
    return convert_fx(prepared)


def save_variant(name, data):
    path = RESULTS / "variants.json"
    allv = json.loads(path.read_text()) if path.exists() else {}
    allv[name] = data
    path.write_text(json.dumps(allv, indent=2))
