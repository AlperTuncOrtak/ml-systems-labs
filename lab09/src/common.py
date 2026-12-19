"""Shared helpers for Lab 9. The model and data come from Lab 7; the protocol is in ../protocol.md."""
import importlib.util
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
RESULTS = LAB / "results"
RESULTS.mkdir(exist_ok=True)
QUICK = os.environ.get("LAB09_QUICK") == "1"     # tiny smoke test, not for real results

# Protocol (protocol.md, section 2)
SEED = 42
WARMUP = 10
REPS = 5 if QUICK else 100
MAX_THREADS = os.cpu_count() or 1

_spec = importlib.util.spec_from_file_location("lab07_common", REPO / "lab07" / "src" / "common.py")
lab07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab07)


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_baseline():
    return lab07.load_model("baseline").cpu().eval()


def sample_input(batch=1):
    g = torch.Generator().manual_seed(SEED)
    return torch.randn(batch, 1, 28, 28, generator=g)


def time_calls(fn, n):
    """Wall time of n separate calls, in ms each."""
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def measure(fn, warmup=WARMUP, reps=REPS):
    """Protocol: timed warm-up calls (kept) + timed repetitions."""
    return time_calls(fn, warmup), time_calls(fn, reps)


def pct(x, q):
    return float(np.percentile(np.asarray(x), q))


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def system_info():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "torch": torch.__version__,
            "logical_cpus": MAX_THREADS, "torch_default_threads": torch.get_num_threads()}
    if platform.system() == "Darwin":
        info["chip"] = _sh("sysctl -n machdep.cpu.brand_string")
        info["model"] = _sh("sysctl -n hw.model")
        info["performance_cores"] = _sh("sysctl -n hw.perflevel0.physicalcpu")
        info["efficiency_cores"] = _sh("sysctl -n hw.perflevel1.physicalcpu")
        mem = _sh("sysctl -n hw.memsize")
        info["memory_gb"] = round(int(mem) / 2**30, 1) if mem.isdigit() else None
        batt = _sh("pmset -g batt")
        info["power_source"] = ("AC" if "AC Power" in batt else
                                "battery" if "Battery Power" in batt else "unknown")
        info["battery_line"] = batt.splitlines()[-1].strip() if batt else ""
        lpm = _sh("pmset -g | grep -i lowpowermode")
        info["low_power_mode"] = lpm.split()[-1] == "1" if lpm else None
        info["load_average"] = _sh("sysctl -n vm.loadavg")
    else:
        cpu = _sh("grep -m1 'model name' /proc/cpuinfo")
        info["chip"] = cpu.split(":", 1)[-1].strip()
        info["load_average"] = " ".join(str(round(x, 2)) for x in os.getloadavg())
    return info


def save_json(name, data):
    (RESULTS / name).write_text(json.dumps(data, indent=2))
