"""Step 6: CodeCarbon estimates of energy and CO2eq for (a) 15 s idle, (b) one training run of the
Lab 7 baseline CNN, (c) one inference run (the 10,000 test images, one at a time, CPU, 1 thread).
Offline mode with Poland's grid; no data leaves the laptop."""
import json
import logging
import time
import warnings

import pandas as pd
import torch

from common import QUICK, RESULTS, lab07, save_json, set_seeds

warnings.filterwarnings("ignore")
logging.getLogger("codecarbon").setLevel(logging.ERROR)
from codecarbon import OfflineEmissionsTracker  # noqa: E402

OUT = RESULTS / "codecarbon"
OUT.mkdir(exist_ok=True)


def tracked(name, fn):
    tracker = OfflineEmissionsTracker(project_name=name, country_iso_code="POL", measure_power_secs=1,
                                      output_dir=str(OUT), save_to_file=True, log_level="error")
    tracker.start()
    t0 = time.perf_counter()
    extra = fn() or {}
    wall = time.perf_counter() - t0
    tracker.stop()
    r = pd.Series(json.loads(pd.read_csv(OUT / "emissions.csv").iloc[-1].to_json()))
    row = {"run": name, "duration_s": round(wall, 2),
           "energy_kwh": r.energy_consumed, "energy_wh": round(r.energy_consumed * 1000, 5),
           "cpu_energy_wh": round(r.cpu_energy * 1000, 5), "gpu_energy_wh": round(r.gpu_energy * 1000, 5),
           "ram_energy_wh": round(r.ram_energy * 1000, 5),
           "cpu_power_w": round(r.cpu_power, 2), "gpu_power_w": round(r.gpu_power, 2),
           "ram_power_w": round(r.ram_power, 2),
           "emissions_g_co2eq": round(r.emissions * 1000, 5),
           "grid_g_per_kwh": round(r.emissions / r.energy_consumed * 1000, 1) if r.energy_consumed else None,
           "cpu_model": r.get("cpu_model", ""), "gpu_model": r.get("gpu_model", ""),
           "tracking_mode": r.get("tracking_mode", ""), "country": r.get("country_name", ""), **extra}
    print({k: row[k] for k in ["run", "duration_s", "energy_wh", "cpu_power_w", "gpu_power_w",
                               "ram_power_w", "emissions_g_co2eq", "grid_g_per_kwh"]})
    return row


def idle():
    time.sleep(3 if QUICK else 15)


def training_run():
    set_seeds()
    device = lab07.get_device()
    loaders = lab07.get_loaders()
    model = lab07.CNN(lab07.CFG["teacher"]["channels"], lab07.CFG["teacher"]["hidden"])
    epochs = lab07.CFG["teacher"]["epochs"]
    hist = lab07.train(model, loaders, epochs, lab07.CFG["teacher"]["lr"], device, "energy")
    acc = lab07.evaluate(model, loaders[2], device)     # model is not saved
    return {"device": str(device), "epochs": len(hist), "test_acc": round(acc, 4),
            "images_processed": len(loaders[0].dataset) * len(hist)}


def inference_run():
    torch.set_num_threads(1)
    model = lab07.load_model("baseline").cpu().eval()
    test = lab07.get_loaders()[2].dataset
    n = len(test)
    correct = 0
    with torch.inference_mode():
        for i in range(n):
            x, y = test[i]
            correct += int(model(x.unsqueeze(0)).argmax(1).item() == y)
    return {"device": "cpu, 1 thread, batch 1", "test_acc": round(correct / n, 4), "images_processed": n}


# On macOS the DataLoader worker is started with "spawn", which re-imports this file:
# everything below must only run in the main process.
if __name__ == "__main__":
    (OUT / "emissions.csv").unlink(missing_ok=True)
    rows = [tracked("idle_15s", idle), tracked("training_run", training_run),
            tracked("inference_run", inference_run)]
    df = pd.DataFrame(rows)
    df["energy_mwh_per_image"] = (df.energy_wh * 1000 / df.images_processed).round(5)
    df.to_csv(RESULTS / "energy.csv", index=False)
    idle_w = df.loc[0, "energy_wh"] * 3600 / df.loc[0, "duration_s"]
    df["avg_power_w"] = (df.energy_wh * 3600 / df.duration_s).round(2)
    df["energy_above_idle_wh"] = (df.energy_wh - idle_w * df.duration_s / 3600).round(5)
    df.to_csv(RESULTS / "energy.csv", index=False)
    print()
    print(df[["run", "duration_s", "energy_wh", "avg_power_w", "energy_above_idle_wh", "emissions_g_co2eq",
              "images_processed", "energy_mwh_per_image"]].to_string(index=False))
    save_json("energy_note.json", {"cpu_model_seen_by_codecarbon": rows[0]["cpu_model"],
                                   "gpu_model_seen_by_codecarbon": rows[0]["gpu_model"],
                                   "tracking_mode": rows[0]["tracking_mode"]})
