"""Step 1: train the oversized baseline CNN (about 1M parameters). It is also the teacher in Step 4."""
import json

import pandas as pd

from common import (CFG, CNN, RESULTS, evaluate, get_device, get_loaders, model_metrics,
                    save_metrics, save_model, set_seeds, train)

if __name__ == "__main__":
    set_seeds()
    device = get_device()
    loaders = get_loaders()
    t = CFG["teacher"]
    model = CNN(t["channels"], t["hidden"])
    print(f"device {device} | parameters {sum(p.numel() for p in model.parameters()):,}")
    history = train(model, loaders, t["epochs"], t["lr"], device, "baseline")
    test_acc = evaluate(model, loaders[2], device)
    save_model(model, "baseline")
    m = model_metrics(model, test_acc)
    m["train_time_s"] = round(sum(h["epoch_s"] for h in history), 1)
    m["train_samples_seen"] = len(loaders[0].dataset) * len(history)
    m["device"] = str(device)
    save_metrics("baseline", m)
    pd.DataFrame(history).to_csv(RESULTS / "baseline_history.csv", index=False)
    print(json.dumps(m, indent=2))
