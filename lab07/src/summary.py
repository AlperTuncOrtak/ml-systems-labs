"""Step 5: one table organised by the Ch. 9 efficiency pillars: data, model, compute, energy."""
import json

import pandas as pd

from common import CFG, RESULTS

ROWS = [("baseline", "Baseline (teacher)"),
        ("unstructured_global_90", "Global unstructured 90 % + FT"),
        ("structured_50", "Structured 50 % filters + FT"),
        ("student_plain", "Student, plain"),
        ("student_distilled", "Student, distilled")]

if __name__ == "__main__":
    m = json.loads((RESULTS / "models.json").read_text())
    n_train = m["baseline"]["train_samples_seen"] // CFG["teacher"]["epochs"]
    ft = CFG["pruning"]["finetune_epochs"] * n_train
    rows = []
    for key, label in ROWS:
        r = m[key]
        if key == "baseline":
            data = r["train_samples_seen"]
        elif key.startswith("student"):
            data = r["train_samples_seen"] + r["teacher_forward_passes"]
        else:
            data = m["baseline"]["train_samples_seen"] + ft
        rows.append({
            "model": label,
            "test_acc": r["test_acc"],
            "data: training sample passes": data,
            "model: params (non-zero)": f"{r['params']:,} ({r['nonzero_params']:,})",
            "model: size dense / CSR (KB)": f"{r['size_dense_kb']} / {r['size_csr_kb']}",
            "compute: MFLOPs executed / non-zero": f"{r['mflops_dense']} / {r['mflops_nonzero']}",
            "compute: latency b1 (ms)": r["latency_b1_ms"],
            "compute: per image at b128 (ms)": r["latency_b128_per_image_ms"],
            "energy: est. mJ per image": r["energy_mj_per_image"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "pillars.csv", index=False)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    (RESULTS / "pillars.md").write_text("\n".join(md) + "\n")
    print(df.T.to_string())
