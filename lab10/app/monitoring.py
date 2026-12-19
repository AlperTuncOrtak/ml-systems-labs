"""Drift detection (KS test and PSI) on logged input features, and the retraining policy."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

FEATURES = ["input_brightness", "input_contrast"]


def image_features(raw01):
    """Per-image brightness and contrast of raw images scaled to 0..1, shape (N, 28, 28)."""
    raw01 = np.asarray(raw01, dtype=np.float64)
    return {"input_brightness": raw01.mean(axis=(1, 2)), "input_contrast": raw01.std(axis=(1, 2))}


def load_reference(path):
    ref = np.load(path)
    return {f: ref[f] for f in FEATURES}


def psi(reference, current, bins=10, eps=1e-4):
    """Population Stability Index with bins at the reference deciles."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_check(reference, current, ks_p_alert=0.01, psi_alert=0.2):
    out = {"n_current": int(len(current[FEATURES[0]])), "features": {}, "reasons": []}
    for f in FEATURES:
        ks = ks_2samp(reference[f], current[f])
        p = psi(reference[f], current[f])
        out["features"][f] = {"ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
                              "psi": round(p, 4), "current_mean": round(float(np.mean(current[f])), 4),
                              "reference_mean": round(float(np.mean(reference[f])), 4)}
        if ks.pvalue < ks_p_alert:
            out["reasons"].append(f"{f}: KS p = {ks.pvalue:.2e} < {ks_p_alert}")
        if p > psi_alert:
            out["reasons"].append(f"{f}: PSI = {p:.3f} > {psi_alert}")
    out["alert"] = bool(out["reasons"])
    return out


def read_requests(path, last_n=None):
    """Successful requests from the JSONL request log, oldest first."""
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("status") == 200]
    return rows[-last_n:] if last_n else rows


def features_from_log(rows):
    return {f: np.array([r[f] for r in rows]) for f in FEATURES}


def should_retrain(daily, reference_acc, consecutive_days=3, max_drop=0.05):
    """daily: list of {"drift_alert": bool, "accuracy": float or None}, oldest first.
    Retrain if the last `consecutive_days` days all raised a drift alert, or if the latest
    measured accuracy is more than `max_drop` (absolute) below the reference accuracy."""
    reasons = []
    last = daily[-consecutive_days:]
    if len(last) == consecutive_days and all(d["drift_alert"] for d in last):
        reasons.append(f"drift alert on {consecutive_days} consecutive days")
    acc = daily[-1].get("accuracy") if daily else None
    if acc is not None and reference_acc - acc > max_drop:
        reasons.append(f"accuracy {acc:.4f} is {reference_acc - acc:.4f} below reference {reference_acc:.4f} "
                       f"(> {max_drop})")
    return bool(reasons), reasons
