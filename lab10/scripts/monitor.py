"""Drift check for a running service: compares the most recent requests in the request log with
the training reference. Meant to run once a day (cron); exit code 1 if it raises an alert.
Usage (repo root): python3 lab10/scripts/monitor.py [path/to/requests.jsonl]"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from app.main import CFG, REPO                                                   # noqa: E402
from app.monitoring import drift_check, features_from_log, load_reference, read_requests  # noqa: E402

M = CFG["monitoring"]
log = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / CFG["serving"]["request_log"]
rows = read_requests(log, last_n=M["window"])
result = drift_check(load_reference(REPO / M["reference"]), features_from_log(rows), M["ks_p_alert"], M["psi_alert"])
result["time"] = datetime.now(timezone.utc).isoformat()
result["log"] = str(log)
print(json.dumps(result, indent=2))
if result["alert"]:
    with open(log.parent / "alerts.jsonl", "a") as f:
        f.write(json.dumps({"time": result["time"], "type": "DRIFT", "reasons": result["reasons"]}) + "\n")
    print("ALERT:", "; ".join(result["reasons"]))
sys.exit(1 if result["alert"] else 0)
