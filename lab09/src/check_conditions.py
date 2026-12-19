"""Step 1: record the benchmark conditions before measuring (protocol.md, section 3)."""
import psutil

from common import save_json, system_info

info = system_info()
info["cpu_percent_over_3s"] = psutil.cpu_percent(interval=3)
info["memory_used_percent"] = psutil.virtual_memory().percent
save_json("system.json", info)
for k, v in info.items():
    print(f"{k:24s} {v}")

problems = []
if info.get("power_source") == "battery":
    problems.append("running on battery: plug in the charger")
if info.get("low_power_mode"):
    problems.append("Low Power Mode is on: turn it off")
if info["cpu_percent_over_3s"] > 15:
    problems.append(f"CPU already {info['cpu_percent_over_3s']} % busy: close other apps")
print("\nCONDITIONS OK" if not problems else "\nWARNING:\n  " + "\n  ".join(problems))
