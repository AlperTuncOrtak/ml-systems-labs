"""Locust user: sends real, correctly normalised test images to /predict with no think time,
so the number of users equals the number of requests in flight (closed loop)."""
import json
import os
from pathlib import Path

import numpy as np
import requests
from locust import HttpUser, constant, events, task

LAB = Path(__file__).resolve().parents[1]
HOST = os.environ.get("LOCUST_TARGET", "http://localhost:8000")
schema = requests.get(f"{HOST}/health", timeout=10).json()["input_schema"]
images = np.load(LAB / "tests" / "data" / "test_1000.npz")["images"][:200]
TIMES = []                 # exact client-side response times (Locust's CSV rounds percentiles to whole ms)


@events.request.add_listener
def _record(response_time, exception, **kw):
    if exception is None:
        TIMES.append(response_time)


@events.reset_stats.add_listener
def _reset(**kw):
    TIMES.clear()                          # --reset-stats: drop the ramp-up period


@events.quitting.add_listener
def _save(environment, **kw):
    out = os.environ.get("LOCUST_TIMES")
    if out:
        np.save(out, np.array(TIMES))


BODIES = [json.dumps({"image": np.round((img / 255.0 - schema["mean"]) / schema["std"], 5).tolist()})
          for img in images]


class Client(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.i = np.random.randint(len(BODIES))

    @task
    def predict(self):
        self.i = (self.i + 1) % len(BODIES)
        with self.client.post("/predict", data=BODIES[self.i], headers={"content-type": "application/json"},
                              catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
