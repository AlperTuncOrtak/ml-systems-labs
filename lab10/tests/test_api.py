"""API tests with FastAPI's TestClient (no server or network needed)."""
import json

import numpy as np
import pytest

from app.preprocess import CLASSES, normalize_uint8


@pytest.fixture(scope="module")
def schema(client):
    return client.get("/health").json()["input_schema"]


def payload(raw, schema):
    return {"image": normalize_uint8(raw, schema["mean"], schema["std"]).tolist()}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok" and h["model"] == "structured_50"
    assert len(h["sha256"]) == 64
    assert h["input_schema"]["shape"] == [28, 28] and len(h["output_schema"]["classes"]) == 10


def test_predict_valid(client, schema, fixture_images):
    images, labels = fixture_images
    r = client.post("/predict", json=payload(images[0], schema))
    assert r.status_code == 200
    out = r.json()
    assert len(out["probabilities"]) == 10
    assert sum(out["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert out["predicted_class"] == int(np.argmax(out["probabilities"]))
    assert out["label"] == CLASSES[out["predicted_class"]]
    assert out["confidence"] == pytest.approx(max(out["probabilities"]))


def test_predictions_mostly_correct(client, schema, fixture_images):
    images, labels = fixture_images
    preds = [client.post("/predict", json=payload(images[i], schema)).json()["predicted_class"] for i in range(50)]
    assert np.mean(np.array(preds) == labels[:50]) >= 0.8


@pytest.mark.parametrize("body, part", [
    ({"image": np.zeros((28, 27)).tolist()}, "shape"),
    ({"image": np.zeros((14, 14)).tolist()}, "shape"),
    ({"image": np.full((28, 28), 200.0).tolist()}, "normalised"),     # raw pixels, not normalised
    ({"image": [["a"] * 28] * 28}, "image"),                          # not numbers
    ({"pixels": np.zeros((28, 28)).tolist()}, "image"),               # wrong field name
    ({}, "image"),
])
def test_invalid_input_returns_400(client, body, part):
    r = client.post("/predict", json=body)
    assert r.status_code == 400
    assert part in r.json()["detail"]


def test_nan_returns_400(client):
    body = '{"image": [' + ",".join(["[" + ",".join(["NaN"] * 28) + "]"] * 28) + "]}"
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_invalid_json_returns_400(client):
    r = client.post("/predict", content="not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_model_loaded_once(client, schema, fixture_images):
    images, _ = fixture_images
    before = client.get("/health").json()["load_count"]
    for i in range(20):
        client.post("/predict", json=payload(images[i], schema))
    assert before == 1
    assert client.get("/health").json()["load_count"] == before


def test_every_request_is_logged(client, schema, fixture_images):
    images, _ = fixture_images
    n0 = len(client.log_path.read_text().splitlines())
    client.post("/predict", json=payload(images[1], schema))
    client.post("/predict", json={"image": [[0.0] * 3]})
    rows = [json.loads(l) for l in client.log_path.read_text().splitlines()][n0:]
    assert [r["status"] for r in rows] == [200, 400]
    ok = rows[0]
    for key in ["time", "input_hash", "prediction", "confidence", "latency_ms",
                "input_brightness", "input_contrast"]:
        assert ok[key] is not None
    assert rows[1]["error"]
