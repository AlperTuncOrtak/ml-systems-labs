"""Tests of drift detection and the retraining policy."""
import numpy as np
import pytest

from app.monitoring import drift_check, load_reference, psi, should_retrain
from conftest import CFG, REPO


@pytest.fixture(scope="module")
def reference():
    return load_reference(REPO / CFG["monitoring"]["reference"])


def test_psi_small_for_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=500)) < 0.1


def test_psi_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(1.0, size=500)) > 0.2


def test_no_alert_on_reference_like_data(reference):
    rng = np.random.default_rng(1)
    idx = rng.choice(len(reference["input_brightness"]), 500, replace=False)
    result = drift_check(reference, {k: v[idx] for k, v in reference.items()})
    assert not result["alert"], result["reasons"]


def test_alert_on_brightness_shift(reference):
    rng = np.random.default_rng(2)
    idx = rng.choice(len(reference["input_brightness"]), 500, replace=False)
    shifted = {k: v[idx] for k, v in reference.items()}
    shifted["input_brightness"] = shifted["input_brightness"] + 0.1
    result = drift_check(reference, shifted)
    assert result["alert"]
    assert result["features"]["input_brightness"]["ks_p"] < 0.01


@pytest.mark.parametrize("days, expected", [
    ([False, False, False], False),
    ([True, True, False], False),
    ([False, True, True], False),
    ([True, True, True], True),
    ([False, True, True, True], True),
])
def test_retrain_after_three_drift_days(days, expected):
    daily = [{"drift_alert": d, "accuracy": 0.92} for d in days]
    assert should_retrain(daily, reference_acc=0.92)[0] is expected


def test_retrain_on_accuracy_drop():
    assert should_retrain([{"drift_alert": False, "accuracy": 0.86}], reference_acc=0.92)[0]
    assert not should_retrain([{"drift_alert": False, "accuracy": 0.88}], reference_acc=0.92)[0]
