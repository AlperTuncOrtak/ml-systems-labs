"""Unit tests of the preprocessing and input validation."""
import numpy as np
import pytest

from app.preprocess import InputError, normalize_uint8, raw_features, valid_range, validate_image

MEAN, STD = 0.2860, 0.3530


def test_normalize_known_values():
    img = np.array([[0, 255] * 14] * 28, dtype=np.uint8)
    out = normalize_uint8(img, MEAN, STD)
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx((0 - MEAN) / STD, abs=1e-6)
    assert out[0, 1] == pytest.approx((1 - MEAN) / STD, abs=1e-6)


def test_normalize_keeps_batch_shape():
    assert normalize_uint8(np.zeros((5, 28, 28), np.uint8), MEAN, STD).shape == (5, 28, 28)


@pytest.mark.parametrize("bad", [np.zeros((28, 27)), np.full((28, 28), 300), np.full((28, 28), -1)])
def test_normalize_rejects_bad_raw_input(bad):
    with pytest.raises(InputError):
        normalize_uint8(bad, MEAN, STD)


def test_valid_range_matches_normalisation():
    lo, hi = valid_range(MEAN, STD)
    assert lo == pytest.approx(-0.8102, abs=1e-4) and hi == pytest.approx(2.0227, abs=1e-4)


def test_validate_accepts_normalised_image():
    x = validate_image(normalize_uint8(np.full((28, 28), 128, np.uint8), MEAN, STD).tolist(), MEAN, STD)
    assert x.shape == (1, 1, 28, 28) and x.dtype == np.float32


@pytest.mark.parametrize("image, message", [
    (np.zeros((28, 27)).tolist(), "shape"),
    (np.zeros((784,)).tolist(), "shape"),
    ([[0.0] * 28] * 27 + [[0.0] * 27], "28 x 28"),             # ragged
    (np.full((28, 28), 255.0).tolist(), "normalised"),          # forgot to normalise
    (np.full((28, 28), -5.0).tolist(), "normalised"),
    ([[float("nan")] * 28] * 28, "NaN"),
])
def test_validate_rejects(image, message):
    with pytest.raises(InputError, match=message):
        validate_image(image, MEAN, STD)


def test_raw_features_recover_pixel_statistics():
    raw = np.random.default_rng(0).integers(0, 256, (28, 28)).astype(np.uint8)
    b, c = raw_features(normalize_uint8(raw, MEAN, STD), MEAN, STD)
    assert b == pytest.approx(raw.mean() / 255, abs=1e-5)
    assert c == pytest.approx(raw.std() / 255, abs=1e-5)
