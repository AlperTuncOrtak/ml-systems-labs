"""Input schema of the service and the preprocessing that clients must apply.

Input:  "image": 28 x 28 grayscale, float32, normalised: (pixel / 255 - mean) / std, with the
        mean and std of the served artifact (GET /health returns them).
Output: 10 class probabilities (softmax), in the order of CLASSES.
"""
import numpy as np

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SHAPE = (28, 28)
TOLERANCE = 1e-3            # allows for float rounding of the range limits


class InputError(ValueError):
    """Raised for inputs that violate the schema; the API turns it into HTTP 400."""


def valid_range(mean, std):
    return (0.0 - mean) / std, (1.0 - mean) / std


def normalize_uint8(images, mean, std):
    """Raw pixels 0..255 (shape 28x28 or N x 28x28) -> normalised float32."""
    images = np.asarray(images)
    if images.shape[-2:] != SHAPE:
        raise InputError(f"expected images of shape (..., 28, 28), got {images.shape}")
    if images.min() < 0 or images.max() > 255:
        raise InputError("raw pixels must be in 0..255")
    return ((images.astype(np.float32) / 255.0 - mean) / std).astype(np.float32)


def validate_image(image, mean, std):
    """Check the schema of one normalised image and return it as a (1, 1, 28, 28) float32 array."""
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("image must be a 28 x 28 array of numbers") from None
    if arr.shape != SHAPE:
        raise InputError(f"image must have shape [28, 28], got {list(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = valid_range(mean, std)
    if arr.min() < lo - TOLERANCE or arr.max() > hi + TOLERANCE:
        raise InputError(
            f"values must be normalised pixels in [{lo:.4f}, {hi:.4f}], i.e. (pixel / 255 - {mean}) / {std}; "
            f"got min {arr.min():.4f}, max {arr.max():.4f}")
    return arr.reshape(1, 1, *SHAPE)


def raw_features(arr, mean, std):
    """Brightness (mean) and contrast (std) of one normalised image, in raw pixel units 0..1.
    These are logged for every request and compared with the training data for drift."""
    raw = arr.astype(np.float64) * std + mean
    return float(raw.mean()), float(raw.std())
