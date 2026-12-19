"""Regression test: accuracy on the fixed 1,000 test images must not fall below
(reference accuracy from Lab 8 / the project) - 0.02, for every served artifact."""
import pytest
import torch

from app.main import load_artifact
from app.preprocess import normalize_uint8
from conftest import CFG


@pytest.mark.parametrize("name", list(CFG["artifacts"]))
def test_accuracy_not_below_threshold(name, fixture_images):
    images, labels = fixture_images
    model, spec, _ = load_artifact(name)
    x = torch.from_numpy(normalize_uint8(images, spec["mean"], spec["std"])).unsqueeze(1)
    with torch.inference_mode():
        acc = (model(x).argmax(1).numpy() == labels).mean()
    threshold = spec["reference_acc"] - CFG["regression"]["allowed_drop"]
    print(f"{name}: accuracy {acc:.4f} on 1,000 fixed images, threshold {threshold:.4f}")
    assert acc >= threshold, f"{name}: accuracy {acc:.4f} < threshold {threshold:.4f}"
