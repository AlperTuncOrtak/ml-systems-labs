import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
sys.path.insert(0, str(LAB))

CFG = yaml.safe_load((LAB / "config.yaml").read_text())


@pytest.fixture(scope="session")
def fixture_images():
    d = np.load(REPO / CFG["regression"]["fixture"])
    return d["images"], d["labels"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """One service instance per test module, logging to a temporary file."""
    import os
    from fastapi.testclient import TestClient
    log = tmp_path_factory.mktemp("logs") / "requests.jsonl"
    os.environ["REQUEST_LOG"] = str(log)
    os.environ.pop("MODEL_NAME", None)
    from app.main import app
    with TestClient(app) as c:
        c.log_path = log
        yield c
