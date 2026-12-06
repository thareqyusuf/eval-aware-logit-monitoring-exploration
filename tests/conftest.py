import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))


@pytest.fixture(scope="session")
def toy_dir(tmp_path_factory) -> Path:
    from toy import build_toy_model

    path = tmp_path_factory.mktemp("toy_model")
    build_toy_model(path)
    return path


@pytest.fixture(scope="session")
def toy_backend(toy_dir):
    from logit_monitor.backends import HFBackend

    return HFBackend(str(toy_dir), device="cpu")
