import io
import os

import pytest
from PIL import Image

from tests.helpers import create_test_jpeg

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ENABLE_MULTI_VEHICLE_OCR"] = "false"

try:
    import torch

    torch.set_num_threads(1)
except ImportError:
    pass


@pytest.fixture
def sample_image_bytes():
    """Generates a small valid RGB JPEG image in memory for testing."""
    return create_test_jpeg(100, 100, color=(255, 0, 0))


@pytest.fixture
def sample_png_bytes():
    """Generates a small valid PNG image in memory for testing."""
    img = Image.new("RGB", (100, 100), color=(0, 255, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def sample_gif_bytes():
    """A valid GIF: decodable, but not an accepted upload format."""
    buf = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buf, format="GIF")
    return buf.getvalue()


@pytest.fixture
def client():
    """Provides a TestClient instance for testing FastAPI endpoints."""
    from fastapi.testclient import TestClient

    from app.server import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def logs():
    """Every log line written during the test, as 'LEVEL message'."""
    from app.core.logging import logger

    lines: list[str] = []
    sink_id = logger.add(lambda msg: lines.append(str(msg)), format="{level} {message}")
    yield lines
    logger.remove(sink_id)


@pytest.fixture(autouse=True)
def _reset_test_settings():
    """Ensure runtime settings remain strictly at their test baseline across test runs."""
    from app.core.config import settings

    settings.ENABLE_MULTI_VEHICLE_OCR = False
    yield
    settings.ENABLE_MULTI_VEHICLE_OCR = False


_session_exitstatus = 0


def pytest_sessionfinish(session: pytest.Session, exitstatus: int | pytest.ExitCode) -> None:
    global _session_exitstatus
    _session_exitstatus = int(exitstatus)


def pytest_unconfigure(config: pytest.Config) -> None:
    import sys

    if sys.platform == "darwin":
        os._exit(_session_exitstatus)

