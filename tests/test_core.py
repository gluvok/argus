import pytest

from app.core import constants
from app.core.config import settings
from app.core.exceptions import (
    ANPRServiceError,
    InvalidImageError,
)


def test_settings_default_values():
    assert settings.ENABLE_MULTI_VEHICLE_OCR is False


def test_constants_default_values():
    assert constants.PROJECT_NAME == "Argus ANPR Microservice"
    assert constants.VERSION  # non-empty — exact value varies with installed package
    assert constants.YOLO_MODEL_NAME == "yolo26n_openvino_model"
    assert constants.VEHICLE_CONF_THRESH == 0.35
    assert constants.SERVER_HOST == "127.0.0.1"
    assert constants.SERVER_PORT == 8000


def test_ultralytics_config_dir_is_isolated():
    """YOLO_CONFIG_DIR must be set before ultralytics is imported, or it is ignored."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = {k: v for k, v in os.environ.items() if k != "YOLO_CONFIG_DIR"}
    code = "import app; from ultralytics.utils import USER_CONFIG_DIR; print(USER_CONFIG_DIR)"
    repo_root = Path(__file__).parents[1]
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=repo_root, capture_output=True, text=True, check=True)
    assert os.path.join(".cache", "ultralytics") in out.stdout


def test_settings_env_loading(monkeypatch):
    from app.core.config import Settings

    monkeypatch.setenv("ENABLE_MULTI_VEHICLE_OCR", "true")

    custom_settings = Settings()
    assert custom_settings.ENABLE_MULTI_VEHICLE_OCR is True


def test_anpr_service_error():
    err = ANPRServiceError("Base error message", status_code=500)
    assert err.message == "Base error message"
    assert err.status_code == 500
    assert str(err) == "Base error message"



def test_invalid_image_error():
    err = InvalidImageError("Unsupported image format")
    assert err.status_code == 400
    assert err.message == "Unsupported image format"


def test_contracts_require_and_ensure():
    from app.core.contracts import ContractViolation, ensure, require

    require(True, "should not raise")
    ensure(True, "should not raise")

    with pytest.raises(ContractViolation, match="precondition failed"):
        require(False, "precondition check failed")

    with pytest.raises(ContractViolation, match="postcondition failed"):
        ensure(False, "postcondition check failed")


def test_contracts_bounded():
    from app.core.bounds import bounded
    from app.core.contracts import ContractViolation

    assert bounded(None, 5, "empty") == []
    assert bounded([1, 2], 5, "small") == [1, 2]
    assert bounded([1, 2, 3, 4], 2, "truncated") == [1, 2]

    with pytest.raises(ContractViolation, match="limit must be positive"):
        bounded([1], 0, "invalid limit")
