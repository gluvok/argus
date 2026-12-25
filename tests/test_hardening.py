"""Tests for runtime contracts, resource lifecycle, and error isolation."""

import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app.core.contracts import ContractViolation, ensure, require
from app.services.warmup import warm_up_models
from tests.helpers import create_test_jpeg


def test_require_and_ensure_raise_on_violation():
    with pytest.raises(ContractViolation, match="precondition"):
        require(False, "box must be non-empty")
    with pytest.raises(ContractViolation, match="postcondition"):
        ensure(False, "crop must be non-empty")


def test_require_passes_on_truthy():
    require(1, "fine")
    ensure("yes", "fine")


def test_contracts_survive_optimised_mode():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "from app.core.contracts import require, ContractViolation\n"
                "try: require(False, 'test'); print('LIVED')\n"
                "except ContractViolation: print('RAISED')\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "RAISED" in result.stdout, "contract check did not fire under -O; it has regressed to assert semantics"


def test_yolo_singleton_initializes_once(monkeypatch):
    import app.services.detector as yf
    from app.services.detector import VehicleDetector

    monkeypatch.setattr(VehicleDetector, "_model", None)
    with patch.object(yf, "YOLO") as build:
        assert VehicleDetector.get_model() is VehicleDetector.get_model()
    assert build.call_count == 1


def test_make_dummy_frame():
    from app.services.image_processing import make_dummy_frame

    frame = make_dummy_frame(64, 128)
    assert frame.shape == (64, 128, 3)
    assert frame.dtype == np.uint8


def test_warm_up_runs_every_model_once():
    with (
        patch("app.services.detector.VehicleDetector.get_model") as get_yolo,
        patch("app.services.warmup.get_fast_alpr_engine") as get_alpr,
        patch("app.services.warmup.get_rapidocr_engine") as get_rapid,
    ):
        assert warm_up_models() is True
    assert get_yolo.return_value.call_count == 1
    assert get_alpr.return_value.predict.call_count == 1
    assert get_rapid.return_value.call_count == 1


def test_warm_up_failure_is_non_fatal_and_the_other_models_still_warm_up():
    """onnxruntime's Fail/InvalidProtobuf derive from Exception directly; warm-up must still return False, not raise."""

    class OnnxFail(Exception):
        pass

    with (
        patch("app.services.detector.VehicleDetector.get_model", side_effect=TypeError("bad export")),
        patch("app.services.warmup.get_fast_alpr_engine", side_effect=OnnxFail("corrupt model")),
        patch("app.services.warmup.get_rapidocr_engine") as get_rapid,
    ):
        assert warm_up_models() is False
    assert get_rapid.return_value.call_count == 1


def test_warm_up_loads_all_three_rapidocr_models():
    """RapidOCR loads its classifier and recogniser only when the detector has found text in the frame."""
    from app.services.ocr.rapidocr import get_rapidocr_engine

    assert warm_up_models() is True
    engine = get_rapidocr_engine()
    assert engine.text_det is not None and engine.text_cls is not None and engine.text_rec is not None


def test_out_of_bounds_box_is_clamped():
    from app.services.detector.geometry import clamp_box

    assert clamp_box((-50, -50, 5000, 5000), 640, 480) == (0, 0, 640, 480)


def test_box_too_small_to_crop_is_rejected():
    from app.services.detector.geometry import clamp_box

    assert clamp_box((0, 0, 2, 2), 640, 480) is None


def test_image_loading_closes_its_source_handle():
    from app.services.image_processing import load_rgb

    img = load_rgb(create_test_jpeg(64, 64))

    assert img.size == (64, 64)
    assert img.mode == "RGB"
    assert getattr(img, "fp", None) is None


def test_no_orphaned_modules():
    """Every module in app/ is imported by another one (names on later lines of a parenthesised import are not seen)."""
    sources = {p: p.read_text() for p in Path("app").rglob("*.py")}
    for path in sources:
        if path.name in ("__init__.py", "server.py"):
            continue
        pkg, name = re.escape(".".join(path.parent.parts)), path.stem
        used = re.compile(rf"(?:from|import) {pkg}\.{name}\b|from {pkg} import [^\n]*\b{name}\b")
        assert any(used.search(src) for other, src in sources.items() if other != path), f"nothing imports {path}"


def test_public_package_exports_are_live():
    """Ensure app/__init__.py exports are all live, resolvable, and not dead imports."""
    import app

    assert hasattr(app, "__all__")
    for name in app.__all__:
        assert hasattr(app, name), f"Export {name} is dead or missing from app"
        assert getattr(app, name) is not None
