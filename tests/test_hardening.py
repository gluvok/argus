"""
Tests for runtime contracts, bounds, resource lifecycle, and error isolation.
"""

import io
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.core.bounds import bounded
from app.core.contracts import ContractViolation, ensure, require
from app.services.pipeline import validate_plate_results
from tests.conftest import create_test_jpeg

# ---------------------------------------------------------------------------
# Runtime contracts (preconditions and postconditions)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Fixed loop and sequence bounds
# ---------------------------------------------------------------------------


def test_bounded_truncates_and_preserves_order():
    assert bounded(list(range(100)), 3, "things") == [0, 1, 2]


def test_bounded_passes_short_sequences_through():
    assert bounded([1, 2], 5, "things") == [1, 2]
    assert bounded([], 5, "things") == []
    assert bounded(None, 5, "things") == []


def test_bounded_rejects_a_nonsense_limit():
    with pytest.raises(ContractViolation):
        bounded([1, 2, 3], 0, "things")


# ---------------------------------------------------------------------------
# Model singleton initialization
# ---------------------------------------------------------------------------


def test_yolo_singleton_initializes_once():
    import app.services.detector as yf
    from app.services.detector import VehicleDetector

    builds = []

    def mock_build(_name):
        builds.append(1)
        return MagicMock()

    original = VehicleDetector._model
    try:
        VehicleDetector._model = None
        with patch.object(yf, "YOLO", side_effect=mock_build):
            m1 = VehicleDetector.get_model()
            m2 = VehicleDetector.get_model()
        assert m1 is m2
        assert len(builds) == 1
    finally:
        VehicleDetector._model = original


def test_vehicle_detector_warmup():
    from app.services.detector import VehicleDetector

    mock_model = MagicMock()
    original = VehicleDetector._model
    try:
        VehicleDetector._model = mock_model
        assert VehicleDetector.warm_up() is True
        assert mock_model.call_count == 1
    finally:
        VehicleDetector._model = original


def test_make_dummy_frame():
    from app.services.image_processing import make_dummy_frame

    frame = make_dummy_frame(64, 128)
    assert frame.shape == (64, 128, 3)
    assert frame.dtype == np.uint8


def test_ocr_engines_warmup():
    from app.services.ocr import warm_up_ocr

    mock_alpr = MagicMock()
    mock_rapid = MagicMock()
    with (
        patch("app.services.ocr.warmup.get_fast_alpr_engine", return_value=mock_alpr),
        patch("app.services.ocr.warmup.get_rapidocr_engine", return_value=mock_rapid),
    ):
        assert warm_up_ocr() is True
        assert mock_alpr.predict.call_count == 1
        assert mock_rapid.call_count == 1


def test_ocr_warmup_failure_from_onnxruntime_is_non_fatal():
    """onnxruntime's Fail/InvalidProtobuf derive from Exception directly; warm-up must still return False, not raise."""
    from app.services.ocr import warm_up_ocr

    class OnnxFail(Exception):
        pass

    with (
        patch("app.services.ocr.warmup.get_fast_alpr_engine", side_effect=OnnxFail("corrupt model")),
        patch("app.services.ocr.warmup.get_rapidocr_engine", return_value=MagicMock()),
    ):
        assert warm_up_ocr() is False


def test_load_rgb_converts_bgra_array_to_rgb():
    from app.services.image_processing import load_rgb

    bgra = np.zeros((4, 4, 4), dtype=np.uint8)
    bgra[..., 0] = 255  # blue in OpenCV order
    img = load_rgb(bgra)
    assert img.mode == "RGB"
    assert img.getpixel((0, 0)) == (0, 0, 255)


# ---------------------------------------------------------------------------
# Parameter validation and boundary clamping
# ---------------------------------------------------------------------------


def test_out_of_bounds_box_is_clamped():
    from app.services.detector.geometry import clamp_box

    assert clamp_box((-50, -50, 5000, 5000), 640, 480) == (0, 0, 640, 480)


def test_corner_swapped_box_is_repaired():
    from app.services.detector.geometry import clamp_box

    assert clamp_box((300, 200, 100, 50), 640, 480) == (100, 50, 300, 200)


@pytest.mark.parametrize("bad", [None, (), (1, 2), (0, 0, 2, 2), "nope", (0, 0, "x", 4)])
def test_unusable_boxes_are_rejected_not_cropped(bad):
    from app.services.detector.geometry import clamp_box

    assert clamp_box(bad, 640, 480) is None


def test_clamp_rejects_nonsense_image_dimensions():
    from app.services.detector.geometry import clamp_box

    with pytest.raises(ContractViolation):
        clamp_box((0, 0, 10, 10), 0, 480)


def test_malformed_provider_output_does_not_error():
    mixed = [
        {"plate": "RJ09GA0165", "state": "Rajasthan"},
        {"unexpected_key": "boom"},
        "not a dict",
        {"plate": "MH12AB1234"},
    ]
    results = validate_plate_results(mixed)

    assert [r.plate for r in results] == ["RJ09GA0165", "MH12AB1234"]


def test_non_list_provider_output_is_handled():
    assert validate_plate_results({"plate": "X"}) == []
    assert validate_plate_results(None) == []


# ---------------------------------------------------------------------------
# Bounded and promptly released resources
# ---------------------------------------------------------------------------


def test_image_loading_closes_its_source_handle():
    from app.services.image_processing import load_rgb

    buf = io.BytesIO(create_test_jpeg(64, 64))
    img = load_rgb(buf.getvalue())

    assert img.size == (64, 64)
    assert img.mode == "RGB"
    assert getattr(img, "fp", None) is None


def test_no_bare_image_open_outside_the_helper():
    import inspect

    from app.services import image_processing, ocr

    source = inspect.getsource(ocr)
    assert "Image.open(" not in source

    ip_source = inspect.getsource(image_processing)
    for line in ip_source.splitlines():
        if "Image.open(" in line:
            assert "with " in line, f"unmanaged Image.open: {line.strip()}"


# ---------------------------------------------------------------------------
# Dead code, obsolete module, and orphan file prevention
# ---------------------------------------------------------------------------


_FORBIDDEN_SUBPATHS = [
    "constants.py",
    "eval",
    "main.py",
    "schemas/error.py",
    "schemas/plate.py",
    "services/constants.py",
    "services/strategies",
    "services/base.py",
    "services/yolo_filter.py",
]

_EXPECTED_ACTIVE_FILES = {
    "__init__.py",
    "api/__init__.py",
    "api/dependencies.py",
    "api/errors.py",
    "api/router.py",
    "api/routes/__init__.py",
    "api/routes/info.py",
    "api/routes/recognition.py",
    "core/bounds.py",
    "core/config.py",
    "core/constants.py",
    "core/contracts.py",
    "core/exceptions.py",
    "core/lifespan.py",
    "core/logging.py",
    "core/middleware.py",
    "schemas.py",
    "server.py",
    "services/__init__.py",
    "services/detector/__init__.py",
    "services/detector/box.py",
    "services/detector/constants.py",
    "services/detector/detector.py",
    "services/detector/geometry.py",
    "services/detector/parser.py",
    "services/image_processing/__init__.py",
    "services/image_processing/constants.py",
    "services/image_processing/loader.py",
    "services/image_processing/transformer.py",
    "services/ocr/__init__.py",
    "services/ocr/extractor.py",
    "services/ocr/fast_alpr/__init__.py",
    "services/ocr/fast_alpr/engine.py",
    "services/ocr/fast_alpr/padding.py",
    "services/ocr/fast_alpr/runner.py",
    "services/ocr/rapidocr/__init__.py",
    "services/ocr/rapidocr/engine.py",
    "services/ocr/rapidocr/runner.py",
    "services/ocr/recognizer.py",
    "services/ocr/spatial/__init__.py",
    "services/ocr/spatial/candidates.py",
    "services/ocr/spatial/clustering.py",
    "services/ocr/spatial/enhancer.py",
    "services/ocr/spatial/geometry.py",
    "services/ocr/spatial/pairing.py",
    "services/ocr/spatial/suppression.py",
    "services/ocr/spatial/tokens.py",
    "services/ocr/strategies/__init__.py",
    "services/ocr/strategies/common.py",
    "services/ocr/strategies/fast_alpr.py",
    "services/ocr/strategies/rapidocr.py",
    "services/ocr/warmup.py",
    "services/pipeline/__init__.py",
    "services/pipeline/helpers.py",
    "services/pipeline/orchestrator.py",
    "services/plate_rules/__init__.py",
    "services/plate_rules/char_maps.py",
    "services/plate_rules/corrections.py",
    "services/plate_rules/decals.py",
    "services/plate_rules/expander.py",
    "services/plate_rules/filters.py",
    "services/plate_rules/normalizers.py",
    "services/plate_rules/parser.py",
    "services/plate_rules/resolver.py",
    "services/plate_rules/states.py",
}


def test_no_dead_or_orphaned_modules():
    """Ensure obsolete modules and directories remain deleted and no orphan files exist in app/."""
    import pathlib

    app_root = pathlib.Path("app")
    for subpath in _FORBIDDEN_SUBPATHS:
        path = app_root / subpath
        assert not path.exists(), f"Dead/obsolete code path was reintroduced: {path}"

    actual_files = {
        str(p.relative_to(app_root))
        for p in app_root.rglob("*.py")
        if "__pycache__" not in p.parts
    }
    unexpected = actual_files - _EXPECTED_ACTIVE_FILES
    assert not unexpected, f"Unexpected or dead files found in app/: {unexpected}"


def test_public_package_exports_are_live():
    """Ensure app/__init__.py exports are all live, resolvable, and not dead imports."""
    import app

    assert hasattr(app, "__all__")
    for name in app.__all__:
        assert hasattr(app, name), f"Export {name} is dead or missing from app"
        assert getattr(app, name) is not None

