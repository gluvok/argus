"""Guards for the Podman deployment and the interpreter it runs on."""

import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUADLET = (ROOT / "deploy" / "argus.container").read_text(encoding="utf-8").splitlines()


def test_quadlet_publishes_on_loopback_only():
    """Argus has no authentication, so the host side must never be reachable off-box."""
    assert [line for line in QUADLET if line.startswith("PublishPort=")] == ["PublishPort=127.0.0.1:8000:8000"]
    assert not any(line.startswith("Network=") for line in QUADLET)


def test_quadlet_auto_updates_from_ghcr():
    assert "Image=ghcr.io/gluvok/argus:latest" in QUADLET
    assert "AutoUpdate=registry" in QUADLET


def test_quadlet_keeps_the_downloaded_models():
    """Each start makes a new container; without this the Pi has no Fast-ALPR after a restart without internet."""
    assert "Volume=argus-models:/root/.cache" in QUADLET


def test_builds_of_main_run_one_after_another():
    """Side by side, an older commit could finish last and become the latest image."""
    import yaml

    concurrency = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["concurrency"]
    assert concurrency == {"group": "ci-${{ github.ref == 'refs/heads/main' && 'main' || github.run_id }}"}


def test_interpreter_is_gil_build():
    """cv2 and openvino have no working free-threaded build; .python-version pins 3.14+gil."""
    assert not sysconfig.get_config_var("Py_GIL_DISABLED")
