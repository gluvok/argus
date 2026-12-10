"""Unit tests for deployment command generation and dry-run pipeline."""

import sysconfig
from unittest.mock import patch

import pytest

from scripts.deploy import deploy_remote, remote_user, run_cmd
from scripts.deploy_commands import (
    EXCLUDES,
    build_compile_cmd,
    build_prep_cmd,
    build_service_install_cmd,
    generate_systemd_unit,
)


def test_deploy_command_templates():
    """Verify prep, compile, and systemd install commands format correctly."""
    prep = build_prep_cmd("/opt/test")
    assert "/opt/test" in prep
    assert "curl -LsSf https://astral.sh/uv/install.sh" in prep

    compile_cmd = build_compile_cmd("/opt/test", 8080)
    assert "cd /opt/test && uv sync" in compile_cmd
    assert "--port 8080" in compile_cmd
    assert "rm -rf /opt/test/app" in compile_cmd

    install_cmd = build_service_install_cmd()
    assert "systemctl daemon-reload" in install_cmd
    assert "systemctl enable --now argus" in install_cmd


def test_generate_systemd_unit():
    """Verify systemd service unit string generation."""
    unit = generate_systemd_unit("testuser", "/opt/argus")
    assert "User=testuser" in unit
    assert "WorkingDirectory=/opt/argus" in unit
    assert "ExecStart=/opt/argus/run.sh" in unit


def test_compile_failure_stops_before_purge():
    """`set -e` ignores failures inside an && list, so the purge must be chained, not run after a `;`."""
    compile_cmd = build_compile_cmd("/opt/test", 8080)
    chain = compile_cmd.split("cd /opt/test && ", 1)[1]
    assert ";" not in chain.replace("\\n", "")
    assert chain.index("nuitka") < chain.index("rm -rf /opt/test/app")


def test_rsync_keeps_last_build():
    assert "--exclude=/app*.so" in EXCLUDES
    assert "--exclude=/run.sh" in EXCLUDES


def test_deploy_remote_dry_run_runs_nothing_and_writes_nothing(tmp_path):
    with (
        patch("scripts.deploy._ROOT", str(tmp_path)),
        patch("subprocess.run") as mock_subproc,
    ):
        deploy_remote("testuser@remote.host", dry_run=True)
    mock_subproc.assert_not_called()
    assert not (tmp_path / "dist").exists()


def test_remote_user_from_host_string():
    assert remote_user("pi@hermes.local") == "pi"


@patch("subprocess.run")
def test_remote_user_asks_the_pi_for_a_bare_host(mock_subproc):
    mock_subproc.return_value.returncode = 0
    mock_subproc.return_value.stdout = "gluvok\n"
    assert remote_user("hermes.local") == "gluvok"
    assert mock_subproc.call_args.args[0] == ["ssh", "hermes.local", "whoami"]


@patch("subprocess.run")
def test_run_cmd_failure(mock_subproc):
    """Verify run_cmd exits on non-zero returncode."""
    mock_subproc.return_value.returncode = 1
    with pytest.raises(SystemExit):
        run_cmd(["false"], dry_run=False)


def test_interpreter_is_gil_build():
    """cv2 and openvino have no working free-threaded build; .python-version pins 3.14+gil."""
    assert not sysconfig.get_config_var("Py_GIL_DISABLED")
