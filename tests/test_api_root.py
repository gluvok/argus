from unittest.mock import patch

import pytest

from app.core.constants import PROJECT_NAME, VERSION
from app.core.lifespan import lifespan
from app.server import app


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == PROJECT_NAME
    assert data["version"] == VERSION


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == PROJECT_NAME
    assert data["version"] == VERSION
    assert data["status"] == "running"
    assert data["docs"] == "/docs"


def test_process_time_header(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "x-process-time-ms" in response.headers
    process_time = float(response.headers["x-process-time-ms"])
    assert process_time >= 0.0


def test_request_logging(client, logs):
    assert client.get("/health").status_code == 200
    assert any("Incoming request: GET /health" in line for line in logs)
    assert any("Completed request: GET /health -> 200" in line for line in logs)


@pytest.mark.anyio
async def test_lifespan_warmup_warning(logs):
    with patch("app.services.detector.VehicleDetector.get_model", side_effect=RuntimeError("GPU warmup failure")):
        async with lifespan(app):
            pass

    assert any("ERROR" in line and "GPU warmup failure" in line for line in logs)
    assert any("WARNING" in line and "warm" in line for line in logs)
    assert not any("successfully" in line for line in logs)


def test_exception_handlers():
    from fastapi.testclient import TestClient

    from app.core.contracts import ContractViolation

    @app.get("/_test_contract")
    def _raise_contract():
        raise ContractViolation("Test violation")

    @app.get("/_test_generic")
    def _raise_generic():
        raise ZeroDivisionError("division by zero")

    @app.get("/_test_val")
    def _raise_val(num: int):
        return {"num": num}

    client = TestClient(app, raise_server_exceptions=False)

    resp_contract = client.get("/_test_contract")
    assert resp_contract.status_code == 500
    assert resp_contract.json()["error_type"] == "ContractViolation"

    resp_val = client.get("/_test_val?num=invalid")
    assert resp_val.status_code == 422
    assert resp_val.json()["error_type"] == "RequestValidationError"

    resp_generic = client.get("/_test_generic")
    assert resp_generic.status_code == 500
    assert resp_generic.json()["error_type"] == "InternalServerError"
