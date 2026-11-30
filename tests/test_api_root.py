from app.core.constants import PROJECT_NAME, VERSION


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


def test_request_logging(client):
    from app.core.logging import logger

    captured: list[str] = []
    sink_id = logger.add(captured.append, format="{message}")
    try:
        response = client.get("/health")
        assert response.status_code == 200
        assert any("Incoming request: GET /health" in msg for msg in captured)
        assert any("Completed request: GET /health -> 200" in msg for msg in captured)
    finally:
        logger.remove(sink_id)


import pytest


@pytest.mark.anyio
async def test_lifespan_warmup_warning():
    from unittest.mock import patch

    from app.core.lifespan import lifespan
    from app.core.logging import logger
    from app.server import app

    captured: list[str] = []
    sink_id = logger.add(lambda msg: captured.append(str(msg)), level="INFO")
    try:
        with patch("app.core.lifespan.VehicleDetector.get_model", side_effect=RuntimeError("GPU warmup failure")):
            async with lifespan(app):
                pass
    finally:
        logger.remove(sink_id)

    assert any("WARNING" in msg and "warm" in msg.lower() for msg in captured)
    assert not any("successfully" in msg for msg in captured)



def test_exception_handlers():
    from fastapi.testclient import TestClient

    from app.core.contracts import ContractViolation
    from app.server import app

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

