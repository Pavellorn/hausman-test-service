"""Контрактные проверки HTTP API."""

from copy import deepcopy
from typing import Any

import pytest
from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_success_response(client: TestClient, valid_payload: dict[str, Any]) -> None:
    response = client.post("/api/v1/hausman-tests", json=valid_payload)

    assert response.status_code == 200
    body = response.json()
    assert body["test"] == "hausman"
    assert body["statistic"] == pytest.approx(3.5777777778)
    assert body["decision"] == "fail_to_reject_null"
    assert body["degrees_of_freedom"] == 2
    assert body["diagnostics"]["used_strategy"] == "strict"


def test_structural_validation_returns_422(
    client: TestClient,
    valid_payload: dict[str, Any],
) -> None:
    payload = deepcopy(valid_payload)
    payload["alpha"] = 2

    response = client.post("/api/v1/hausman-tests", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"
    assert response.json()["error"]["details"]["issues"][0]["location"] == ["body", "alpha"]


def test_semantic_validation_returns_400(
    client: TestClient,
    valid_payload: dict[str, Any],
) -> None:
    payload = deepcopy(valid_payload)
    payload["re"]["coefficients"] = {"const": 1.0, "age": 0.2}

    response = client.post("/api/v1/hausman-tests", json=payload)

    assert response.status_code == 400
    body = response.json()["error"]
    assert body["code"] == "parameter_set_mismatch"
    assert body["details"] == {"missing": ["age"], "unexpected": ["experience"]}


def test_strict_singular_error_suggests_pseudoinverse(
    client: TestClient,
    valid_payload: dict[str, Any],
) -> None:
    payload = deepcopy(valid_payload)
    payload["fe"]["covariance"]["values"] = [[0.09, 0.0], [0.0, 0.07]]

    response = client.post("/api/v1/hausman-tests", json=payload)

    assert response.status_code == 400
    body = response.json()["error"]
    assert body["code"] == "singular_covariance_difference"
    assert "pseudoinverse" in body["message"]


def test_pseudoinverse_success_contains_warning(
    client: TestClient,
    valid_payload: dict[str, Any],
) -> None:
    payload = deepcopy(valid_payload)
    payload["fe"]["covariance"]["values"] = [[0.09, 0.0], [0.0, 0.07]]
    payload["singular_strategy"] = "pseudoinverse"

    response = client.post("/api/v1/hausman-tests", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["degrees_of_freedom"] == 1
    assert body["diagnostics"]["condition_number"] is None
    assert len(body["diagnostics"]["warnings"]) == 1


def test_openapi_contains_declared_error_responses(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    responses = schema["paths"]["/api/v1/hausman-tests"]["post"]["responses"]

    assert {"200", "400", "422", "500"} <= set(responses)
