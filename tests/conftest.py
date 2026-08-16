"""Общие фикстуры тестового набора."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hausman_service.main import create_app


@pytest.fixture
def valid_payload() -> dict[str, Any]:
    return {
        "fe": {
            "coefficients": {"const": 1.2, "experience": 0.7},
            "covariance": {
                "parameter_order": ["const", "experience"],
                "values": [[0.09, 0.0], [0.0, 0.16]],
            },
        },
        "re": {
            "coefficients": {"const": 1.0, "experience": 0.2},
            "covariance": {
                "parameter_order": ["const", "experience"],
                "values": [[0.04, 0.0], [0.0, 0.07]],
            },
        },
        "alpha": 0.05,
        "singular_strategy": "strict",
    }


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client
