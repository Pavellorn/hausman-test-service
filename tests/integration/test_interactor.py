"""Интеграционные проверки сценария с реальным численным адаптером."""

import pytest

from hausman_service.application.interactor import HausmanTestInteractor
from hausman_service.application.schemas import HausmanTestRequest
from hausman_service.domain.entities import TestDecision as HausmanDecision
from hausman_service.domain.errors import ParameterSetMismatchError
from hausman_service.infrastructure.hausman_calculator import ScipyHausmanCalculator


def test_interactor_aligns_different_parameter_order(valid_payload: dict[str, object]) -> None:
    re_model = valid_payload["re"]
    assert isinstance(re_model, dict)
    covariance = re_model["covariance"]
    assert isinstance(covariance, dict)
    covariance["parameter_order"] = ["experience", "const"]
    covariance["values"] = [[0.07, 0.0], [0.0, 0.04]]

    request = HausmanTestRequest.model_validate(valid_payload)
    response = HausmanTestInteractor(ScipyHausmanCalculator()).execute(request)

    assert response.statistic == pytest.approx(3.5777777778)
    assert response.decision is HausmanDecision.FAIL_TO_REJECT_NULL
    assert response.coefficient_difference == pytest.approx({"const": 0.2, "experience": 0.5})
    assert "не отклоняется" in response.interpretation


def test_interactor_rejects_covariance_order_mismatch(valid_payload: dict[str, object]) -> None:
    fe_model = valid_payload["fe"]
    assert isinstance(fe_model, dict)
    covariance = fe_model["covariance"]
    assert isinstance(covariance, dict)
    covariance["parameter_order"] = ["const", "unknown"]
    request = HausmanTestRequest.model_validate(valid_payload)

    with pytest.raises(ParameterSetMismatchError) as error:
        HausmanTestInteractor(ScipyHausmanCalculator()).execute(request)

    assert error.value.details == {"missing": ["experience"], "unexpected": ["unknown"]}
