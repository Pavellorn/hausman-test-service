"""Pydantic-схемы входа и результата сценария тестирования."""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from hausman_service.domain.entities import InversionStrategy, TestDecision

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class ApplicationModel(BaseModel):
    """Общие строгие настройки схем приложения."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class CovarianceInput(ApplicationModel):
    """Матрица и явный порядок соответствующих ей параметров."""

    parameter_order: Annotated[list[str], Field(min_length=1)]
    values: Annotated[list[list[FiniteFloat]], Field(min_length=1)]


class ModelEstimateInput(ApplicationModel):
    """Готовые коэффициенты модели и их ковариационная матрица."""

    coefficients: Annotated[dict[str, FiniteFloat], Field(min_length=1)]
    covariance: CovarianceInput


class HausmanTestRequest(ApplicationModel):
    """Запрос сценария выполнения теста Хаусмана."""

    fe: ModelEstimateInput
    re: ModelEstimateInput
    alpha: Annotated[FiniteFloat, Field(gt=0.0, lt=1.0)] = 0.05
    singular_strategy: InversionStrategy = InversionStrategy.STRICT


class CalculationDiagnosticsOutput(ApplicationModel):
    """Показатели устойчивости матричного расчёта."""

    requested_strategy: InversionStrategy
    used_strategy: InversionStrategy
    covariance_difference_rank: int
    covariance_difference_size: int
    condition_number: FiniteFloat | None
    minimum_eigenvalue: FiniteFloat
    warnings: list[str]


class HausmanTestResponse(ApplicationModel):
    """Полезный для клиента результат проверки гипотезы."""

    test: str = "hausman"
    null_hypothesis: str = "Оценки случайных эффектов (RE) состоятельны."
    alternative_hypothesis: str = (
        "Оценки случайных эффектов (RE) несостоятельны; "
        "оценки фиксированных эффектов (FE) состоятельны."
    )
    statistic: FiniteFloat
    p_value: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    critical_value: FiniteFloat
    degrees_of_freedom: Annotated[int, Field(gt=0)]
    alpha: Annotated[FiniteFloat, Field(gt=0.0, lt=1.0)]
    decision: TestDecision
    interpretation: str
    coefficient_difference: dict[str, FiniteFloat]
    diagnostics: CalculationDiagnosticsOutput


class ErrorBody(ApplicationModel):
    """Единое описание ошибки HTTP API."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(ApplicationModel):
    """Конверт ошибки HTTP API."""

    error: ErrorBody
