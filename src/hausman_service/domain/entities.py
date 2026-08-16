"""Сущности и value objects предметной области."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isclose, isfinite

from hausman_service.domain.errors import (
    CovarianceNotSymmetricError,
    CovarianceShapeError,
    DuplicateParameterError,
    EmptyModelError,
    InvalidParameterNameError,
    InvalidSignificanceLevelError,
    NonFiniteValueError,
    ParameterSetMismatchError,
)

SYMMETRY_ABSOLUTE_TOLERANCE = 1e-10


class InversionStrategy(StrEnum):
    """Стратегия обращения разности ковариационных матриц."""

    STRICT = "strict"
    PSEUDOINVERSE = "pseudoinverse"


class TestDecision(StrEnum):
    """Результат проверки нулевой гипотезы."""

    REJECT_NULL = "reject_null"
    FAIL_TO_REJECT_NULL = "fail_to_reject_null"


@dataclass(frozen=True, slots=True)
class CoefficientVector:
    """Именованный вектор оценок коэффициентов."""

    names: tuple[str, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.names:
            raise EmptyModelError
        if len(self.names) != len(self.values):
            raise ParameterSetMismatchError(
                "Количество имён коэффициентов и значений должно совпадать."
            )

        seen: set[str] = set()
        for name in self.names:
            if not name or name != name.strip():
                raise InvalidParameterNameError(name)
            if name in seen:
                raise DuplicateParameterError(name)
            seen.add(name)

        if not all(isfinite(value) for value in self.values):
            raise NonFiniteValueError("coefficients")

    def reordered(self, order: tuple[str, ...]) -> CoefficientVector:
        """Возвращает вектор в заданном порядке параметров."""

        if set(order) != set(self.names) or len(order) != len(self.names):
            raise ParameterSetMismatchError(
                "The requested order must contain exactly the model parameters.",
                missing=list(set(self.names) - set(order)),
                unexpected=list(set(order) - set(self.names)),
            )
        value_by_name = dict(zip(self.names, self.values, strict=True))
        return CoefficientVector(order, tuple(value_by_name[name] for name in order))


@dataclass(frozen=True, slots=True)
class CovarianceMatrix:
    """Симметричная ковариационная матрица фиксированного размера."""

    values: tuple[tuple[float, ...], ...]
    parameter_names: tuple[str, ...]

    def __post_init__(self) -> None:
        expected = len(self.parameter_names)
        seen: set[str] = set()
        for name in self.parameter_names:
            if not name or name != name.strip():
                raise InvalidParameterNameError(name)
            if name in seen:
                raise DuplicateParameterError(name)
            seen.add(name)

        rows = len(self.values)
        row_lengths = [len(row) for row in self.values]
        if expected == 0:
            raise EmptyModelError
        if rows != expected or any(length != expected for length in row_lengths):
            raise CovarianceShapeError(
                expected=expected,
                rows=rows,
                row_lengths=row_lengths,
            )
        if not all(isfinite(value) for row in self.values for value in row):
            raise NonFiniteValueError("covariance")

        for row in range(expected):
            for column in range(row + 1, expected):
                if not isclose(
                    self.values[row][column],
                    self.values[column][row],
                    rel_tol=0.0,
                    abs_tol=SYMMETRY_ABSOLUTE_TOLERANCE,
                ):
                    raise CovarianceNotSymmetricError(row=row, column=column)

    def reordered(self, order: tuple[str, ...]) -> CovarianceMatrix:
        """Одновременно переставляет строки и столбцы матрицы."""

        if set(order) != set(self.parameter_names) or len(order) != len(self.parameter_names):
            raise ParameterSetMismatchError(
                "Covariance order must contain exactly the model parameters.",
                missing=list(set(self.parameter_names) - set(order)),
                unexpected=list(set(order) - set(self.parameter_names)),
            )
        indexes = {name: index for index, name in enumerate(self.parameter_names)}
        reordered_values = tuple(
            tuple(self.values[indexes[row_name]][indexes[column_name]] for column_name in order)
            for row_name in order
        )
        return CovarianceMatrix(reordered_values, order)


@dataclass(frozen=True, slots=True)
class ModelEstimate:
    """Готовая оценка модели и её ковариация."""

    coefficients: CoefficientVector
    covariance: CovarianceMatrix

    def __post_init__(self) -> None:
        coefficient_names = set(self.coefficients.names)
        covariance_names = set(self.covariance.parameter_names)
        if self.coefficients.names != self.covariance.parameter_names:
            raise ParameterSetMismatchError(
                "Coefficient and covariance parameters must match in the same order "
                "within a model.",
                missing=list(coefficient_names - covariance_names),
                unexpected=list(covariance_names - coefficient_names),
            )

    def reordered(self, order: tuple[str, ...]) -> ModelEstimate:
        return ModelEstimate(
            coefficients=self.coefficients.reordered(order),
            covariance=self.covariance.reordered(order),
        )


@dataclass(frozen=True, slots=True)
class SignificanceLevel:
    """Уровень значимости теста."""

    value: float

    def __post_init__(self) -> None:
        if not isfinite(self.value) or not 0.0 < self.value < 1.0:
            raise InvalidSignificanceLevelError


@dataclass(frozen=True, slots=True)
class HausmanSpecification:
    """Полностью согласованный набор данных для теста Хаусмана."""

    fixed_effects: ModelEstimate
    random_effects: ModelEstimate
    alpha: SignificanceLevel
    inversion_strategy: InversionStrategy

    @classmethod
    def create(
        cls,
        *,
        fixed_effects: ModelEstimate,
        random_effects: ModelEstimate,
        alpha: SignificanceLevel,
        inversion_strategy: InversionStrategy,
    ) -> HausmanSpecification:
        fe_names = fixed_effects.coefficients.names
        re_names = random_effects.coefficients.names
        if set(fe_names) != set(re_names) or len(fe_names) != len(re_names):
            raise ParameterSetMismatchError(
                "FE and RE models must contain the same parameters.",
                missing=list(set(fe_names) - set(re_names)),
                unexpected=list(set(re_names) - set(fe_names)),
            )
        return cls(
            fixed_effects=fixed_effects.reordered(fe_names),
            random_effects=random_effects.reordered(fe_names),
            alpha=alpha,
            inversion_strategy=inversion_strategy,
        )


@dataclass(frozen=True, slots=True)
class CalculationDiagnostics:
    """Диагностика матричных операций, полезная для проверки результата."""

    requested_strategy: InversionStrategy
    used_strategy: InversionStrategy
    covariance_difference_rank: int
    covariance_difference_size: int
    condition_number: float | None
    minimum_eigenvalue: float
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HausmanTestResult:
    """Статистический результат без привязки к HTTP или Pydantic."""

    statistic: float
    p_value: float
    critical_value: float
    degrees_of_freedom: int
    decision: TestDecision
    coefficient_difference: tuple[float, ...]
    diagnostics: CalculationDiagnostics
