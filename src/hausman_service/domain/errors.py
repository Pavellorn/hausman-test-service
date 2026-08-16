"""Ошибки, имеющие смысл в предметной области теста Хаусмана."""

from collections.abc import Mapping
from typing import Any


class HausmanError(Exception):
    """Базовая ошибка сервиса с безопасным для клиента описанием."""

    code = "hausman_error"

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})


class DomainValidationError(HausmanError):
    """Запрос корректен как JSON, но нарушает ограничения доменной модели."""

    code = "invalid_model_specification"


class EmptyModelError(DomainValidationError):
    code = "empty_model"

    def __init__(self) -> None:
        super().__init__("Модель должна содержать хотя бы один параметр.")


class InvalidParameterNameError(DomainValidationError):
    code = "invalid_parameter_name"

    def __init__(self, name: str) -> None:
        super().__init__(
            "Имена параметров должны быть непустыми и не должны содержать пробелов по краям.",
            details={"parameter": name},
        )


class DuplicateParameterError(DomainValidationError):
    code = "duplicate_parameter"

    def __init__(self, name: str) -> None:
        super().__init__("Имена параметров должны быть уникальными.", details={"parameter": name})


class NonFiniteValueError(DomainValidationError):
    code = "non_finite_value"

    def __init__(self, field: str) -> None:
        super().__init__(
            "Все числовые значения должны быть конечными.",
            details={"field": field},
        )


class CovarianceShapeError(DomainValidationError):
    code = "invalid_covariance_shape"

    def __init__(self, *, expected: int, rows: int, row_lengths: list[int]) -> None:
        super().__init__(
            "Ковариационная матрица должна быть квадратной "
            "и соответствовать количеству параметров.",
            details={"expected_size": expected, "rows": rows, "row_lengths": row_lengths},
        )


class CovarianceNotSymmetricError(DomainValidationError):
    code = "covariance_not_symmetric"

    def __init__(self, *, row: int, column: int) -> None:
        super().__init__(
            "Ковариационная матрица должна быть симметричной.",
            details={"row": row, "column": column},
        )


class ParameterSetMismatchError(DomainValidationError):
    code = "parameter_set_mismatch"

    def __init__(
        self,
        message: str,
        *,
        missing: list[str] | None = None,
        unexpected: list[str] | None = None,
    ) -> None:
        super().__init__(
            message,
            details={"missing": sorted(missing or []), "unexpected": sorted(unexpected or [])},
        )


class InvalidSignificanceLevelError(DomainValidationError):
    code = "invalid_significance_level"

    def __init__(self) -> None:
        super().__init__("Уровень значимости alpha должен быть между 0 и 1.")


class CalculationPreconditionError(HausmanError):
    """Входные оценки не позволяют корректно применить тест."""

    code = "calculation_precondition_failed"


class CovarianceNotPositiveSemidefiniteError(CalculationPreconditionError):
    code = "covariance_not_positive_semidefinite"

    def __init__(self, *, model: str, minimum_eigenvalue: float) -> None:
        super().__init__(
            "Ковариационная матрица должна быть положительно полуопределённой.",
            details={"model": model, "minimum_eigenvalue": minimum_eigenvalue},
        )


class IndefiniteCovarianceDifferenceError(CalculationPreconditionError):
    code = "indefinite_covariance_difference"

    def __init__(self, *, minimum_eigenvalue: float) -> None:
        super().__init__(
            "Разность ковариационных матриц FE и RE не является положительно полуопределённой.",
            details={"minimum_eigenvalue": minimum_eigenvalue},
        )


class SingularCovarianceDifferenceError(CalculationPreconditionError):
    code = "singular_covariance_difference"

    def __init__(self, *, rank: int, size: int) -> None:
        super().__init__(
            "Разность ковариационных матриц вырождена или численно неустойчива. "
            "Используйте стратегию 'pseudoinverse', если вывод при неполном ранге допустим.",
            details={"rank": rank, "size": size},
        )


class ZeroEffectiveRankError(CalculationPreconditionError):
    code = "zero_effective_rank"

    def __init__(self) -> None:
        super().__init__("Разность ковариационных матриц имеет нулевой эффективный ранг.")


class InvalidTestStatisticError(CalculationPreconditionError):
    code = "invalid_test_statistic"

    def __init__(self, statistic: float) -> None:
        super().__init__(
            "Вычисленная статистика Хаусмана отрицательна за пределами числовой погрешности.",
            details={"statistic": statistic},
        )


class NumericalCalculationError(HausmanError):
    """Непредвиденная ошибка численного алгоритма."""

    code = "numerical_calculation_failed"

    def __init__(self) -> None:
        super().__init__("Численный расчёт не удалось завершить.")
