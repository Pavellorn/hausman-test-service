"""Проверки статистического адаптера и стратегий обращения матрицы."""

import pytest

from hausman_service.domain.entities import (
    CoefficientVector,
    CovarianceMatrix,
    HausmanSpecification,
    InversionStrategy,
    ModelEstimate,
    SignificanceLevel,
)
from hausman_service.domain.entities import (
    TestDecision as HausmanDecision,
)
from hausman_service.domain.errors import (
    CovarianceNotPositiveSemidefiniteError,
    IndefiniteCovarianceDifferenceError,
    SingularCovarianceDifferenceError,
    ZeroEffectiveRankError,
)
from hausman_service.infrastructure.hausman_calculator import ScipyHausmanCalculator


def specification(
    *,
    fe_coefficients: tuple[float, ...] = (1.2, 0.7),
    re_coefficients: tuple[float, ...] = (1.0, 0.2),
    fe_covariance: tuple[tuple[float, ...], ...] = ((0.09, 0.0), (0.0, 0.16)),
    re_covariance: tuple[tuple[float, ...], ...] = ((0.04, 0.0), (0.0, 0.07)),
    strategy: InversionStrategy = InversionStrategy.STRICT,
) -> HausmanSpecification:
    names = tuple(f"x{index}" for index in range(len(fe_coefficients)))
    return HausmanSpecification.create(
        fixed_effects=ModelEstimate(
            CoefficientVector(names, fe_coefficients),
            CovarianceMatrix(fe_covariance, names),
        ),
        random_effects=ModelEstimate(
            CoefficientVector(names, re_coefficients),
            CovarianceMatrix(re_covariance, names),
        ),
        alpha=SignificanceLevel(0.05),
        inversion_strategy=strategy,
    )


def test_calculates_classical_hausman_statistic() -> None:
    result = ScipyHausmanCalculator().calculate(specification())

    assert result.statistic == pytest.approx(3.5777777778)
    assert result.p_value == pytest.approx(0.167145, rel=1e-5)
    assert result.critical_value == pytest.approx(5.991465, rel=1e-5)
    assert result.degrees_of_freedom == 2
    assert result.decision is HausmanDecision.FAIL_TO_REJECT_NULL
    assert result.coefficient_difference == pytest.approx((0.2, 0.5))
    assert result.diagnostics.condition_number == pytest.approx(1.8)
    assert result.diagnostics.warnings == ()


def test_rejects_null_hypothesis_for_large_difference() -> None:
    result = ScipyHausmanCalculator().calculate(
        specification(fe_coefficients=(2.0, 1.2), re_coefficients=(1.0, 0.2))
    )

    assert result.decision is HausmanDecision.REJECT_NULL
    assert result.p_value < 0.05


def test_strict_strategy_rejects_singular_difference() -> None:
    data = specification(
        fe_covariance=((0.09, 0.0), (0.0, 0.07)),
        re_covariance=((0.04, 0.0), (0.0, 0.07)),
    )

    with pytest.raises(SingularCovarianceDifferenceError):
        ScipyHausmanCalculator().calculate(data)


def test_pseudoinverse_strategy_reduces_degrees_of_freedom() -> None:
    data = specification(
        fe_covariance=((0.09, 0.0), (0.0, 0.07)),
        re_covariance=((0.04, 0.0), (0.0, 0.07)),
        strategy=InversionStrategy.PSEUDOINVERSE,
    )

    result = ScipyHausmanCalculator().calculate(data)

    assert result.statistic == pytest.approx(0.8)
    assert result.degrees_of_freedom == 1
    assert result.diagnostics.condition_number is None
    assert result.diagnostics.warnings


def test_pseudoinverse_rejects_zero_rank() -> None:
    data = specification(
        fe_covariance=((0.04, 0.0), (0.0, 0.07)),
        re_covariance=((0.04, 0.0), (0.0, 0.07)),
        strategy=InversionStrategy.PSEUDOINVERSE,
    )

    with pytest.raises(ZeroEffectiveRankError):
        ScipyHausmanCalculator().calculate(data)


def test_rejects_non_psd_model_covariance() -> None:
    data = specification(fe_covariance=((1.0, 2.0), (2.0, 1.0)))

    with pytest.raises(CovarianceNotPositiveSemidefiniteError):
        ScipyHausmanCalculator().calculate(data)


def test_rejects_indefinite_covariance_difference() -> None:
    data = specification(
        fe_covariance=((0.09, 0.0), (0.0, 0.06)),
        re_covariance=((0.04, 0.0), (0.0, 0.07)),
    )

    with pytest.raises(IndefiniteCovarianceDifferenceError):
        ScipyHausmanCalculator().calculate(data)
