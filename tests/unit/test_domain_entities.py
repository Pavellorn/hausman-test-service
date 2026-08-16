"""Проверки инвариантов доменных сущностей."""

import pytest

from hausman_service.domain.entities import (
    CoefficientVector,
    CovarianceMatrix,
    HausmanSpecification,
    InversionStrategy,
    ModelEstimate,
    SignificanceLevel,
)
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


def estimate(names: tuple[str, ...], values: tuple[float, ...]) -> ModelEstimate:
    size = len(names)
    covariance = tuple(
        tuple(1.0 if row == column else 0.0 for column in range(size)) for row in range(size)
    )
    return ModelEstimate(
        CoefficientVector(names, values),
        CovarianceMatrix(covariance, names),
    )


def test_coefficient_vector_rejects_empty_model() -> None:
    with pytest.raises(EmptyModelError):
        CoefficientVector((), ())


@pytest.mark.parametrize("name", ["", " x", "x "])
def test_coefficient_vector_rejects_invalid_name(name: str) -> None:
    with pytest.raises(InvalidParameterNameError):
        CoefficientVector((name,), (1.0,))


def test_coefficient_vector_rejects_duplicates_and_non_finite_values() -> None:
    with pytest.raises(DuplicateParameterError):
        CoefficientVector(("x", "x"), (1.0, 2.0))
    with pytest.raises(NonFiniteValueError):
        CoefficientVector(("x",), (float("nan"),))


def test_coefficient_vector_reorders_values_by_name() -> None:
    vector = CoefficientVector(("x", "y"), (1.0, 2.0))

    reordered = vector.reordered(("y", "x"))

    assert reordered.names == ("y", "x")
    assert reordered.values == (2.0, 1.0)


def test_coefficient_vector_rejects_unknown_reorder() -> None:
    vector = CoefficientVector(("x", "y"), (1.0, 2.0))

    with pytest.raises(ParameterSetMismatchError):
        vector.reordered(("x", "z"))


def test_covariance_rejects_wrong_shape_non_finite_and_asymmetry() -> None:
    with pytest.raises(CovarianceShapeError):
        CovarianceMatrix(((1.0, 0.0),), ("x", "y"))
    with pytest.raises(NonFiniteValueError):
        CovarianceMatrix(((float("inf"),),), ("x",))
    with pytest.raises(CovarianceNotSymmetricError):
        CovarianceMatrix(((1.0, 0.1), (0.2, 1.0)), ("x", "y"))


def test_covariance_rejects_duplicate_parameter_names() -> None:
    with pytest.raises(DuplicateParameterError):
        CovarianceMatrix(((1.0, 0.0), (0.0, 1.0)), ("x", "x"))


def test_covariance_reorders_rows_and_columns() -> None:
    covariance = CovarianceMatrix(((1.0, 0.2), (0.2, 3.0)), ("x", "y"))

    reordered = covariance.reordered(("y", "x"))

    assert reordered.values == ((3.0, 0.2), (0.2, 1.0))


def test_model_estimate_requires_matching_coefficient_and_covariance_names() -> None:
    with pytest.raises(ParameterSetMismatchError):
        ModelEstimate(
            CoefficientVector(("x",), (1.0,)),
            CovarianceMatrix(((1.0,),), ("y",)),
        )

    with pytest.raises(ParameterSetMismatchError):
        ModelEstimate(
            CoefficientVector(("x", "y"), (1.0, 2.0)),
            CovarianceMatrix(((1.0, 0.0), (0.0, 1.0)), ("y", "x")),
        )


def test_specification_aligns_re_model_to_fe_order() -> None:
    specification = HausmanSpecification.create(
        fixed_effects=estimate(("x", "y"), (1.0, 2.0)),
        random_effects=estimate(("y", "x"), (3.0, 4.0)),
        alpha=SignificanceLevel(0.05),
        inversion_strategy=InversionStrategy.STRICT,
    )

    assert specification.random_effects.coefficients.names == ("x", "y")
    assert specification.random_effects.coefficients.values == (4.0, 3.0)


def test_specification_rejects_different_parameter_sets() -> None:
    with pytest.raises(ParameterSetMismatchError):
        HausmanSpecification.create(
            fixed_effects=estimate(("x",), (1.0,)),
            random_effects=estimate(("y",), (1.0,)),
            alpha=SignificanceLevel(0.05),
            inversion_strategy=InversionStrategy.STRICT,
        )


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, float("nan")])
def test_significance_level_rejects_invalid_values(alpha: float) -> None:
    with pytest.raises(InvalidSignificanceLevelError):
        SignificanceLevel(alpha)
