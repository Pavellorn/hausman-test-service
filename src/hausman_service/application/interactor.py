"""Сценарий выполнения теста Хаусмана."""

from hausman_service.application.schemas import (
    CalculationDiagnosticsOutput,
    HausmanTestRequest,
    HausmanTestResponse,
    ModelEstimateInput,
)
from hausman_service.domain.entities import (
    CoefficientVector,
    CovarianceMatrix,
    HausmanSpecification,
    ModelEstimate,
    SignificanceLevel,
    TestDecision,
)
from hausman_service.domain.errors import ParameterSetMismatchError
from hausman_service.domain.ports import HausmanCalculator


class HausmanTestInteractor:
    """Собирает доменные сущности и запускает численный адаптер."""

    def __init__(self, calculator: HausmanCalculator) -> None:
        self._calculator = calculator

    def execute(self, request: HausmanTestRequest) -> HausmanTestResponse:
        fixed_effects = self._build_estimate(request.fe)
        random_effects = self._build_estimate(request.re)
        specification = HausmanSpecification.create(
            fixed_effects=fixed_effects,
            random_effects=random_effects,
            alpha=SignificanceLevel(request.alpha),
            inversion_strategy=request.singular_strategy,
        )

        result = self._calculator.calculate(specification)
        parameter_names = specification.fixed_effects.coefficients.names
        difference = dict(zip(parameter_names, result.coefficient_difference, strict=True))
        interpretation = self._interpret(result.decision)

        return HausmanTestResponse(
            statistic=result.statistic,
            p_value=result.p_value,
            critical_value=result.critical_value,
            degrees_of_freedom=result.degrees_of_freedom,
            alpha=specification.alpha.value,
            decision=result.decision,
            interpretation=interpretation,
            coefficient_difference=difference,
            diagnostics=CalculationDiagnosticsOutput(
                requested_strategy=result.diagnostics.requested_strategy,
                used_strategy=result.diagnostics.used_strategy,
                covariance_difference_rank=result.diagnostics.covariance_difference_rank,
                covariance_difference_size=result.diagnostics.covariance_difference_size,
                condition_number=result.diagnostics.condition_number,
                minimum_eigenvalue=result.diagnostics.minimum_eigenvalue,
                warnings=list(result.diagnostics.warnings),
            ),
        )

    @staticmethod
    def _build_estimate(source: ModelEstimateInput) -> ModelEstimate:
        order = tuple(source.covariance.parameter_order)
        coefficient_names = set(source.coefficients)
        covariance_names = set(order)
        if coefficient_names != covariance_names or len(order) != len(source.coefficients):
            raise ParameterSetMismatchError(
                "Coefficient keys and covariance parameter_order must match within a model.",
                missing=list(coefficient_names - covariance_names),
                unexpected=list(covariance_names - coefficient_names),
            )

        coefficients = CoefficientVector(
            names=order,
            values=tuple(source.coefficients[name] for name in order),
        )
        covariance = CovarianceMatrix(
            values=tuple(tuple(row) for row in source.covariance.values),
            parameter_names=order,
        )
        return ModelEstimate(coefficients=coefficients, covariance=covariance)

    @staticmethod
    def _interpret(decision: TestDecision) -> str:
        if decision is TestDecision.REJECT_NULL:
            return (
                "Нулевая гипотеза отклоняется: оценки RE несостоятельны при "
                "выбранном уровне значимости.\n"
                "Рекомендуется использовать модель FE."
            )
        return (
            "Нулевая гипотеза не отклоняется: данные не дают оснований сомневаться в "
            "состоятельности оценок RE при выбранном уровне значимости.\n"
            "Модель RE является предпочтительной."
        )
