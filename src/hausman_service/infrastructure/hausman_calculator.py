"""NumPy/SciPy-адаптер для вычисления теста Хаусмана."""

import numpy as np
from scipy.stats import chi2

from hausman_service.domain.entities import (
    CalculationDiagnostics,
    HausmanSpecification,
    HausmanTestResult,
    TestDecision,
)
from hausman_service.domain.errors import (
    CovarianceNotPositiveSemidefiniteError,
    IndefiniteCovarianceDifferenceError,
    InvalidTestStatisticError,
    NumericalCalculationError,
)
from hausman_service.infrastructure.matrix_solvers import FloatMatrix, MatrixSolverFactory


class ScipyHausmanCalculator:
    """Инкапсулирует численные библиотеки за доменным портом."""

    def __init__(
        self,
        solver_factory: MatrixSolverFactory | None = None,
        *,
        relative_tolerance: float = 1e-12,
        statistic_tolerance: float = 1e-10,
    ) -> None:
        self._solver_factory = solver_factory or MatrixSolverFactory()
        self._relative_tolerance = relative_tolerance
        self._statistic_tolerance = statistic_tolerance

    def calculate(self, specification: HausmanSpecification) -> HausmanTestResult:
        fe_coefficients = np.asarray(
            specification.fixed_effects.coefficients.values,
            dtype=np.float64,
        )
        re_coefficients = np.asarray(
            specification.random_effects.coefficients.values,
            dtype=np.float64,
        )
        fe_covariance = np.asarray(
            specification.fixed_effects.covariance.values,
            dtype=np.float64,
        )
        re_covariance = np.asarray(
            specification.random_effects.covariance.values,
            dtype=np.float64,
        )

        self._ensure_covariance_is_positive_semidefinite(fe_covariance, model="FE")
        self._ensure_covariance_is_positive_semidefinite(re_covariance, model="RE")

        coefficient_difference = fe_coefficients - re_coefficients
        covariance_difference = fe_covariance - re_covariance
        # Усреднение убирает только допустимый доменным слоем машинный шум асимметрии.
        covariance_difference = (covariance_difference + covariance_difference.T) / 2.0

        eigenvalues = self._eigenvalues(covariance_difference)
        minimum_eigenvalue = float(eigenvalues.min())
        tolerance = self._scaled_tolerance(eigenvalues)
        if minimum_eigenvalue < -tolerance:
            raise IndefiniteCovarianceDifferenceError(
                minimum_eigenvalue=minimum_eigenvalue,
            )

        rank = self._matrix_rank(covariance_difference)
        solver = self._solver_factory.create(specification.inversion_strategy)
        solution = solver.solve(
            covariance_difference,
            coefficient_difference,
            rank=rank,
            relative_tolerance=self._relative_tolerance,
        )

        statistic = float(coefficient_difference @ solution.values)
        warnings = list(solution.warnings)
        if -self._statistic_tolerance <= statistic < 0.0:
            statistic = 0.0
            warnings.append("A negligible negative statistic was clipped to zero.")
        elif statistic < 0.0:
            raise InvalidTestStatisticError(statistic)

        degrees_of_freedom = solution.rank
        p_value = float(chi2.sf(statistic, degrees_of_freedom))
        critical_value = float(chi2.ppf(1.0 - specification.alpha.value, degrees_of_freedom))
        decision = (
            TestDecision.REJECT_NULL
            if p_value < specification.alpha.value
            else TestDecision.FAIL_TO_REJECT_NULL
        )

        return HausmanTestResult(
            statistic=statistic,
            p_value=p_value,
            critical_value=critical_value,
            degrees_of_freedom=degrees_of_freedom,
            decision=decision,
            coefficient_difference=tuple(float(value) for value in coefficient_difference),
            diagnostics=CalculationDiagnostics(
                requested_strategy=specification.inversion_strategy,
                used_strategy=specification.inversion_strategy,
                covariance_difference_rank=solution.rank,
                covariance_difference_size=covariance_difference.shape[0],
                condition_number=solution.condition_number,
                minimum_eigenvalue=minimum_eigenvalue,
                warnings=tuple(warnings),
            ),
        )

    def _ensure_covariance_is_positive_semidefinite(
        self,
        covariance: FloatMatrix,
        *,
        model: str,
    ) -> None:
        eigenvalues = self._eigenvalues(covariance)
        minimum_eigenvalue = float(eigenvalues.min())
        if minimum_eigenvalue < -self._scaled_tolerance(eigenvalues):
            raise CovarianceNotPositiveSemidefiniteError(
                model=model,
                minimum_eigenvalue=minimum_eigenvalue,
            )

    def _eigenvalues(self, matrix: FloatMatrix) -> np.ndarray:
        try:
            return np.linalg.eigvalsh(matrix)
        except np.linalg.LinAlgError as error:
            raise NumericalCalculationError from error

    def _matrix_rank(self, matrix: FloatMatrix) -> int:
        try:
            singular_values = np.linalg.svd(matrix, compute_uv=False, hermitian=True)
        except np.linalg.LinAlgError as error:
            raise NumericalCalculationError from error
        maximum = float(singular_values.max(initial=0.0))
        tolerance = self._relative_tolerance * maximum
        return int(np.count_nonzero(singular_values > tolerance))

    def _scaled_tolerance(self, eigenvalues: np.ndarray) -> float:
        scale = max(float(np.max(np.abs(eigenvalues), initial=0.0)), 1.0)
        return self._relative_tolerance * scale
