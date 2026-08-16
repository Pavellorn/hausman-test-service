"""Стратегии решения системы с разностью ковариационных матриц."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from hausman_service.domain.entities import InversionStrategy
from hausman_service.domain.errors import (
    NumericalCalculationError,
    SingularCovarianceDifferenceError,
    ZeroEffectiveRankError,
)

FloatMatrix = npt.NDArray[np.float64]
FloatVector = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LinearSolution:
    """Результат решения линейной системы и численная диагностика."""

    values: FloatVector
    rank: int
    condition_number: float | None
    warnings: tuple[str, ...] = ()


class MatrixSolver(Protocol):
    """Стратегия решения системы A*x=b."""

    def solve(
        self,
        matrix: FloatMatrix,
        vector: FloatVector,
        *,
        rank: int,
        relative_tolerance: float,
    ) -> LinearSolution:
        """Решает систему с учётом выбранной политики вырожденности."""
        ...


class StrictMatrixSolver:
    """Требует невырожденную и численно устойчивую матрицу."""

    def solve(
        self,
        matrix: FloatMatrix,
        vector: FloatVector,
        *,
        rank: int,
        relative_tolerance: float,
    ) -> LinearSolution:
        size = matrix.shape[0]
        if rank < size:
            raise SingularCovarianceDifferenceError(rank=rank, size=size)

        condition_number = float(np.linalg.cond(matrix))
        if not np.isfinite(condition_number) or condition_number > 1.0 / relative_tolerance:
            raise SingularCovarianceDifferenceError(rank=rank, size=size)

        try:
            values = np.asarray(np.linalg.solve(matrix, vector), dtype=np.float64)
        except np.linalg.LinAlgError as error:
            raise SingularCovarianceDifferenceError(rank=rank, size=size) from error
        return LinearSolution(
            values=values,
            rank=rank,
            condition_number=condition_number,
        )


class PseudoinverseMatrixSolver:
    """Использует псевдообратную матрицу Мура-Пенроуза."""

    def solve(
        self,
        matrix: FloatMatrix,
        vector: FloatVector,
        *,
        rank: int,
        relative_tolerance: float,
    ) -> LinearSolution:
        size = matrix.shape[0]
        if rank == 0:
            raise ZeroEffectiveRankError

        try:
            inverse = np.linalg.pinv(matrix, rcond=relative_tolerance, hermitian=True)
        except np.linalg.LinAlgError as error:
            raise NumericalCalculationError from error

        warnings: tuple[str, ...] = ()
        if rank < size:
            warnings = (
                "Разность ковариационных матриц имеет неполный ранг; "
                "использована псевдообратная матрица Мура — Пенроуза, "
                "а число степеней свободы уменьшено до её ранга.",
            )
        condition_number = float(np.linalg.cond(matrix)) if rank == size else None
        return LinearSolution(
            values=inverse @ vector,
            rank=rank,
            condition_number=condition_number,
            warnings=warnings,
        )


class MatrixSolverFactory:
    """Выбирает стратегию без условной логики в адаптере расчёта."""

    def __init__(self) -> None:
        self._solvers: dict[InversionStrategy, MatrixSolver] = {
            InversionStrategy.STRICT: StrictMatrixSolver(),
            InversionStrategy.PSEUDOINVERSE: PseudoinverseMatrixSolver(),
        }

    def create(self, strategy: InversionStrategy) -> MatrixSolver:
        return self._solvers[strategy]
