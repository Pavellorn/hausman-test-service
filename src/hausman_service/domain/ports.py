"""Порты доменного слоя."""

from typing import Protocol

from hausman_service.domain.entities import HausmanSpecification, HausmanTestResult


class HausmanCalculator(Protocol):
    """Порт численного вычисления статистики Хаусмана."""

    def calculate(self, specification: HausmanSpecification) -> HausmanTestResult:
        """Выполняет тест для уже рассчитанных оценок FE и RE."""
        ...
