"""Контракт сценария использования для слоя представления."""

from typing import Protocol

from hausman_service.application.schemas import HausmanTestRequest, HausmanTestResponse


class HausmanTestUseCase(Protocol):
    """Порт выполнения пользовательского сценария."""

    def execute(self, request: HausmanTestRequest) -> HausmanTestResponse:
        """Проверяет согласованность RE-оценок."""
        ...
