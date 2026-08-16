"""Конфигурация контейнера зависимостей Dishka."""

from dishka import AsyncContainer, Provider, Scope, make_async_container, provide
from dishka.integrations.fastapi import FastapiProvider

from hausman_service.application.interactor import HausmanTestInteractor
from hausman_service.application.ports import HausmanTestUseCase
from hausman_service.domain.ports import HausmanCalculator
from hausman_service.infrastructure.hausman_calculator import ScipyHausmanCalculator


class ApplicationProvider(Provider):
    """Связывает доменные и прикладные порты с реализациями."""

    @provide(scope=Scope.APP)
    def provide_calculator(self) -> HausmanCalculator:
        return ScipyHausmanCalculator()

    @provide(scope=Scope.REQUEST)
    def provide_use_case(self, calculator: HausmanCalculator) -> HausmanTestUseCase:
        return HausmanTestInteractor(calculator)


def create_container() -> AsyncContainer:
    """Создаёт production-контейнер приложения."""

    return make_async_container(ApplicationProvider(), FastapiProvider())
