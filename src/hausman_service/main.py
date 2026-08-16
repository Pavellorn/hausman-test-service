"""Точка сборки ASGI-приложения."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dishka import AsyncContainer
from dishka.integrations.fastapi import setup_dishka
from fastapi import FastAPI

from hausman_service import __version__
from hausman_service.infrastructure.di import create_container
from hausman_service.presentation.error_handlers import register_error_handlers
from hausman_service.presentation.router import router


def create_app(container: AsyncContainer | None = None) -> FastAPI:
    """Создаёт приложение с заменяемым DI-контейнером для тестов."""

    application_container = container or create_container()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await application_container.close()

    application = FastAPI(
        title="Hausman Test Service",
        version=__version__,
        description=(
            "Выполняет тест спецификации Хаусмана для предварительно рассчитанных "
            "оценок с фиксированными и случайными эффектами."
        ),
        lifespan=lifespan,
    )
    application.include_router(router)
    register_error_handlers(application)
    setup_dishka(container=application_container, app=application)
    return application


app = create_app()
