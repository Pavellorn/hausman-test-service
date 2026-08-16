"""Маршруты FastAPI."""

from dishka.integrations.fastapi import FromDishka, inject
from fastapi import APIRouter, status

from hausman_service.application.ports import HausmanTestUseCase
from hausman_service.application.schemas import (
    ErrorResponse,
    HausmanTestRequest,
    HausmanTestResponse,
)

router = APIRouter()


@router.get("/health", tags=["service"])
async def health() -> dict[str, str]:
    """Проверка доступности процесса без внешних зависимостей."""

    return {"status": "ok"}


@router.post(
    "/api/v1/hausman-tests",
    response_model=HausmanTestResponse,
    status_code=status.HTTP_200_OK,
    tags=["hausman"],
    summary="Выполнить тест спецификации Хаусмана",
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorResponse,
            "description": "Семантически некорректные оценки или не выполнены предусловия расчёта",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "model": ErrorResponse,
            "description": "Некорректная структура запроса или тип значения",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "Непредвиденная численная ошибка или ошибка сервера",
        },
    },
)
@inject
async def calculate_hausman_test(
    request: HausmanTestRequest,
    use_case: FromDishka[HausmanTestUseCase],
) -> HausmanTestResponse:
    """Выполняет сценарий и оставляет преобразование ошибок обработчикам приложения."""

    return use_case.execute(request)
