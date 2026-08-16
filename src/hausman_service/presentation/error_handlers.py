"""Единое отображение ошибок приложения в HTTP-ответы."""

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from hausman_service.application.schemas import ErrorBody, ErrorResponse
from hausman_service.domain.errors import (
    CalculationPreconditionError,
    DomainValidationError,
    NumericalCalculationError,
)

logger = logging.getLogger(__name__)


def _response(
    status_code: int,
    *,
    code: str,
    message: str,
    details: dict[str, Any],
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


def register_error_handlers(app: FastAPI) -> None:
    """Регистрирует ожидаемое соответствие ошибок кодам 400, 422 и 500."""

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        del request
        issues = [
            {
                "location": list(issue["loc"]),
                "message": issue["msg"],
                "type": issue["type"],
            }
            for issue in error.errors()
        ]
        return _response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="request_validation_failed",
            message="Request body validation failed.",
            details={"issues": issues},
        )

    @app.exception_handler(DomainValidationError)
    async def domain_validation_error_handler(
        request: Request,
        error: DomainValidationError,
    ) -> JSONResponse:
        del request
        return _response(
            status.HTTP_400_BAD_REQUEST,
            code=error.code,
            message=error.message,
            details=error.details,
        )

    @app.exception_handler(CalculationPreconditionError)
    async def calculation_precondition_error_handler(
        request: Request,
        error: CalculationPreconditionError,
    ) -> JSONResponse:
        del request
        return _response(
            status.HTTP_400_BAD_REQUEST,
            code=error.code,
            message=error.message,
            details=error.details,
        )

    @app.exception_handler(NumericalCalculationError)
    async def numerical_error_handler(
        request: Request,
        error: NumericalCalculationError,
    ) -> JSONResponse:
        del request
        logger.error(
            "Numerical calculation failed",
            exc_info=(type(error), error, error.__traceback__),
        )
        return _response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            code=error.code,
            message=error.message,
            details={},
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, error: Exception) -> JSONResponse:
        del request
        logger.error(
            "Unhandled application error",
            exc_info=(type(error), error, error.__traceback__),
        )
        return _response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="internal_server_error",
            message="Произошла непредвиденная ошибка сервера.",
            details={},
        )
