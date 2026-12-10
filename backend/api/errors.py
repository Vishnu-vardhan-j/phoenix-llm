"""Consistent, PHI-safe error responses."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("phoenix_llm.api")


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(message)


def envelope(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


async def api_error_handler(_request: Request, exc: APIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=envelope(exc.code, exc.message),
    )


async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # Do not echo submitted values: they may contain patient information.
    fields = [".".join(str(part) for part in error["loc"][1:]) for error in exc.errors()]
    return JSONResponse(
        status_code=422,
        content=envelope("validation_error", "Request validation failed") | {"fields": fields},
    )


async def unhandled_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error")
    return JSONResponse(
        status_code=500,
        content=envelope("internal_error", "An internal error occurred"),
    )
