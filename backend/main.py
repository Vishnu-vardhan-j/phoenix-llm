"""PHOENIX LLM service entrypoint.

Run with: uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from backend.api.errors import (
    APIError,
    api_error_handler,
    unhandled_error_handler,
    validation_error_handler,
)
from backend.api.router import api_router

app = FastAPI(
    title="PHOENIX LLM",
    version="v0.1.0",
    description="Healthcare language intelligence: decision support, not diagnosis.",
)
app.add_exception_handler(APIError, api_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)
app.add_exception_handler(Exception, unhandled_error_handler)
app.include_router(api_router)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {
        "service": "PHOENIX LLM",
        "version": "v0.1.0",
        "docs": "/docs",
        "health": "/api/v1/health",
        "api_base": "/api/v1",
    }


@app.get("/health", include_in_schema=False)
def health_alias() -> dict[str, str]:
    return {"status": "ok"}

