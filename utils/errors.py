"""Typed API errors. Services raise these; the Flask layer turns them into JSON.

Keeping the HTTP status on the exception means services never import Flask.
"""
from __future__ import annotations

from typing import Any


class ApiError(Exception):
    """Base class for errors that are safe to show to the user."""

    status = 400
    code = "bad_request"

    def __init__(self, message: str, *, code: str | None = None, field: str | None = None,
                 status: int | None = None, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status:
            self.status = status
        self.field = field
        self.details = details


class ValidationError(ApiError):
    status = 422
    code = "validation_error"


class NotFoundError(ApiError):
    status = 404
    code = "not_found"


class PayloadTooLargeError(ApiError):
    status = 413
    code = "payload_too_large"


class UnsupportedMediaError(ApiError):
    status = 415
    code = "unsupported_media_type"


class RateLimitError(ApiError):
    status = 429
    code = "rate_limited"


class BusyError(ApiError):
    """The single expensive-compute slot is occupied."""

    status = 503
    code = "busy"


class OptionalDependencyError(ApiError):
    """An optional feature (UMAP) is not installed."""

    status = 501
    code = "optional_dependency_missing"
