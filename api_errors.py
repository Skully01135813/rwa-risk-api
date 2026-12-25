import logging

from typing import Literal

from fastapi import Request
from fastapi.exceptions import ResponseValidationError
from fastapi.responses import JSONResponse

from pydantic import BaseModel


logger = logging.getLogger(__name__)


class FinancialValidationErrorResponse(BaseModel):
    """Controlled financial data validation error."""

    detail: str = "Financial data validation failed"

    error_code: Literal[
        "FINANCIAL_DATA_VALIDATION_FAILED"
    ] = "FINANCIAL_DATA_VALIDATION_FAILED"

    human_review_required: Literal[True] = True


class APIResponseValidationError(BaseModel):
    """Controlled general response validation error."""

    detail: str = "API response validation failed"

    error_code: Literal[
        "API_RESPONSE_VALIDATION_FAILED"
    ] = "API_RESPONSE_VALIDATION_FAILED"

    human_review_required: Literal[True] = True


async def response_validation_exception_handler(
    request: Request,
    exc: ResponseValidationError,
) -> JSONResponse:
    """Return a safe response when outgoing data fails validation."""

    route = request.scope.get("route")

    route_path = getattr(
        route,
        "path",
        "unknown"
    )

    financial_routes = {
        "/portfolios/{portfolio_id}/summary",
        "/portfolios/{portfolio_id}/risk",
        "/properties/{property_id}/risk",
    }

    if route_path in financial_routes:
        error_response = FinancialValidationErrorResponse()

    else:
        error_response = APIResponseValidationError()

    # Log operational information only.
    # Never log raw financial data, exception bodies,
    # validation inputs or complete request URLs.

    logger.error(
        "Response validation failed: method=%s route=%s "
        "error_code=%s validation_error_count=%d",
        request.method,
        route_path,
        error_response.error_code,
        len(exc.errors()),
    )

    return JSONResponse(
        status_code=500,
        content=error_response.model_dump(mode="json"),
    )