"""Controlled in-process execution of read-only financial tools."""

import json
import logging

from decimal import Decimal
from pathlib import Path

from database import DATABASE_PATH

from repositories import (
    list_portfolios,
    list_properties,
)

from portfolio_risk_assessment import (
    assess_portfolio_risk,
)

from property_risk_assessment import (
    assess_property_risk,
)

from ai_intelligence.tool_definitions import (
    get_tool_definition,
)

from ai_intelligence.tool_executor import (
    MAX_RESPONSE_BYTES,
    ToolExecutionError,
    validate_tool_arguments,
    validate_tool_response,
)


logger = logging.getLogger(__name__)


def serialize_financial_value(value):
    """Preserve exact decimal values during JSON serialization."""

    if isinstance(value, Decimal):

        if not value.is_finite():
            raise ValueError(
                "Non-finite financial decimal."
            )

        return str(value)

    raise TypeError(
        "Unsupported financial response value."
    )


def retrieve_local_financial_data(
    tool_name,
    arguments,
    db_path,
):
    """Retrieve data using approved financial functions."""

    arguments = validate_tool_arguments(
        tool_name,
        arguments,
    )

    if tool_name == "list_portfolios":

        return list_portfolios(
            db_path
        )

    if tool_name == "list_properties":

        portfolio_id = arguments["portfolio_id"]

        portfolios = list_portfolios(
            db_path
        )

        portfolio_exists = any(
            portfolio["id"] == portfolio_id
            for portfolio in portfolios
        )

        if not portfolio_exists:

            raise ToolExecutionError(
                "ASSET_NOT_FOUND",
                "The requested asset was not found.",
            )

        return list_properties(
            portfolio_id,
            db_path,
        )

    if tool_name == "get_portfolio_risk":

        assessment = assess_portfolio_risk(
            arguments["portfolio_id"],
            db_path,
        )

        if assessment is None:

            raise ToolExecutionError(
                "ASSET_NOT_FOUND",
                "The requested asset was not found.",
            )

        return assessment

    if tool_name == "get_property_risk":

        assessment = assess_property_risk(
            arguments["property_id"],
            db_path,
        )

        if assessment is None:

            raise ToolExecutionError(
                "ASSET_NOT_FOUND",
                "The requested asset was not found.",
            )

        return assessment

    raise ToolExecutionError(
        "UNKNOWN_TOOL",
        "The requested tool is not permitted.",
    )


def serialize_financial_response(data):
    """Serialize financial data without losing decimal precision."""

    try:

        body = json.dumps(
            data,
            default=serialize_financial_value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")

    except (
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
    ):

        raise ToolExecutionError(
            "RESPONSE_VALIDATION_FAILED",
            "Financial response serialization failed.",
        ) from None

    if len(body) > MAX_RESPONSE_BYTES:

        raise ToolExecutionError(
            "RESPONSE_TOO_LARGE",
            "The financial response exceeded the permitted size.",
        )

    return body


def build_failure_result(
    tool_name,
    error,
):
    """Return a controlled failure without exposing internal data."""

    return {
        "success": False,
        "tool": (
            tool_name
            if type(tool_name) is str
            and get_tool_definition(tool_name) is not None
            else None
        ),
        "data": None,
        "error": {
            "code": error.code,
            "message": error.message,
            "human_review_required": True,
        },
    }


def execute_local_tool(
    tool_name,
    arguments,
    db_path=DATABASE_PATH,
):
    """Execute an approved financial tool without HTTP requests."""

    try:

        validated_arguments = validate_tool_arguments(
            tool_name,
            arguments,
        )

        database_path = Path(db_path)

        if not database_path.is_file():

            raise ToolExecutionError(
                "FINANCIAL_DATA_UNAVAILABLE",
                "The financial database is unavailable.",
            )

        raw_data = retrieve_local_financial_data(
            tool_name,
            validated_arguments,
            database_path,
        )

        body = serialize_financial_response(
            raw_data
        )

        validated_data = validate_tool_response(
            tool_name,
            validated_arguments,
            body,
        )

        return {
            "success": True,
            "tool": tool_name,
            "data": validated_data,
            "error": None,
        }

    except ToolExecutionError as exc:

        return build_failure_result(
            tool_name,
            exc,
        )

    except Exception:

        logger.error(
            "Local financial tool execution failed."
        )

        return build_failure_result(
            tool_name,
            ToolExecutionError(
                "FINANCIAL_EXECUTION_FAILED",
                "The financial engine could not complete the request.",
            ),
        )


class LocalToolExecutor:
    """Database-bound callable for the financial assistant."""

    def __init__(
        self,
        db_path=DATABASE_PATH,
    ):

        self._db_path = Path(db_path)

    def __call__(
        self,
        tool_name,
        arguments,
    ):

        return execute_local_tool(
            tool_name,
            arguments,
            self._db_path,
        )