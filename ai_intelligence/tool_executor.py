"""Controlled read-only execution of AI financial tools."""

import json
import re

from urllib.request import (
    Request,
    build_opener,
    HTTPRedirectHandler,
    ProxyHandler,
)
from urllib.error import HTTPError, URLError

from pydantic import TypeAdapter, ValidationError

from ai_intelligence.tool_definitions import (
    get_tool_definition,
)

from asset_models import (
    PortfolioResponse,
    PropertyResponse,
)

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)


API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 10
MAX_RESPONSE_BYTES = 5 * 1024 * 1024

_IDENTIFIER_PATTERN = re.compile(
    r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}"
)


_RESPONSE_ADAPTERS = {
    "list_portfolios": TypeAdapter(
        list[PortfolioResponse]
    ),
    "list_properties": TypeAdapter(
        list[PropertyResponse]
    ),
    "get_portfolio_risk": TypeAdapter(
        PortfolioRiskResponse
    ),
    "get_property_risk": TypeAdapter(
        PropertyRiskResponse
    ),
}


class ToolExecutionError(Exception):
    """Controlled tool execution failure."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class NoRedirectHandler(HTTPRedirectHandler):
    """Prevent requests from following HTTP redirects."""

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):
        return None


def validate_tool_arguments(tool_name, arguments):
    """Validate the tool name and its exact arguments."""

    if type(tool_name) is not str:
        raise ToolExecutionError(
            "UNKNOWN_TOOL",
            "The requested tool is not permitted.",
        )

    definition = get_tool_definition(tool_name)

    if definition is None:
        raise ToolExecutionError(
            "UNKNOWN_TOOL",
            "The requested tool is not permitted.",
        )

    if type(arguments) is not dict:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            "Tool arguments must be an object.",
        )

    required = set(
        definition["parameters"]["required"]
    )

    if set(arguments) != required:
        raise ToolExecutionError(
            "INVALID_ARGUMENTS",
            "Tool arguments do not match the required schema.",
        )

    validated = {}

    for name in required:
        value = arguments[name]

        if (
            type(value) is not str
            or _IDENTIFIER_PATTERN.fullmatch(value) is None
        ):
            raise ToolExecutionError(
                "INVALID_IDENTIFIER",
                "The supplied asset identifier is invalid.",
            )

        validated[name] = value

    return validated


def build_tool_path(tool_name, arguments):
    """Construct only approved financial API paths."""

    arguments = validate_tool_arguments(
        tool_name,
        arguments,
    )

    if tool_name == "list_portfolios":
        return "/portfolios"

    if tool_name == "list_properties":
        portfolio_id = arguments["portfolio_id"]
        return f"/portfolios/{portfolio_id}/properties"

    if tool_name == "get_portfolio_risk":
        portfolio_id = arguments["portfolio_id"]
        return f"/portfolios/{portfolio_id}/risk"

    if tool_name == "get_property_risk":
        property_id = arguments["property_id"]
        return f"/properties/{property_id}/risk"

    raise ToolExecutionError(
        "UNKNOWN_TOOL",
        "The requested tool is not permitted.",
    )


def reject_duplicate_json_keys(pairs):
    """Reject ambiguous JSON objects."""

    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")

        result[key] = value

    return result


def reject_nonfinite_json(value):
    """Reject non-standard numeric constants."""

    raise ValueError("Non-finite JSON value.")


def request_financial_data(path):
    """Retrieve a bounded JSON response from the local API."""

    request = Request(
        API_BASE_URL + path,
        headers={
            "Accept": "application/json",
        },
        method="GET",
    )

    opener = build_opener(
        ProxyHandler({}),
        NoRedirectHandler(),
    )

    try:
        with opener.open(
            request,
            timeout=REQUEST_TIMEOUT,
        ) as response:

            if response.status != 200:
                raise ToolExecutionError(
                    "UNEXPECTED_API_RESPONSE",
                    "The financial API returned an unexpected status.",
                )

            if (
                response.headers.get_content_type()
                != "application/json"
            ):
                raise ToolExecutionError(
                    "INVALID_API_RESPONSE",
                    "The financial API did not return JSON.",
                )

            body = response.read(
                MAX_RESPONSE_BYTES + 1
            )

            if len(body) > MAX_RESPONSE_BYTES:
                raise ToolExecutionError(
                    "RESPONSE_TOO_LARGE",
                    "The financial response exceeded the permitted size.",
                )

            return body

    except HTTPError as exc:
        status = exc.code
        exc.close()

        if status == 404:
            raise ToolExecutionError(
                "ASSET_NOT_FOUND",
                "The requested asset was not found.",
            ) from None

        if status == 500:
            raise ToolExecutionError(
                "FINANCIAL_API_ERROR",
                "The financial API could not complete the request.",
            ) from None

        raise ToolExecutionError(
            "API_REQUEST_FAILED",
            "The financial API rejected the request.",
        ) from None

    except (URLError, OSError):
        raise ToolExecutionError(
            "API_UNAVAILABLE",
            "The financial API is currently unavailable.",
        ) from None


def validate_tool_response(
    tool_name,
    arguments,
    body,
):
    """Validate financial data before returning it to the AI."""

    try:
        json.loads(
            body,
            object_pairs_hook=reject_duplicate_json_keys,
            parse_constant=reject_nonfinite_json,
        )

        adapter = _RESPONSE_ADAPTERS[tool_name]

        validated = adapter.validate_json(
            body,
            strict=True,
        )

        data = adapter.dump_python(
            validated,
            mode="json",
        )

    except (
        ValidationError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
    ):
        raise ToolExecutionError(
            "RESPONSE_VALIDATION_FAILED",
            "Financial response validation failed.",
        ) from None

    if tool_name == "get_portfolio_risk":
        if data["portfolio_id"] != arguments["portfolio_id"]:
            raise ToolExecutionError(
                "RESPONSE_IDENTITY_MISMATCH",
                "The returned portfolio does not match the request.",
            )

    elif tool_name == "get_property_risk":
        if data["property_id"] != arguments["property_id"]:
            raise ToolExecutionError(
                "RESPONSE_IDENTITY_MISMATCH",
                "The returned property does not match the request.",
            )

    elif tool_name == "list_properties":
        if any(
            item["portfolio_id"] != arguments["portfolio_id"]
            for item in data
        ):
            raise ToolExecutionError(
                "RESPONSE_IDENTITY_MISMATCH",
                "The returned properties do not match the portfolio.",
            )

    return data


def execute_tool(tool_name, arguments):
    """Execute an approved financial tool and return a safe result."""

    try:
        validated_arguments = validate_tool_arguments(
            tool_name,
            arguments,
        )

        path = build_tool_path(
            tool_name,
            validated_arguments,
        )

        body = request_financial_data(path)

        data = validate_tool_response(
            tool_name,
            validated_arguments,
            body,
        )

        return {
            "success": True,
            "tool": tool_name,
            "data": data,
            "error": None,
        }

    except ToolExecutionError as exc:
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
                "code": exc.code,
                "message": exc.message,
                "human_review_required": True,
            },
        }
