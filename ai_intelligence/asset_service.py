"""Read-only asset discovery and financial intelligence service."""

from ai_intelligence.asset_resolver import (
    RESOLVED,
    INVALID_QUERY,
    MAX_QUERY_LENGTH,
    normalize_reference,
    resolve_portfolio,
    resolve_property,
)

from ai_intelligence.tool_executor import execute_tool


SUCCESS = "SUCCESS"
RESOLUTION_FAILED = "RESOLUTION_FAILED"
TOOL_EXECUTION_FAILED = "TOOL_EXECUTION_FAILED"
ASSET_IDENTITY_MISMATCH = "ASSET_IDENTITY_MISMATCH"


def valid_reference(reference):
    """Validate references before requesting financial data."""

    return (
        type(reference) is str
        and len(reference) <= MAX_QUERY_LENGTH
        and bool(normalize_reference(reference))
    )


def build_service_result(
    status,
    portfolio_resolution=None,
    property_resolution=None,
    assessment=None,
    error=None,
):
    """Return a consistent service response."""

    resolutions = [
        resolution
        for resolution in (
            portfolio_resolution,
            property_resolution,
        )
        if resolution is not None
    ]

    clarification_required = any(
        resolution["clarification_required"]
        for resolution in resolutions
    )

    human_review_required = (
        any(
            resolution["human_review_required"]
            for resolution in resolutions
        )
        or error is not None
        or (
            assessment is not None
            and assessment["human_review_required"]
        )
    )

    return {
        "success": status == SUCCESS,
        "status": status,
        "portfolio_resolution": portfolio_resolution,
        "property_resolution": property_resolution,
        "assessment": assessment,
        "error": error,
        "clarification_required": clarification_required,
        "human_review_required": human_review_required,
    }


def build_tool_failure(
    tool_result,
    portfolio_resolution=None,
    property_resolution=None,
):
    """Preserve controlled executor failures."""

    return build_service_result(
        TOOL_EXECUTION_FAILED,
        portfolio_resolution=portfolio_resolution,
        property_resolution=property_resolution,
        error={
            "tool": tool_result["tool"],
            "code": tool_result["error"]["code"],
            "message": tool_result["error"]["message"],
            "human_review_required": True,
        },
    )


def build_identity_failure(
    portfolio_resolution,
    property_resolution=None,
):
    """Reject assessments inconsistent with resolved assets."""

    return build_service_result(
        ASSET_IDENTITY_MISMATCH,
        portfolio_resolution=portfolio_resolution,
        property_resolution=property_resolution,
        error={
            "code": ASSET_IDENTITY_MISMATCH,
            "message": (
                "The financial assessment does not match "
                "the resolved asset identity."
            ),
            "human_review_required": True,
        },
    )


def require_exact_resolution(resolution):
    """Require an exact asset match before financial retrieval."""

    if resolution["status"] != RESOLVED:
        return resolution

    if resolution.get("match_method") in (
        "EXACT_IDENTIFIER",
        "EXACT_REFERENCE",
    ):
        return resolution

    return {
        **resolution,
        "status": "CONFIRMATION_REQUIRED",
        "asset_id": None,
        "asset": None,
        "clarification_required": True,
    }


def discover_portfolio(portfolio_reference, *, executor=None):
    """Retrieve and resolve an approved portfolio catalogue."""

    if executor is None:
        executor = execute_tool

    if not valid_reference(portfolio_reference):

        resolution = resolve_portfolio(
            portfolio_reference,
            [],
        )

        return resolution, None

    result = executor(
        "list_portfolios",
        {},
    )

    if not result["success"]:
        return None, result

    resolution = resolve_portfolio(
        portfolio_reference,
        result["data"],
    )

    return resolution, None


def get_portfolio_assessment(
    portfolio_reference,
    *,
    executor=None,
    require_exact=False,
):
    """Resolve a portfolio and retrieve its risk assessment."""

    if executor is None:
        executor = execute_tool

    portfolio_resolution, failure = discover_portfolio(
        portfolio_reference,
        executor=executor,
    )

    if failure is not None:
        return build_tool_failure(failure)

    if require_exact:
        portfolio_resolution = require_exact_resolution(
            portfolio_resolution
        )

    if portfolio_resolution["status"] != RESOLVED:
        return build_service_result(
            RESOLUTION_FAILED,
            portfolio_resolution=portfolio_resolution,
        )

    portfolio_id = portfolio_resolution["asset_id"]

    result = executor(
        "get_portfolio_risk",
        {"portfolio_id": portfolio_id},
    )

    if not result["success"]:
        return build_tool_failure(
            result,
            portfolio_resolution=portfolio_resolution,
        )

    assessment = result["data"]

    if (
        assessment["portfolio_id"] != portfolio_id
        or assessment["portfolio_name"]
        != portfolio_resolution["asset"]["name"]
    ):
        return build_identity_failure(
            portfolio_resolution
        )

    return build_service_result(
        SUCCESS,
        portfolio_resolution=portfolio_resolution,
        assessment=assessment,
    )


def get_property_assessment(
    portfolio_reference,
    property_reference,
    *,
    executor=None,
    require_exact=False,
):
    """Resolve a scoped property and retrieve its assessment."""

    if executor is None:
        executor = execute_tool

    if not valid_reference(property_reference):

        property_resolution = {
            "status": INVALID_QUERY,
            "asset_type": "property",
            "query": None,
            "asset_id": None,
            "asset": None,
            "candidates": [],
            "match_method": None,
            "clarification_required": True,
            "human_review_required": False,
        }

        return build_service_result(
            RESOLUTION_FAILED,
            property_resolution=property_resolution,
        )

    portfolio_resolution, failure = discover_portfolio(
        portfolio_reference,
        executor=executor,
    )

    if failure is not None:
        return build_tool_failure(failure)

    if require_exact:
        portfolio_resolution = require_exact_resolution(
            portfolio_resolution
        )

    if portfolio_resolution["status"] != RESOLVED:
        return build_service_result(
            RESOLUTION_FAILED,
            portfolio_resolution=portfolio_resolution,
        )

    portfolio_id = portfolio_resolution["asset_id"]

    catalogue = executor(
        "list_properties",
        {"portfolio_id": portfolio_id},
    )

    if not catalogue["success"]:
        return build_tool_failure(
            catalogue,
            portfolio_resolution=portfolio_resolution,
        )

    property_resolution = resolve_property(
        property_reference,
        catalogue["data"],
        portfolio_id,
    )

    if require_exact:
        property_resolution = require_exact_resolution(
            property_resolution
        )

    if property_resolution["status"] != RESOLVED:
        return build_service_result(
            RESOLUTION_FAILED,
            portfolio_resolution=portfolio_resolution,
            property_resolution=property_resolution,
        )

    property_id = property_resolution["asset_id"]

    result = executor(
        "get_property_risk",
        {"property_id": property_id},
    )

    if not result["success"]:
        return build_tool_failure(
            result,
            portfolio_resolution=portfolio_resolution,
            property_resolution=property_resolution,
        )

    assessment = result["data"]

    if (
        assessment["property_id"] != property_id
        or assessment["portfolio_id"] != portfolio_id
        or assessment["property_name"]
        != property_resolution["asset"]["name"]
        or assessment["portfolio_name"]
        != portfolio_resolution["asset"]["name"]
    ):
        return build_identity_failure(
            portfolio_resolution,
            property_resolution,
        )

    return build_service_result(
        SUCCESS,
        portfolio_resolution=portfolio_resolution,
        property_resolution=property_resolution,
        assessment=assessment,
    )
