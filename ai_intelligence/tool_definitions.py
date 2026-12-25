"""Read-only financial tools available to the AI assistant."""

from copy import deepcopy


_TOOL_DEFINITIONS = (
    {
        "name": "list_portfolios",
        "description": (
            "Retrieve available portfolios and their identifiers. "
            "Use this tool to discover portfolios before requesting "
            "financial assessments. Do not invent portfolio IDs."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "list_properties",
        "description": (
            "Retrieve properties belonging to a specified portfolio. "
            "Use this tool to identify properties by their names, "
            "addresses and identifiers. Do not invent property IDs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "portfolio_id": {
                    "type": "string",
                    "description": (
                        "The portfolio identifier returned by "
                        "list_portfolios."
                    ),
                },
            },
            "required": ["portfolio_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_portfolio_risk",
        "description": (
            "Retrieve the current available validated financial risk "
            "assessment for a portfolio, including valuation, debt, "
            "equity, aggregate loan-to-value ratio, individual property "
            "threshold breaches, completeness, human review requirements "
            "and financial provenance. Preserve assessment limitations "
            "and do not invent missing financial information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "portfolio_id": {
                    "type": "string",
                    "description": (
                        "The identifier of the portfolio to assess."
                    ),
                },
            },
            "required": ["portfolio_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_property_risk",
        "description": (
            "Retrieve the current available validated financial risk "
            "assessment for an individual property, including valuation, "
            "debt, equity, loan-to-value ratio, lending threshold, "
            "threshold deviation, assessment status, human review "
            "requirements and financial provenance. Preserve missing "
            "data and validation warnings."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "property_id": {
                    "type": "string",
                    "description": (
                        "The identifier of the property to assess."
                    ),
                },
            },
            "required": ["property_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
)


def get_tool_definitions():
    """Return independent copies of permitted tool definitions."""
    return deepcopy(list(_TOOL_DEFINITIONS))


def get_tool_names():
    """Return the names of permitted financial tools."""
    return tuple(
        tool["name"] for tool in _TOOL_DEFINITIONS
    )


def get_tool_definition(name):
    """Return a copy of a permitted tool definition, or None."""
    for tool in _TOOL_DEFINITIONS:
        if tool["name"] == name:
            return deepcopy(tool)

    return None
