"""Deterministic portfolio and property identification."""

import re
import unicodedata


RESOLVED = "RESOLVED"
AMBIGUOUS = "AMBIGUOUS"
NOT_FOUND = "NOT_FOUND"
INVALID_QUERY = "INVALID_QUERY"
INVALID_ASSET_DATA = "INVALID_ASSET_DATA"

MAX_QUERY_LENGTH = 256

_IDENTIFIER_PATTERN = re.compile(
    r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}"
)

_ADDRESS_ABBREVIATIONS = {
    "ave": "avenue",
    "st": "street",
    "rd": "road",
    "dr": "drive",
    "ct": "court",
    "cres": "crescent",
    "blvd": "boulevard",
    "ln": "lane",
    "pl": "place",
    "pde": "parade",
    "tce": "terrace",
    "hwy": "highway",
    "cct": "circuit",
}


def normalize_reference(value):
    """Normalize text without inventing asset information."""

    if type(value) is not str:
        return ""

    value = unicodedata.normalize(
        "NFKC",
        value,
    ).casefold()

    value = re.sub(
        r"[^\w]+|_",
        " ",
        value,
    )

    tokens = value.split()

    return " ".join(
        _ADDRESS_ABBREVIATIONS.get(token, token)
        for token in tokens
    )


def valid_identifier(value):
    """Check an identifier against the executor format."""

    return (
        type(value) is str
        and _IDENTIFIER_PATTERN.fullmatch(value)
        is not None
    )


def valid_text(value):
    """Require meaningful catalogue text."""

    return (
        type(value) is str
        and bool(normalize_reference(value))
    )


def build_result(
    status,
    asset_type,
    query,
    candidates=None,
    match_method=None,
):
    """Return a consistent resolution result."""

    candidates = (
        [] if candidates is None else candidates
    )

    resolved = status == RESOLVED

    asset = (
        candidates[0]
        if resolved
        else None
    )

    return {
        "status": status,
        "asset_type": asset_type,
        "query": query,
        "asset_id": (
            asset["id"]
            if asset is not None
            else None
        ),
        "asset": asset,
        "candidates": candidates,
        "match_method": match_method,
        "clarification_required": status in (
            AMBIGUOUS,
            NOT_FOUND,
            INVALID_QUERY,
        ),
        "human_review_required": (
            status == INVALID_ASSET_DATA
        ),
    }


def validate_catalogue(
    assets,
    asset_type,
    portfolio_id=None,
):
    """Reject invalid, duplicate or out-of-scope assets."""

    if type(assets) is not list:
        raise ValueError("Invalid asset catalogue")

    seen_ids = set()
    validated = []

    for asset in assets:

        if type(asset) is not dict:
            raise ValueError("Invalid asset record")

        asset_id = asset.get("id")
        name = asset.get("name")

        if not valid_identifier(asset_id):
            raise ValueError("Invalid asset identifier")

        if not valid_text(name):
            raise ValueError("Invalid asset name")

        if asset_id.casefold() in seen_ids:
            raise ValueError("Duplicate asset identifier")

        seen_ids.add(asset_id.casefold())

        candidate = {
            "id": asset_id,
            "name": name,
        }

        if asset_type == "property":

            owner_id = asset.get("portfolio_id")
            address = asset.get("address")

            if not valid_identifier(owner_id):
                raise ValueError("Invalid portfolio identifier")

            if owner_id != portfolio_id:
                raise ValueError("Portfolio membership mismatch")

            if not valid_text(address):
                raise ValueError("Invalid property address")

            candidate["portfolio_id"] = owner_id
            candidate["address"] = address

        validated.append(candidate)

    return validated


def get_search_fields(asset, asset_type):
    """Return approved fields for name-based matching."""

    fields = [
        normalize_reference(asset["name"]),
    ]

    if asset_type == "property":
        fields.append(
            normalize_reference(asset["address"])
        )

    return fields


def contains_token_sequence(reference, field):
    """Match complete consecutive tokens, not substrings."""

    query_tokens = reference.split()
    field_tokens = field.split()

    size = len(query_tokens)

    if size == 0 or size > len(field_tokens):
        return False

    return any(
        field_tokens[index:index + size]
        == query_tokens
        for index in range(
            len(field_tokens) - size + 1
        )
    )


def resolve_asset(
    query,
    assets,
    asset_type,
    portfolio_id=None,
):
    """Resolve an asset using deterministic matching."""

    if asset_type not in ("portfolio", "property"):
        raise ValueError("Unsupported asset type")

    if (
        type(query) is not str
        or len(query) > MAX_QUERY_LENGTH
        or not normalize_reference(query)
    ):
        return build_result(
            INVALID_QUERY,
            asset_type,
            None,
        )

    if (
        asset_type == "property"
        and not valid_identifier(portfolio_id)
    ):
        return build_result(
            INVALID_ASSET_DATA,
            asset_type,
            query,
        )

    try:
        catalogue = validate_catalogue(
            assets,
            asset_type,
            portfolio_id,
        )
    except ValueError:
        return build_result(
            INVALID_ASSET_DATA,
            asset_type,
            query,
        )

    reference = normalize_reference(query)

    catalogue.sort(
        key=lambda asset: (
            asset["name"].casefold(),
            asset["id"],
        )
    )

    identifier_matches = [
        asset
        for asset in catalogue
        if asset["id"].casefold()
        == query.strip().casefold()
    ]

    exact_matches = [
        asset
        for asset in catalogue
        if reference in get_search_fields(
            asset,
            asset_type,
        )
    ]

    strong_matches = {
        asset["id"]: asset
        for asset in (
            identifier_matches + exact_matches
        )
    }

    if strong_matches:

        candidates = [
            asset
            for asset in catalogue
            if asset["id"] in strong_matches
        ]

        method = (
            "EXACT_IDENTIFIER"
            if identifier_matches
            and len(candidates) == 1
            else "EXACT_REFERENCE"
        )

        return build_result(
            RESOLVED
            if len(candidates) == 1
            else AMBIGUOUS,
            asset_type,
            query,
            candidates,
            method,
        )

    partial_matches = [
        asset
        for asset in catalogue
        if any(
            contains_token_sequence(
                reference,
                field,
            )
            for field in get_search_fields(
                asset,
                asset_type,
            )
        )
    ]

    if partial_matches:
        return build_result(
            RESOLVED
            if len(partial_matches) == 1
            else AMBIGUOUS,
            asset_type,
            query,
            partial_matches,
            "PARTIAL_REFERENCE",
        )

    return build_result(
        NOT_FOUND,
        asset_type,
        query,
    )


def resolve_portfolio(query, portfolios):
    """Resolve a portfolio from an approved catalogue."""

    return resolve_asset(
        query,
        portfolios,
        "portfolio",
    )


def resolve_property(
    query,
    properties,
    portfolio_id,
):
    """Resolve a property within a specified portfolio."""

    return resolve_asset(
        query,
        properties,
        "property",
        portfolio_id,
    )
