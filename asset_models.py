from datetime import date

from pydantic import BaseModel, Field


class PortfolioResponse(BaseModel):
    """Basic portfolio information."""

    id: str
    name: str
    currency: str = Field(min_length=3, max_length=3)
    created_at: str


class PropertyResponse(BaseModel):
    """Individual property information."""

    id: str
    portfolio_id: str
    name: str
    address: str
    property_type: str
    created_at: str


class ValuationResponse(BaseModel):
    """Individual property valuation and provenance."""

    id: int
    property_id: str

    valuation_cents: int = Field(
        ge=0,
        description="Valuation in integer cents"
    )

    currency: str = Field(min_length=3, max_length=3)
    source: str
    valuation_date: date

    confidence: float | None = Field(
        ge=0,
        le=1,
        description="Source-provided confidence, if available"
    )

    created_at: str


class PortfolioPropertyResponse(BaseModel):
    """Property and its latest applicable valuation."""

    id: str
    name: str
    address: str
    property_type: str

    valuation_cents: int | None = Field(
        ge=0,
        description="Latest valuation in cents, if available"
    )

    valuation_currency: str | None = Field(
        min_length=3,
        max_length=3
    )

    valuation_date: date | None
    source: str | None

    confidence: float | None = Field(
        ge=0,
        le=1
    )


class PortfolioSummaryResponse(BaseModel):
    """Portfolio valuation summary with financial safeguards."""

    portfolio_id: str
    portfolio_name: str
    currency: str = Field(min_length=3, max_length=3)
    as_of_date: date

    property_count: int = Field(ge=0)
    valued_property_count: int = Field(ge=0)

    total_valuation_cents: int | None = Field(
        ge=0,
        description=(
            "Complete portfolio valuation in cents. "
            "Null when valuation coverage is incomplete "
            "or currency mismatches exist."
        )
    )

    subtotal_valuation_cents: int = Field(
        ge=0,
        description=(
            "Subtotal of available valuations matching "
            "the portfolio currency."
        )
    )

    valuation_complete: bool
    missing_valuations: list[str]
    currency_mismatches: list[str]
    properties: list[PortfolioPropertyResponse]


class ErrorResponse(BaseModel):
    """Standard API error response."""

    detail: str