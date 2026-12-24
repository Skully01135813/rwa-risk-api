from datetime import date

from pydantic import BaseModel, Field, model_validator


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

    @model_validator(mode="after")
    def validate_financial_consistency(self):
        """Reject internally inconsistent portfolio summaries."""

        property_ids = [
            property_data.id
            for property_data in self.properties
        ]

        # Reject duplicate properties.
        if len(property_ids) != len(set(property_ids)):
            raise ValueError(
                "Duplicate property IDs are not permitted"
            )

        # Verify the reported property count.
        if self.property_count != len(self.properties):
            raise ValueError(
                "Property count does not match property records"
            )

        expected_missing = []
        expected_mismatches = []
        expected_subtotal = 0
        expected_valued_count = 0

        # Independently calculate expected financial values.
        for property_data in self.properties:

            if property_data.valuation_cents is None:
                expected_missing.append(property_data.id)
                continue

            if property_data.valuation_currency != self.currency:
                expected_mismatches.append(property_data.id)
                continue

            expected_subtotal += property_data.valuation_cents
            expected_valued_count += 1

        # Verify missing valuation records.
        if sorted(self.missing_valuations) != sorted(expected_missing):
            raise ValueError(
                "Missing valuations do not match property records"
            )

        # Verify currency mismatch records.
        if sorted(self.currency_mismatches) != sorted(expected_mismatches):
            raise ValueError(
                "Currency mismatches do not match property records"
            )

        # Verify the number of valued properties.
        if self.valued_property_count != expected_valued_count:
            raise ValueError(
                "Valued property count is inconsistent"
            )

        # Verify the financial subtotal.
        if self.subtotal_valuation_cents != expected_subtotal:
            raise ValueError(
                "Portfolio subtotal does not match applicable valuations"
            )

        # Independently determine valuation completeness.
        expected_complete = (
            len(self.properties) > 0
            and not expected_missing
            and not expected_mismatches
        )

        if self.valuation_complete != expected_complete:
            raise ValueError(
                "Portfolio valuation completeness is inconsistent"
            )

        # A complete valuation must equal the calculated subtotal.
        if expected_complete:
            if self.total_valuation_cents != expected_subtotal:
                raise ValueError(
                    "Complete portfolio total must equal the subtotal"
                )

        # An incomplete valuation must never report a complete total.
        else:
            if self.total_valuation_cents is not None:
                raise ValueError(
                    "Incomplete portfolio must not report a complete total"
                )

        return self


class ErrorResponse(BaseModel):
    """Standard API error response."""

    detail: str