from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)
from financial_provenance import (
    validate_property_provenance,
    validate_property_assessment_issues,
    validate_portfolio_assessment_issues,
)
from financial_calculations import (
    validate_currency,
    calculate_equity_cents,
    calculate_ltv_percentage,
    calculate_threshold_percentage,
    is_ltv_threshold_breached,
    calculate_threshold_deviation,
)


PropertyAssessmentStatus = Literal[
    "THRESHOLD_BREACHED",
    "THRESHOLD_NOT_BREACHED",
    "INSUFFICIENT_DATA",
    "INVALID_DATA",
]


PortfolioAssessmentStatus = Literal[
    "PROPERTY_THRESHOLD_BREACHES",
    "NO_PROPERTY_THRESHOLD_BREACHES",
    "INSUFFICIENT_DATA",
    "INVALID_DATA",
]


class FinancialResponseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class ValuationProvenanceResponse(FinancialResponseModel):

    id: int
    property_id: str
    valuation_cents: int
    currency: str
    source: str
    valuation_date: str
    confidence: float | None
    created_at: str


class DebtProvenanceResponse(FinancialResponseModel):

    id: int
    property_id: str
    debt_cents: int
    currency: str
    source: str
    balance_date: str
    created_at: str


class ThresholdProvenanceResponse(FinancialResponseModel):

    id: int
    property_id: str
    ltv_threshold_bps: int
    source: str
    effective_date: str
    created_at: str


class FinancialProvenanceResponse(FinancialResponseModel):

    valuation: ValuationProvenanceResponse | None
    debt: DebtProvenanceResponse | None
    risk_threshold: ThresholdProvenanceResponse | None


class PropertyRiskResponse(FinancialResponseModel):

    assessment_date: str

    property_id: str
    property_name: str

    portfolio_id: str
    portfolio_name: str

    currency: str

    valuation_cents: int | None = Field(ge=0)
    debt_cents: int | None = Field(ge=0)

    equity_cents: int | None

    ltv_percentage: Decimal | None = Field(ge=0)

    ltv_threshold_bps: int | None = Field(
        ge=1,
        le=10000,
    )

    ltv_threshold_percentage: Decimal | None = Field(
        gt=0,
        le=100,
    )

    threshold_deviation_percentage_points: Decimal | None

    threshold_breached: bool | None

    assessment_status: PropertyAssessmentStatus

    financial_data_complete: bool
    human_review_required: bool

    missing_data: list[str]
    validation_errors: list[str]
    assessment_issues: list[str]

    provenance: FinancialProvenanceResponse

    @model_validator(mode="after")
    def validate_financial_consistency(self):

        date.fromisoformat(self.assessment_date)

        validate_currency(self.currency)

        monetary_complete = (
            self.valuation_cents is not None
            and self.debt_cents is not None
        )

        expected_equity = None
        expected_ltv = None
        expected_threshold = None
        expected_breach = None
        expected_deviation = None

        if monetary_complete:

            expected_equity = calculate_equity_cents(
                self.valuation_cents,
                self.debt_cents,
                self.currency,
                self.currency,
            )

            expected_ltv = calculate_ltv_percentage(
                self.valuation_cents,
                self.debt_cents,
                self.currency,
                self.currency,
            )

        if self.ltv_threshold_bps is not None:

            expected_threshold = (
                calculate_threshold_percentage(
                    self.ltv_threshold_bps
                )
            )

            if monetary_complete:

                expected_breach = (
                    is_ltv_threshold_breached(
                        self.valuation_cents,
                        self.debt_cents,
                        self.ltv_threshold_bps,
                        self.currency,
                        self.currency,
                    )
                )

                expected_deviation = (
                    calculate_threshold_deviation(
                        self.valuation_cents,
                        self.debt_cents,
                        self.ltv_threshold_bps,
                        self.currency,
                        self.currency,
                    )
                )

        if self.equity_cents != expected_equity:

            raise ValueError(
                "Property equity is inconsistent"
            )

        if self.ltv_percentage != expected_ltv:

            raise ValueError(
                "Property LTV is inconsistent"
            )

        if (
            self.ltv_threshold_percentage
            != expected_threshold
        ):

            raise ValueError(
                "LTV threshold percentage is inconsistent"
            )

        if self.threshold_breached != expected_breach:

            raise ValueError(
                "Threshold breach flag is inconsistent"
            )

        if (
            self.threshold_deviation_percentage_points
            != expected_deviation
        ):

            raise ValueError(
                "Threshold deviation is inconsistent"
            )

        expected_complete = (
            monetary_complete
            and self.ltv_threshold_bps is not None
            and not self.missing_data
            and not self.validation_errors
        )

        if self.financial_data_complete != expected_complete:

            raise ValueError(
                "Property financial completeness is inconsistent"
            )

        if self.validation_errors:

            expected_status = "INVALID_DATA"

        elif self.missing_data or expected_breach is None:

            expected_status = "INSUFFICIENT_DATA"

        elif expected_breach:

            expected_status = "THRESHOLD_BREACHED"

        else:

            expected_status = "THRESHOLD_NOT_BREACHED"

        if self.assessment_status != expected_status:

            raise ValueError(
                "Property assessment status is inconsistent"
            )

        expected_review = (
            expected_status != "THRESHOLD_NOT_BREACHED"
            or bool(self.assessment_issues)
        )

        if self.human_review_required != expected_review:

            raise ValueError(
                "Property human review flag is inconsistent"
            )

        validate_property_provenance(self)

        validate_property_assessment_issues(self)

        return self


class PortfolioRiskResponse(FinancialResponseModel):

    assessment_date: str

    portfolio_id: str
    portfolio_name: str
    currency: str

    property_count: int = Field(ge=0)

    valued_property_count: int = Field(ge=0)
    debt_recorded_property_count: int = Field(ge=0)
    assessed_property_count: int = Field(ge=0)

    total_valuation_cents: int | None = Field(ge=0)
    total_debt_cents: int | None = Field(ge=0)

    total_equity_cents: int | None

    subtotal_valuation_cents: int | None = Field(ge=0)
    subtotal_debt_cents: int | None = Field(ge=0)

    aggregate_ltv_percentage: Decimal | None = Field(ge=0)

    valuation_complete: bool
    debt_complete: bool

    financial_data_complete: bool
    risk_assessment_complete: bool

    threshold_breach_count: int = Field(ge=0)

    properties_with_threshold_breaches: list[str]

    human_review_required: bool

    human_review_property_count: int = Field(ge=0)

    properties_requiring_human_review: list[str]

    properties_missing_valuations: list[str]
    properties_missing_debt: list[str]
    properties_missing_thresholds: list[str]

    properties_with_invalid_data: list[str]

    assessment_status: PortfolioAssessmentStatus

    validation_errors: list[str]
    assessment_issues: list[str]

    property_assessments: list[PropertyRiskResponse]

    @model_validator(mode="after")
    def validate_financial_consistency(self):

        date.fromisoformat(self.assessment_date)

        validate_currency(self.currency)

        properties = self.property_assessments

        # Structurally rejected snapshots must not expose totals.

        if self.validation_errors:

            if (
                self.assessment_status != "INVALID_DATA"
                or not self.human_review_required
                or properties
                or self.valuation_complete
                or self.debt_complete
                or self.financial_data_complete
                or self.risk_assessment_complete
                or self.total_valuation_cents is not None
                or self.total_debt_cents is not None
                or self.total_equity_cents is not None
                or self.subtotal_valuation_cents is not None
                or self.subtotal_debt_cents is not None
                or self.aggregate_ltv_percentage is not None
                or self.valued_property_count != 0
                or self.debt_recorded_property_count != 0
                or self.assessed_property_count != 0
                or self.threshold_breach_count != 0
                or self.human_review_property_count != 0
                or self.properties_with_threshold_breaches
                or self.properties_requiring_human_review
                or self.properties_missing_valuations
                or self.properties_missing_debt
                or self.properties_missing_thresholds
                or self.properties_with_invalid_data
            ):

                raise ValueError(
                    "Rejected portfolio exposes inconsistent data"
                )

            validate_portfolio_assessment_issues(self)

            return self

        # Verify property identity and portfolio membership.

        property_ids = [
            item.property_id
            for item in properties
        ]

        if len(property_ids) != len(set(property_ids)):

            raise ValueError(
                "Duplicate property assessments"
            )

        if self.property_count != len(properties):

            raise ValueError(
                "Portfolio property count is inconsistent"
            )

        for item in properties:

            if item.portfolio_id != self.portfolio_id:

                raise ValueError(
                    "Property portfolio identity mismatch"
                )

            if item.currency != self.currency:

                raise ValueError(
                    "Property portfolio currency mismatch"
                )

            if item.assessment_date != self.assessment_date:

                raise ValueError(
                    "Property assessment date mismatch"
                )

        # Independently reconstruct monetary coverage.

        valuations = [
            item.valuation_cents
            for item in properties
            if item.valuation_cents is not None
        ]

        debts = [
            item.debt_cents
            for item in properties
            if item.debt_cents is not None
        ]

        assessed = [
            item
            for item in properties
            if item.assessment_status in (
                "THRESHOLD_BREACHED",
                "THRESHOLD_NOT_BREACHED",
            )
        ]

        expected_valuation_complete = (
            bool(properties)
            and len(valuations) == len(properties)
        )

        expected_debt_complete = (
            bool(properties)
            and len(debts) == len(properties)
        )

        expected_financial_complete = (
            expected_valuation_complete
            and expected_debt_complete
        )

        expected_risk_complete = (
            bool(properties)
            and len(assessed) == len(properties)
        )

        expected_subtotal_valuation = (
            sum(valuations) if properties else None
        )

        expected_subtotal_debt = (
            sum(debts) if properties else None
        )

        expected_total_valuation = (
            sum(valuations)
            if expected_valuation_complete
            else None
        )

        expected_total_debt = (
            sum(debts)
            if expected_debt_complete
            else None
        )

        expected_equity = None
        expected_ltv = None

        if expected_financial_complete:

            expected_equity = calculate_equity_cents(
                expected_total_valuation,
                expected_total_debt,
                self.currency,
                self.currency,
            )

            expected_ltv = calculate_ltv_percentage(
                expected_total_valuation,
                expected_total_debt,
                self.currency,
                self.currency,
            )

        # Verify all consolidated financial fields.

        expected_fields = {

            "valued_property_count": len(valuations),

            "debt_recorded_property_count": len(debts),

            "assessed_property_count": len(assessed),

            "valuation_complete":
                expected_valuation_complete,

            "debt_complete":
                expected_debt_complete,

            "financial_data_complete":
                expected_financial_complete,

            "risk_assessment_complete":
                expected_risk_complete,

            "subtotal_valuation_cents":
                expected_subtotal_valuation,

            "subtotal_debt_cents":
                expected_subtotal_debt,

            "total_valuation_cents":
                expected_total_valuation,

            "total_debt_cents":
                expected_total_debt,

            "total_equity_cents":
                expected_equity,

            "aggregate_ltv_percentage":
                expected_ltv,
        }

        for field_name, expected in expected_fields.items():

            if getattr(self, field_name) != expected:

                raise ValueError(
                    f"Inconsistent portfolio field: {field_name}"
                )

        # Independently reconstruct property risk alerts.

        expected_breaches = [
            item.property_id
            for item in properties
            if item.threshold_breached is True
        ]

        expected_review_properties = [
            item.property_id
            for item in properties
            if item.human_review_required
        ]

        expected_missing_valuations = [
            item.property_id
            for item in properties
            if "VALUATION" in item.missing_data
        ]

        expected_missing_debt = [
            item.property_id
            for item in properties
            if "DEBT_BALANCE" in item.missing_data
        ]

        expected_missing_thresholds = [
            item.property_id
            for item in properties
            if "RISK_THRESHOLD" in item.missing_data
        ]

        expected_invalid_properties = [
            item.property_id
            for item in properties
            if item.assessment_status == "INVALID_DATA"
        ]

        expected_lists = {

            "properties_with_threshold_breaches":
                expected_breaches,

            "properties_requiring_human_review":
                expected_review_properties,

            "properties_missing_valuations":
                expected_missing_valuations,

            "properties_missing_debt":
                expected_missing_debt,

            "properties_missing_thresholds":
                expected_missing_thresholds,

            "properties_with_invalid_data":
                expected_invalid_properties,
        }

        for field_name, expected in expected_lists.items():

            if sorted(getattr(self, field_name)) != sorted(expected):

                raise ValueError(
                    f"Inconsistent portfolio list: {field_name}"
                )

        if self.threshold_breach_count != len(expected_breaches):

            raise ValueError(
                "Portfolio breach count is inconsistent"
            )

        if (
            self.human_review_property_count
            != len(expected_review_properties)
        ):

            raise ValueError(
                "Portfolio review count is inconsistent"
            )

        # Verify consolidated assessment status.

        if expected_invalid_properties:

            expected_status = "INVALID_DATA"

        elif (
            not expected_financial_complete
            or not expected_risk_complete
            or expected_ltv is None
        ):

            expected_status = "INSUFFICIENT_DATA"

        elif expected_breaches:

            expected_status = "PROPERTY_THRESHOLD_BREACHES"

        else:

            expected_status = "NO_PROPERTY_THRESHOLD_BREACHES"

        if self.assessment_status != expected_status:

            raise ValueError(
                "Portfolio assessment status is inconsistent"
            )

        expected_review = (
            expected_status != "NO_PROPERTY_THRESHOLD_BREACHES"
            or bool(expected_review_properties)
            or bool(self.assessment_issues)
        )

        if self.human_review_required != expected_review:

            raise ValueError(
                "Portfolio human review flag is inconsistent"
            )

        validate_portfolio_assessment_issues(self)

        return self