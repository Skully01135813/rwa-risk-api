"""Deterministic financial answers derived from validated assessments."""

from decimal import Decimal

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)


def format_money(
    amount_cents: int | None,
    currency: str,
) -> str:
    """Format recorded monetary amounts without floating-point arithmetic."""

    if amount_cents is None:
        return "unavailable"

    sign = "-" if amount_cents < 0 else ""

    whole, cents = divmod(abs(amount_cents), 100)

    return f"{sign}{currency} {whole:,}.{cents:02d}"


def format_percentage(
    value: Decimal | None,
) -> str:
    """Format a validated financial percentage."""

    if value is None:
        return "unavailable"

    return f"{value:.2f}%"


def validate_property_assessment(
    assessment: PropertyRiskResponse,
) -> PropertyRiskResponse:

    if not isinstance(assessment, PropertyRiskResponse):

        raise TypeError(
            "A property risk assessment is required."
        )

    return PropertyRiskResponse.model_validate(
        assessment.model_dump()
    )


def validate_portfolio_assessment(
    assessment: PortfolioRiskResponse,
) -> PortfolioRiskResponse:

    if not isinstance(assessment, PortfolioRiskResponse):

        raise TypeError(
            "A portfolio risk assessment is required."
        )

    return PortfolioRiskResponse.model_validate(
        assessment.model_dump()
    )



def build_source_disclosure(assessments) -> str:
    """Identify simulated sources and underlying record dates."""

    sources = []
    record_dates = []

    for assessment in assessments:

        provenance = assessment.provenance

        records = (
            (provenance.valuation, "valuation_date"),
            (provenance.debt, "balance_date"),
            (provenance.risk_threshold, "effective_date"),
        )

        for record, date_field in records:

            if record is not None:

                sources.append(record.source)

                record_dates.append(
                    getattr(record, date_field)
                )

    lines = []

    if any(
        "simulated" in item.casefold()
        for item in sources
    ):

        lines.append(
            "Data notice: This assessment includes "
            "simulated financial records."
        )

    if record_dates:

        lines.append(
            "Underlying financial record dates: "
            + ", ".join(sorted(set(record_dates)))
            + "."
        )

    else:

        lines.append(
            "Underlying financial record dates are unavailable."
        )

    lines.append(
        "The assessment date does not establish "
        "the freshness or authenticity of financial records."
    )

    return chr(10).join(lines)


def build_property_warning(
    assessment: PropertyRiskResponse,
) -> str:
    """Describe recorded property risk without inventing conclusions."""

    if assessment.assessment_status == "INVALID_DATA":

        return (
            f"{assessment.property_name} contains invalid "
            "financial information. Human review is required."
        )

    if assessment.threshold_breached is True:

        deviation = (
            assessment.threshold_deviation_percentage_points
        )

        if deviation == Decimal("0.00"):

            return (
                f"{assessment.property_name} has exceeded "
                "its recorded LTV threshold by an amount "
                "that rounds to 0.00 percentage points."
            )

        return (
            f"{assessment.property_name} has a recorded LTV of "
            f"{format_percentage(assessment.ltv_percentage)}, "
            f"exceeding its threshold of "
            f"{format_percentage(assessment.ltv_threshold_percentage)} "
            f"by {deviation:.2f} percentage points."
        )

    if assessment.assessment_status == "INSUFFICIENT_DATA":

        return (
            f"{assessment.property_name} has insufficient "
            "information for a complete risk assessment."
        )

    if assessment.threshold_breached is False:

        return (
            f"{assessment.property_name} has not exceeded "
            "its recorded LTV threshold."
        )

    return (
        f"The threshold status for "
        f"{assessment.property_name} is unavailable."
    )


def build_property_answer(
    assessment: PropertyRiskResponse,
) -> str:
    """Construct a grounded individual property briefing."""

    assessment = validate_property_assessment(assessment)

    currency = assessment.currency

    lines = [
        f"Property assessment: {assessment.property_name}.",
        f"Portfolio: {assessment.portfolio_name}.",
        f"Assessment date: {assessment.assessment_date}.",
        (
            "Recorded valuation: "
            f"{format_money(assessment.valuation_cents, currency)}."
        ),
        (
            "Recorded debt: "
            f"{format_money(assessment.debt_cents, currency)}."
        ),
        (
            "Recorded equity: "
            f"{format_money(assessment.equity_cents, currency)}."
        ),
        (
            "Loan-to-value ratio: "
            f"{format_percentage(assessment.ltv_percentage)}."
        ),
        (
            "Recorded LTV threshold: "
            f"{format_percentage(assessment.ltv_threshold_percentage)}."
        ),
        build_property_warning(assessment),
    ]

    lines.insert(
        0,
        build_source_disclosure([assessment]),
    )

    if assessment.missing_data:

        lines.append(
            "Missing financial information: "
            + ", ".join(assessment.missing_data)
            + "."
        )

    if assessment.validation_errors:

        lines.append(
            "Financial validation issues: "
            + ", ".join(assessment.validation_errors)
            + "."
        )

    if assessment.assessment_issues:

        lines.append(
            "Assessment issues: "
            + ", ".join(assessment.assessment_issues)
            + "."
        )

    provenance = assessment.provenance

    if provenance.valuation is not None:

        lines.append(
            f"Valuation source: {provenance.valuation.source}. "
            f"Record date: {provenance.valuation.valuation_date}."
        )

    if provenance.debt is not None:

        lines.append(
            f"Debt source: {provenance.debt.source}. "
            f"Record date: {provenance.debt.balance_date}."
        )

    if provenance.risk_threshold is not None:

        lines.append(
            f"Threshold source: {provenance.risk_threshold.source}. "
            f"Effective date: {provenance.risk_threshold.effective_date}."
        )

    if assessment.human_review_required:

        lines.append("Human review is required.")

    else:

        lines.append(
            "No human review requirement was identified "
            "by this assessment."
        )

    lines.append(
        "This briefing reflects recorded financial information "
        "and does not independently verify current market values."
    )

    return chr(10).join(lines)


def build_portfolio_answer(
    assessment: PortfolioRiskResponse,
) -> str:
    """Construct a grounded portfolio financial briefing."""

    assessment = validate_portfolio_assessment(assessment)

    currency = assessment.currency

    lines = [
        f"Portfolio assessment: {assessment.portfolio_name}.",
        f"Assessment date: {assessment.assessment_date}.",
        f"Properties in portfolio: {assessment.property_count}.",
        (
            "Total recorded valuation: "
            f"{format_money(assessment.total_valuation_cents, currency)}."
        ),
        (
            "Total recorded debt: "
            f"{format_money(assessment.total_debt_cents, currency)}."
        ),
        (
            "Total recorded equity: "
            f"{format_money(assessment.total_equity_cents, currency)}."
        ),
        (
            "Aggregate loan-to-value ratio: "
            f"{format_percentage(assessment.aggregate_ltv_percentage)}."
        ),
        (
            "Recorded property threshold breaches: "
            f"{assessment.threshold_breach_count}."
        ),
        (
            "Properties requiring human review: "
            f"{assessment.human_review_property_count}."
        ),
    ]

    lines.insert(
        0,
        build_source_disclosure(
            assessment.property_assessments
        ),
    )

    if not assessment.financial_data_complete:

        lines.append(
            "Portfolio financial information is incomplete."
        )

    if not assessment.risk_assessment_complete:

        lines.append(
            "The portfolio risk assessment is incomplete. "
            "Reported breach counts may not represent "
            "all portfolio risks."
        )

    if assessment.validation_errors:

        lines.append(
            "Financial validation issues: "
            + ", ".join(assessment.validation_errors)
            + "."
        )

    if assessment.assessment_issues:

        lines.append(
            "Assessment issues: "
            + ", ".join(assessment.assessment_issues)
            + "."
        )

    for property_assessment in assessment.property_assessments:

        if property_assessment.human_review_required:

            lines.append(
                build_property_warning(property_assessment)
            )

    if assessment.human_review_required:

        lines.append("Human review is required.")

    else:

        lines.append(
            "No human review requirement was identified "
            "by this assessment."
        )

    lines.append(
        "This briefing reflects recorded financial information "
        "and does not independently verify current market values."
    )

    return chr(10).join(lines)


def build_financial_answer(
    assessment: PortfolioRiskResponse | PropertyRiskResponse,
) -> str:
    """Dispatch to the appropriate deterministic response builder."""

    if isinstance(assessment, PortfolioRiskResponse):

        return build_portfolio_answer(assessment)

    if isinstance(assessment, PropertyRiskResponse):

        return build_property_answer(assessment)

    raise TypeError(
        "Unsupported financial assessment type."
    )
