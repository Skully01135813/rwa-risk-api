from datetime import date

from database import DATABASE_PATH

from portfolio_financial_snapshots import (
    get_portfolio_financial_snapshot,
)

from property_risk_assessment import (
    assess_financial_snapshot,
    THRESHOLD_BREACHED,
    THRESHOLD_NOT_BREACHED,
    INSUFFICIENT_DATA,
    INVALID_DATA,
)

from financial_calculations import (
    validate_currency,
    calculate_equity_cents,
    calculate_ltv_percentage,
)


PROPERTY_THRESHOLD_BREACHES = "PROPERTY_THRESHOLD_BREACHES"

NO_PROPERTY_THRESHOLD_BREACHES = (
    "NO_PROPERTY_THRESHOLD_BREACHES"
)


def assess_portfolio_financial_snapshot(snapshot):
    """Produce a deterministic consolidated portfolio assessment."""

    if snapshot is None:
        return None

    portfolio = snapshot["portfolio"]
    property_snapshots = snapshot["property_snapshots"]

    portfolio_id = portfolio["id"]
    currency = portfolio["currency"]
    assessment_date = snapshot["assessment_date"]

    result = {
        "assessment_date": assessment_date,
        "portfolio_id": portfolio_id,
        "portfolio_name": portfolio["name"],
        "currency": currency,

        "property_count": len(property_snapshots),

        "valued_property_count": 0,
        "debt_recorded_property_count": 0,
        "assessed_property_count": 0,

        "total_valuation_cents": None,
        "total_debt_cents": None,
        "total_equity_cents": None,

        "subtotal_valuation_cents": None,
        "subtotal_debt_cents": None,

        "aggregate_ltv_percentage": None,

        "valuation_complete": False,
        "debt_complete": False,
        "financial_data_complete": False,
        "risk_assessment_complete": False,

        "threshold_breach_count": 0,
        "properties_with_threshold_breaches": [],

        "human_review_required": True,
        "human_review_property_count": 0,
        "properties_requiring_human_review": [],

        "properties_missing_valuations": [],
        "properties_missing_debt": [],
        "properties_missing_thresholds": [],

        "properties_with_invalid_data": [],

        "assessment_status": INSUFFICIENT_DATA,

        "validation_errors": [],
        "assessment_issues": [],

        "property_assessments": [],
    }

    validation_errors = result["validation_errors"]
    assessment_issues = result["assessment_issues"]

    # Validate the portfolio assessment context.

    try:

        validate_currency(currency)

        date.fromisoformat(assessment_date)

    except (ValueError, TypeError):

        validation_errors.append(
            "INVALID_PORTFOLIO_CONTEXT"
        )

        result["assessment_status"] = INVALID_DATA

        return result

    # Verify the declared property count.

    declared_count = snapshot.get("property_count")

    if (
        type(declared_count) is not int
        or declared_count != len(property_snapshots)
    ):

        validation_errors.append(
            "PROPERTY_COUNT_MISMATCH"
        )

    # Prevent duplicate property records.

    property_ids = [
        item["property"]["id"]
        for item in property_snapshots
    ]

    if len(property_ids) != len(set(property_ids)):

        validation_errors.append(
            "DUPLICATE_PROPERTY_IDS"
        )

    # Verify portfolio identity, currency and assessment date.

    for property_snapshot in property_snapshots:

        property_data = property_snapshot["property"]

        if (
            property_data["portfolio_id"]
            != portfolio_id
        ):

            validation_errors.append(
                "PROPERTY_PORTFOLIO_MISMATCH"
            )

        if (
            property_data["portfolio_currency"]
            != currency
        ):

            validation_errors.append(
                "PROPERTY_PORTFOLIO_CURRENCY_MISMATCH"
            )

        if (
            property_snapshot["assessment_date"]
            != assessment_date
        ):

            validation_errors.append(
                "PROPERTY_ASSESSMENT_DATE_MISMATCH"
            )

    # Reject inconsistent snapshots before aggregation.

    if validation_errors:

        result["assessment_status"] = INVALID_DATA

        return result

    # An empty portfolio must not report complete totals.

    if not property_snapshots:

        assessment_issues.append("EMPTY_PORTFOLIO")

        return result

    subtotal_valuation = 0
    subtotal_debt = 0

    # Reuse the existing deterministic property risk engine.

    for property_snapshot in property_snapshots:

        assessment = assess_financial_snapshot(
            property_snapshot
        )

        property_id = assessment["property_id"]

        result["property_assessments"].append(
            assessment
        )

        valuation_cents = assessment["valuation_cents"]
        debt_cents = assessment["debt_cents"]

        # Aggregate valid monetary records independently.

        if valuation_cents is not None:

            subtotal_valuation += valuation_cents

            result["valued_property_count"] += 1

        if debt_cents is not None:

            subtotal_debt += debt_cents

            result["debt_recorded_property_count"] += 1

        # Preserve missing financial record information.

        missing_data = assessment["missing_data"]

        if "VALUATION" in missing_data:

            result[
                "properties_missing_valuations"
            ].append(property_id)

        if "DEBT_BALANCE" in missing_data:

            result[
                "properties_missing_debt"
            ].append(property_id)

        if "RISK_THRESHOLD" in missing_data:

            result[
                "properties_missing_thresholds"
            ].append(property_id)

        # Preserve invalid property assessment information.

        if assessment["assessment_status"] == INVALID_DATA:

            result[
                "properties_with_invalid_data"
            ].append(property_id)

        # Count completed property threshold assessments.

        if assessment["assessment_status"] in (
            THRESHOLD_BREACHED,
            THRESHOLD_NOT_BREACHED,
        ):

            result["assessed_property_count"] += 1

        # Preserve individual property threshold breaches.

        if assessment["threshold_breached"] is True:

            result[
                "properties_with_threshold_breaches"
            ].append(property_id)

        # Preserve human review requirements.

        if assessment["human_review_required"]:

            result[
                "properties_requiring_human_review"
            ].append(property_id)

    # Publish available monetary subtotals.

    result["subtotal_valuation_cents"] = (
        subtotal_valuation
    )

    result["subtotal_debt_cents"] = subtotal_debt

    property_count = result["property_count"]

    # Evaluate monetary data completeness independently.

    result["valuation_complete"] = (
        result["valued_property_count"]
        == property_count
    )

    result["debt_complete"] = (
        result["debt_recorded_property_count"]
        == property_count
    )

    result["financial_data_complete"] = (
        result["valuation_complete"]
        and result["debt_complete"]
    )

    result["risk_assessment_complete"] = (
        result["assessed_property_count"]
        == property_count
    )

    # Publish complete totals only when coverage is complete.

    if result["valuation_complete"]:

        result["total_valuation_cents"] = (
            subtotal_valuation
        )

    if result["debt_complete"]:

        result["total_debt_cents"] = subtotal_debt

    # Calculate consolidated equity and aggregate LTV.

    if result["financial_data_complete"]:

        result["total_equity_cents"] = (
            calculate_equity_cents(
                subtotal_valuation,
                subtotal_debt,
                currency,
                currency,
            )
        )

        result["aggregate_ltv_percentage"] = (
            calculate_ltv_percentage(
                subtotal_valuation,
                subtotal_debt,
                currency,
                currency,
            )
        )

        if result["total_equity_cents"] < 0:

            assessment_issues.append(
                "NEGATIVE_PORTFOLIO_EQUITY"
            )

        if subtotal_valuation == 0:

            assessment_issues.append(
                "ZERO_PORTFOLIO_VALUATION"
            )

    # Consolidate individual property risk alerts.

    result["threshold_breach_count"] = len(
        result["properties_with_threshold_breaches"]
    )

    result["human_review_property_count"] = len(
        result["properties_requiring_human_review"]
    )

    if result["threshold_breach_count"] > 0:

        assessment_issues.append(
            "PROPERTY_LTV_THRESHOLD_EXCEEDED"
        )

    if not result["valuation_complete"]:

        assessment_issues.append(
            "INCOMPLETE_PORTFOLIO_VALUATIONS"
        )

    if not result["debt_complete"]:

        assessment_issues.append(
            "INCOMPLETE_PORTFOLIO_DEBT"
        )

    if not result["risk_assessment_complete"]:

        assessment_issues.append(
            "INCOMPLETE_PROPERTY_RISK_ASSESSMENTS"
        )

    # Determine the consolidated assessment status.

    # Invalid financial records take priority.

    if result["properties_with_invalid_data"]:

        result["assessment_status"] = INVALID_DATA

        return result

    # Incomplete assessments must not be classified as safe.

    if (
        not result["financial_data_complete"]
        or not result["risk_assessment_complete"]
        or result["aggregate_ltv_percentage"] is None
    ):

        result["assessment_status"] = INSUFFICIENT_DATA

        return result

    # Preserve breaches regardless of aggregate portfolio LTV.

    if result["threshold_breach_count"] > 0:

        result["assessment_status"] = (
            PROPERTY_THRESHOLD_BREACHES
        )

        return result

    # All property threshold assessments are complete,
    # with no identified threshold breaches.

    result["assessment_status"] = (
        NO_PROPERTY_THRESHOLD_BREACHES
    )

    result["human_review_required"] = (
        result["human_review_property_count"] > 0
        or bool(assessment_issues)
    )

    return result


def assess_portfolio_risk(
    portfolio_id,
    db_path=DATABASE_PATH,
):
    """Retrieve and assess a consistent portfolio snapshot."""

    snapshot = get_portfolio_financial_snapshot(
        portfolio_id,
        db_path,
    )

    return assess_portfolio_financial_snapshot(
        snapshot
    )