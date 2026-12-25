from datetime import date

from database import DATABASE_PATH

from financial_snapshots import (
    get_property_financial_snapshot,
)

from financial_calculations import (
    validate_monetary_amount,
    validate_currency,
    validate_ltv_threshold,
    calculate_equity_cents,
    calculate_ltv_percentage,
    calculate_threshold_percentage,
    is_ltv_threshold_breached,
    calculate_threshold_deviation,
)


THRESHOLD_NOT_BREACHED = "THRESHOLD_NOT_BREACHED"
THRESHOLD_BREACHED = "THRESHOLD_BREACHED"
INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
INVALID_DATA = "INVALID_DATA"


def validate_record_metadata(
    record,
    property_id,
    date_field,
    assessment_date,
):
    """Validate financial record identity and provenance."""

    if record.get("property_id") != property_id:
        raise ValueError("Financial record property mismatch")

    source = record.get("source")

    if not isinstance(source, str) or not source.strip():
        raise ValueError("Financial record source is missing")

    record_date = date.fromisoformat(record[date_field])

    if record_date > assessment_date:
        raise ValueError("Financial record is future-dated")


def assess_financial_snapshot(snapshot):
    """Produce a deterministic property leverage assessment."""

    if snapshot is None:
        return None

    property_data = snapshot["property"]

    property_id = property_data["id"]
    portfolio_currency = property_data["portfolio_currency"]

    valuation = snapshot["valuation"]
    debt = snapshot["debt"]
    threshold = snapshot["risk_threshold"]

    result = {
        "assessment_date": snapshot["assessment_date"],
        "property_id": property_id,
        "property_name": property_data["name"],
        "portfolio_id": property_data["portfolio_id"],
        "portfolio_name": property_data["portfolio_name"],
        "currency": portfolio_currency,

        "valuation_cents": None,
        "debt_cents": None,
        "equity_cents": None,

        "ltv_percentage": None,
        "ltv_threshold_bps": None,
        "ltv_threshold_percentage": None,
        "threshold_deviation_percentage_points": None,
        "threshold_breached": None,

        "assessment_status": INSUFFICIENT_DATA,
        "financial_data_complete": False,
        "human_review_required": True,

        "missing_data": [],
        "validation_errors": [],
        "assessment_issues": [],

        "provenance": {
            "valuation": valuation,
            "debt": debt,
            "risk_threshold": threshold,
        },
    }

    missing_data = result["missing_data"]
    validation_errors = result["validation_errors"]
    assessment_issues = result["assessment_issues"]

    # Validate the common assessment date and currency.

    try:
        assessment_date = date.fromisoformat(
            snapshot["assessment_date"]
        )

        validate_currency(portfolio_currency)

    except (ValueError, TypeError, KeyError):

        validation_errors.append(
            "INVALID_ASSESSMENT_CONTEXT"
        )

        result["assessment_status"] = INVALID_DATA

        return result

    # Validate the property valuation.

    if valuation is None:

        missing_data.append("VALUATION")

    else:

        try:
            validate_record_metadata(
                valuation,
                property_id,
                "valuation_date",
                assessment_date,
            )

            validate_monetary_amount(
                valuation["valuation_cents"],
                "Valuation",
            )

            validate_currency(valuation["currency"])

            if valuation["currency"] != portfolio_currency:
                raise ValueError("Valuation currency mismatch")

            result["valuation_cents"] = (
                valuation["valuation_cents"]
            )

        except (ValueError, TypeError, KeyError):

            validation_errors.append(
                "INVALID_VALUATION_RECORD"
            )

    # Validate the outstanding debt balance.

    if debt is None:

        missing_data.append("DEBT_BALANCE")

    else:

        try:
            validate_record_metadata(
                debt,
                property_id,
                "balance_date",
                assessment_date,
            )

            validate_monetary_amount(
                debt["debt_cents"],
                "Debt",
            )

            validate_currency(debt["currency"])

            if debt["currency"] != portfolio_currency:
                raise ValueError("Debt currency mismatch")

            result["debt_cents"] = debt["debt_cents"]

        except (ValueError, TypeError, KeyError):

            validation_errors.append(
                "INVALID_DEBT_RECORD"
            )

    # Validate the applicable lending threshold.

    if threshold is None:

        missing_data.append("RISK_THRESHOLD")

    else:

        try:
            validate_record_metadata(
                threshold,
                property_id,
                "effective_date",
                assessment_date,
            )

            validate_ltv_threshold(
                threshold["ltv_threshold_bps"]
            )

            result["ltv_threshold_bps"] = (
                threshold["ltv_threshold_bps"]
            )

            result["ltv_threshold_percentage"] = (
                calculate_threshold_percentage(
                    threshold["ltv_threshold_bps"]
                )
            )

        except (ValueError, TypeError, KeyError):

            validation_errors.append(
                "INVALID_RISK_THRESHOLD_RECORD"
            )

    # Calculate metrics from validated financial inputs.

    valuation_cents = result["valuation_cents"]
    debt_cents = result["debt_cents"]
    threshold_bps = result["ltv_threshold_bps"]

    if valuation_cents is not None and debt_cents is not None:

        result["equity_cents"] = calculate_equity_cents(
            valuation_cents,
            debt_cents,
            portfolio_currency,
            portfolio_currency,
        )

        result["ltv_percentage"] = calculate_ltv_percentage(
            valuation_cents,
            debt_cents,
            portfolio_currency,
            portfolio_currency,
        )

        if result["equity_cents"] < 0:

            assessment_issues.append("NEGATIVE_EQUITY")

        if valuation_cents == 0:

            assessment_issues.append("ZERO_VALUATION")

        elif threshold_bps is not None:

            result["threshold_breached"] = (
                is_ltv_threshold_breached(
                    valuation_cents,
                    debt_cents,
                    threshold_bps,
                    portfolio_currency,
                    portfolio_currency,
                )
            )

            result["threshold_deviation_percentage_points"] = (
                calculate_threshold_deviation(
                    valuation_cents,
                    debt_cents,
                    threshold_bps,
                    portfolio_currency,
                    portfolio_currency,
                )
            )

    # Determine financial data completeness.

    result["financial_data_complete"] = (
        not missing_data
        and not validation_errors
    )

    # Invalid data takes priority over missing data.

    if validation_errors:

        result["assessment_status"] = INVALID_DATA

        return result

    if missing_data:

        result["assessment_status"] = INSUFFICIENT_DATA

        return result

    # A zero valuation prevents an LTV assessment.

    if result["threshold_breached"] is None:

        result["assessment_status"] = INSUFFICIENT_DATA

        return result

    # Classify the lending threshold assessment.

    if result["threshold_breached"] is True:

        result["assessment_status"] = THRESHOLD_BREACHED

        assessment_issues.append(
            "LTV_THRESHOLD_EXCEEDED"
        )

        return result

    result["assessment_status"] = THRESHOLD_NOT_BREACHED

    result["human_review_required"] = bool(
        assessment_issues
    )

    return result


def assess_property_risk(
    property_id,
    db_path=DATABASE_PATH,
):
    """Retrieve and assess a property's financial snapshot."""

    snapshot = get_property_financial_snapshot(
        property_id,
        db_path,
    )

    return assess_financial_snapshot(snapshot)