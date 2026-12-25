from datetime import date

from financial_calculations import (
    validate_currency,
    validate_monetary_amount,
    validate_ltv_threshold,
)


def validate_record_identity(
    record,
    property_id,
    date_field,
    assessment_date,
):

    if record.get("property_id") != property_id:

        raise ValueError(
            "Financial record property mismatch"
        )

    source = record.get("source")

    if not isinstance(source, str) or not source.strip():

        raise ValueError(
            "Financial record source is missing"
        )

    raw_date = record[date_field]

    record_date = date.fromisoformat(raw_date)

    if raw_date != record_date.isoformat():

        raise ValueError(
            "Financial record date format is invalid"
        )

    if record_date > assessment_date:

        raise ValueError(
            "Financial record is future-dated"
        )


def validate_monetary_record(
    record,
    property_id,
    currency,
    amount_field,
    date_field,
    assessment_date,
):

    validate_record_identity(
        record,
        property_id,
        date_field,
        assessment_date,
    )

    amount = record[amount_field]

    validate_monetary_amount(
        amount,
        amount_field,
    )

    validate_currency(record["currency"])

    if record["currency"] != currency:

        raise ValueError(
            "Financial record currency mismatch"
        )

    return amount


def validate_threshold_record(
    record,
    property_id,
    assessment_date,
):

    validate_record_identity(
        record,
        property_id,
        "effective_date",
        assessment_date,
    )

    threshold = record["ltv_threshold_bps"]

    validate_ltv_threshold(threshold)

    return threshold


def reconstruct_financial_provenance(
    property_id,
    currency,
    assessment_date,
    provenance,
):

    validate_currency(currency)

    parsed_date = date.fromisoformat(
        assessment_date
    )

    if assessment_date != parsed_date.isoformat():

        raise ValueError(
            "Assessment date format is invalid"
        )

    result = {

        "valuation_cents": None,

        "debt_cents": None,

        "ltv_threshold_bps": None,

        "missing_data": [],

        "validation_errors": [],
    }

    valuation = provenance["valuation"]

    debt = provenance["debt"]

    threshold = provenance["risk_threshold"]

    # Validate valuation provenance.

    if valuation is None:

        result["missing_data"].append(
            "VALUATION"
        )

    else:

        try:

            result["valuation_cents"] = (
                validate_monetary_record(
                    valuation,
                    property_id,
                    currency,
                    "valuation_cents",
                    "valuation_date",
                    parsed_date,
                )
            )

        except (ValueError, TypeError, KeyError):

            result["validation_errors"].append(
                "INVALID_VALUATION_RECORD"
            )

    # Validate debt provenance.

    if debt is None:

        result["missing_data"].append(
            "DEBT_BALANCE"
        )

    else:

        try:

            result["debt_cents"] = (
                validate_monetary_record(
                    debt,
                    property_id,
                    currency,
                    "debt_cents",
                    "balance_date",
                    parsed_date,
                )
            )

        except (ValueError, TypeError, KeyError):

            result["validation_errors"].append(
                "INVALID_DEBT_RECORD"
            )

    # Validate lending threshold provenance.

    if threshold is None:

        result["missing_data"].append(
            "RISK_THRESHOLD"
        )

    else:

        try:

            result["ltv_threshold_bps"] = (
                validate_threshold_record(
                    threshold,
                    property_id,
                    parsed_date,
                )
            )

        except (ValueError, TypeError, KeyError):

            result["validation_errors"].append(
                "INVALID_RISK_THRESHOLD_RECORD"
            )

    return result


def validate_property_provenance(response):

    expected = reconstruct_financial_provenance(
        response.property_id,
        response.currency,
        response.assessment_date,
        response.provenance.model_dump(
            mode="python"
        ),
    )

    # Compare accepted financial values against
    # their underlying source records.

    for field_name in (
        "valuation_cents",
        "debt_cents",
        "ltv_threshold_bps",
    ):

        actual_value = getattr(
            response,
            field_name,
        )

        expected_value = expected[field_name]

        if actual_value != expected_value:

            raise ValueError(
                f"Financial provenance mismatch: "
                f"{field_name}"
            )

    # Verify missing and invalid record reporting.

    for field_name in (
        "missing_data",
        "validation_errors",
    ):

        actual_values = getattr(
            response,
            field_name,
        )

        expected_values = expected[field_name]

        if sorted(actual_values) != sorted(
            expected_values
        ):

            raise ValueError(
                f"Financial provenance mismatch: "
                f"{field_name}"
            )


def validate_property_assessment_issues(response):

    expected_issues = []

    if response.equity_cents is not None:

        if response.equity_cents < 0:

            expected_issues.append(
                "NEGATIVE_EQUITY"
            )

    if (
        response.valuation_cents == 0
        and response.debt_cents is not None
    ):

        expected_issues.append(
            "ZERO_VALUATION"
        )

    if response.assessment_status == (
        "THRESHOLD_BREACHED"
    ):

        expected_issues.append(
            "LTV_THRESHOLD_EXCEEDED"
        )

    if sorted(response.assessment_issues) != sorted(
        expected_issues
    ):

        raise ValueError(
            "Property assessment issues are inconsistent"
        )


def validate_portfolio_assessment_issues(response):

    expected_issues = []

    # Structurally rejected snapshots contain
    # no calculated financial assessment issues.

    if response.validation_errors:

        if response.assessment_issues:

            raise ValueError(
                "Rejected portfolio contains "
                "unexpected assessment issues"
            )

        return

    if response.property_count == 0:

        expected_issues.append(
            "EMPTY_PORTFOLIO"
        )

    else:

        if response.total_equity_cents is not None:

            if response.total_equity_cents < 0:

                expected_issues.append(
                    "NEGATIVE_PORTFOLIO_EQUITY"
                )

        if (
            response.financial_data_complete
            and response.total_valuation_cents == 0
        ):

            expected_issues.append(
                "ZERO_PORTFOLIO_VALUATION"
            )

        if response.threshold_breach_count > 0:

            expected_issues.append(
                "PROPERTY_LTV_THRESHOLD_EXCEEDED"
            )

        if not response.valuation_complete:

            expected_issues.append(
                "INCOMPLETE_PORTFOLIO_VALUATIONS"
            )

        if not response.debt_complete:

            expected_issues.append(
                "INCOMPLETE_PORTFOLIO_DEBT"
            )

        if not response.risk_assessment_complete:

            expected_issues.append(
                "INCOMPLETE_PROPERTY_RISK_ASSESSMENTS"
            )

    if sorted(response.assessment_issues) != sorted(
        expected_issues
    ):

        raise ValueError(
            "Portfolio assessment issues are inconsistent"
        )